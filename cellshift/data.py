from pathlib import Path
import gzip
import hashlib
import shutil
import urllib.request

import h5py
import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import PCA

URL = "https://zenodo.org/records/14607156/files/sciplex3.h5ad.gz"
MD5 = "963e324e2a1605b4e7c0cf7e36c925ca"


def download(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    compressed = destination.with_suffix(".h5ad.gz.part")
    unpacked = destination.with_suffix(".h5ad.part")
    try:
        with urllib.request.urlopen(URL, timeout=90) as source, compressed.open("wb") as target:
            shutil.copyfileobj(source, target)
        with compressed.open("rb") as source:
            if hashlib.file_digest(source, "md5").hexdigest() != MD5:
                raise ValueError("Sci-Plex3 archive checksum mismatch")
        with gzip.open(compressed) as source, unpacked.open("wb") as target:
            shutil.copyfileobj(source, target)
        unpacked.replace(destination)
    finally:
        compressed.unlink(missing_ok=True)
        unpacked.unlink(missing_ok=True)


def strings(column):
    if isinstance(column, h5py.Dataset):
        return column.asstr()[:] if column.dtype.kind in "OSU" else column[:].astype(str)
    codes = column["codes"][:]
    categories = strings(column["categories"])
    labels = np.full(codes.shape, "", dtype=object)
    labels[codes >= 0] = categories[codes[codes >= 0]]
    return labels.astype(str)


def read_matrix(node):
    if isinstance(node, h5py.Dataset):
        return node[:]
    encoding = node.attrs.get("encoding-type")
    shape = tuple(node.attrs["shape"])
    payload = tuple(node[key][:] for key in ("data", "indices", "indptr"))
    if encoding == "csr_matrix":
        return csr_matrix(payload, shape=shape)
    if encoding == "csc_matrix":
        from scipy.sparse import csc_matrix
        return csc_matrix(payload, shape=shape).tocsr()
    raise ValueError(f"Unsupported H5AD matrix encoding: {encoding}")


def load_h5ad(path, context_col, treatment_col, controls, scale, dose_col=None, dose=None, layer=None, batch_col=None):
    with h5py.File(path) as file:
        obs = file["obs"]
        if context_col not in obs or treatment_col not in obs:
            raise ValueError(f"Available observation columns: {', '.join(obs.keys())}")
        context = strings(obs[context_col])
        treatment = strings(obs[treatment_col])
        control = np.isin(np.char.lower(treatment.astype(str)), [label.lower() for label in controls])
        keep = (context != "") & (treatment != "")
        if dose_col is not None:
            doses = strings(obs[dose_col])
            keep &= control | (doses == dose)
        batch = strings(obs[batch_col]) if batch_col else None
        if batch_col and (batch[keep] == "").any():
            raise ValueError("Selected cells have missing batch labels")
        genes = strings(file["var"][file["var"].attrs.get("_index", "_index")])
        matrix = read_matrix(file["X"] if layer is None else file["layers"][layer])
    matrix = matrix[keep].astype(np.float32)
    values = matrix.data if issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ValueError("Expression matrix contains nonfinite values")
    if scale == "counts":
        if (values < 0).any():
            raise ValueError("Counts must be nonnegative")
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        if issparse(matrix):
            matrix = matrix.multiply(factors[:, None]).tocsr()
            np.log1p(matrix.data, out=matrix.data)
        else:
            matrix = np.log1p(matrix * factors[:, None])
    return matrix, context[keep], treatment[keep], control[keep], genes, batch[keep] if batch_col else None


def aggregate(matrix, context, treatment, control, genes, batch, min_cells):
    contexts = np.unique(context)
    if len(contexts) < 2:
        raise ValueError("At least two contexts are required")
    control_idx = np.flatnonzero(control)
    if any(np.sum(control & (context == c)) < min_cells for c in contexts):
        raise ValueError("Each context must have sufficient matched control cells")
    # Fit the baseline representation using vehicle cells only.
    control_matrix = matrix[control_idx]
    fit_idx = np.random.default_rng(19).choice(len(control_idx), min(3000, len(control_idx)), replace=False)
    fit_matrix = control_matrix[fit_idx]
    fit_matrix = fit_matrix.toarray() if issparse(fit_matrix) else fit_matrix
    encoder = PCA(n_components=min(16, *fit_matrix.shape), svd_solver="randomized", random_state=19)
    encoder.fit(fit_matrix)
    baselines = np.stack([np.asarray(matrix[control & (context == c)].mean(axis=0)).ravel() for c in contexts])
    states = encoder.transform(baselines)
    states /= max(float(np.sqrt(np.mean(states**2))), 1e-8)
    effects, labels, sizes = [], [], []
    for name in contexts:
        in_context = context == name
        strata = np.unique(batch[in_context]) if batch is not None else [None]
        masks = [in_context if value is None else in_context & (batch == value) for value in strata]
        controls = []
        for mask in masks:
            reference = mask & control
            if not reference.any():
                raise ValueError(f"Missing matched vehicle cells in a batch for {name}")
            controls.append(np.asarray(matrix[reference].mean(axis=0)).ravel())
        for drug in np.unique(treatment[in_context & ~control]):
            group = in_context & (treatment == drug) & ~control
            n_treated = group.sum()
            if n_treated < min_cells:
                continue
            reference = sum((group & mask).sum() * mean for mask, mean in zip(masks, controls))
            effects.append(np.asarray(matrix[group].mean(axis=0)).ravel() - reference / n_treated)
            labels.append((name, drug))
            sizes.append(n_treated)
    if not labels:
        raise ValueError("No treated pairs meet the cell-count threshold")
    return np.asarray(effects), np.asarray(labels), np.asarray(sizes), contexts, states, genes


def fixture():
    rng = np.random.default_rng(127)
    contexts = np.array(["Sim-A", "Sim-B", "Sim-C", "Sim-D"])
    genes = np.array([f"SIM{i:03d}" for i in range(180)])
    contexts_latent = rng.normal(size=(len(contexts), 8))
    programs = rng.normal(0, .20, size=(8, len(genes)))
    matrix, context, treatment, is_control = [], [], [], []
    for j, name in enumerate(contexts):
        baseline = 4 + contexts_latent[j] @ programs / 2
        for i in range(-1, 90):
            n = 80 if i == -1 else 28
            if i == -1:
                effect = 0
            else:
                drug = np.random.default_rng(i).normal(size=8)
                effect = (drug * (1 + .55 * contexts_latent[j])) @ programs
                if i % 11 == j:
                    effect += rng.normal(0, .4, size=len(genes))
            matrix.append((baseline + effect + rng.normal(0, .3, size=(n, len(genes)))).astype("float32"))
            context.extend([name] * n)
            treatment.extend(["vehicle" if i == -1 else f"Sim-{i:03d}"] * n)
            is_control.extend([i == -1] * n)
    return np.concatenate(matrix), np.asarray(context), np.asarray(treatment), np.asarray(is_control), genes, None
