"""Prepare a compact OP3 matrix, normalizing before control-only feature selection."""
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix, vstack

from .data import strings


def blocks(node, rows=4096):
    indptr = node["indptr"][:]
    n, width = node.attrs["shape"]
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        section = slice(indptr[start], indptr[stop])
        values = node["data"][section].astype(np.float32)
        if np.any(values < 0) or not np.isfinite(values).all():
            raise ValueError("Invalid count matrix")
        matrix = csr_matrix((values, node["indices"][section], indptr[start:stop+1] - indptr[start]),
                            shape=(stop-start, width))
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        if np.any(totals <= 0):
            raise ValueError("Zero library size")
        matrix = matrix.multiply((1e4 / totals)[:, None]).tocsr()
        np.log1p(matrix.data, out=matrix.data)
        yield slice(start, stop), matrix


def prepare(source, destination, cache=False, held_out_donor=None):
    with h5py.File(source) as file:
        obs = file["obs"]
        cell = strings(obs["cell_type"])
        compound = strings(obs["sm_name"])
        donor = strings(obs["donor_id"])
        plate = strings(obs["plate_name"])
        if held_out_donor is not None and held_out_donor not in set(donor):
            raise ValueError("Held-out donor is absent from the input")
        genes = strings(file["var"]["_index"])
        vehicle = compound == "Dimethyl Sulfoxide"
        keep = vehicle | ((strings(obs["control"]) == "False") & (strings(obs["dose_uM"]) == "1.0"))
        if set(strings(obs["timepoint_hr"])[keep]) != {"24.0"}:
            raise ValueError("Unexpected OP3 timepoint")
        if vehicle.sum() < 20:
            raise ValueError("DMSO control group missing")
        selection_controls = vehicle & (donor != held_out_donor)
        if selection_controls.sum() < 20:
            raise ValueError("Insufficient source-donor controls")
        sums = np.zeros(len(genes))
        squares = np.zeros(len(genes))
        cached = []
        for rows, matrix in blocks(file["X"]):
            if cache:
                cached.append((rows, matrix))
            control = matrix[selection_controls[rows]].astype(np.float64)
            sums += np.asarray(control.sum(axis=0)).ravel()
            squares += np.asarray(control.multiply(control).sum(axis=0)).ravel()
        variance = squares / selection_controls.sum() - (sums / selection_controls.sum()) ** 2
        selected = np.argsort(-variance, kind="stable")[:1000]
        stream = cached or blocks(file["X"])
        reduced = vstack([matrix[:, selected] for _, matrix in stream], format="csr")
        cached.clear()
    batches = np.array([f"{d}/{p}" for d, p in zip(donor, plate)])
    cell, compound, batches = cell[keep], compound[keep], batches[keep]
    reduced = reduced[keep]
    temporary = destination.with_suffix(".part")
    with h5py.File(temporary, "w") as out:
        out.attrs["panel_source_donors"] = ",".join(sorted(set(donor[selection_controls])))
        node = out.create_group("X")
        node.attrs["encoding-type"] = "csr_matrix"
        node.attrs["shape"] = reduced.shape
        for key in ("data", "indices", "indptr"):
            node[key] = getattr(reduced, key)
        for key, labels in (("obs/cell_type", cell), ("obs/sm_name", compound),
                            ("obs/batch", batches), ("obs/donor_id", donor[keep]),
                            ("obs/donor_context", np.array([f"{d}::{c}" for d, c in zip(donor[keep], cell)])),
                            ("var/_index", genes[selected])):
            out.create_dataset(key, data=labels.astype(object), dtype=h5py.string_dtype())
    temporary.replace(destination)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true", help="Keep normalized blocks in RAM to avoid rereading counts")
    prepare(Path("data/op3.h5ad"), Path("data/op3-panel.h5"), parser.parse_args().cache)
