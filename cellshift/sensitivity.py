"""Predict GDSC2 sensitivity with matched evaluation blocks and frozen interval rules."""

from pathlib import Path
from .response_fit import fit
from .gdsc import verified, responses, ANNOTATIONS, ANNOTATION_HASH
import math
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

OUT = Path("docs/evidence")
MODES = ["Pair", "New line", "New drug", "Both new"]


def split(frame, seed, mode):
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)

    def assign(column):
        ids = rng.permutation(np.unique(column))
        n = len(ids) // 5
        return np.select([column.isin(ids[:n]), column.isin(ids[n : 2 * n])], [1, 2], 0)

    line, drug = assign(frame.line), assign(frame.drug)
    cal = (line == 1) & (drug == 1)
    test = (line == 2) & (drug == 2)
    train = ~(cal | test)
    if mode in ("New line", "Both new"):
        train &= line == 0
    if mode in ("New drug", "Both new"):
        train &= drug == 0
    for key, unseen in [
        ("line", mode in ("New line", "Both new")),
        ("drug", mode in ("New drug", "Both new")),
    ]:
        seen = frame[key].isin(frame.loc[train, key]).to_numpy()
        if np.any(seen[cal | test] == unseen):
            raise ValueError("Unexpected support in " + key)
    return train, cal, test


def radius(errors, coverage):
    x = np.asarray(errors)
    if not 0 < coverage < 1 or not len(x) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid calibration sample")
    k = math.ceil((len(x) + 1) * coverage)
    return np.inf if k > len(x) else np.partition(x, k - 1)[k - 1]


def data(screen=None):
    root = Path("data/gdsc")
    meta = verified(root, ANNOTATIONS, ANNOTATION_HASH)
    f = (responses(root) if screen is None else screen).merge(
        pd.read_csv(meta)[["DRUG_ID", "INCHI_KEY"]],
        on="DRUG_ID",
        validate="many_to_one",
    )
    f = f[f.INCHI_KEY.str.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", na=False)].copy()
    print("Eligible curves", len(f), flush=True)
    f["drug"] = f.INCHI_KEY.str[:14]
    if screen is not None:
        counts = f.groupby("drug")[["PUTATIVE_TARGET", "PATHWAY_NAME"]].nunique(
            dropna=False
        )
        f = f[f.drug.isin(counts.index[counts.eq(1).all(axis=1)])].copy()
    f["line"] = f.SANGER_MODEL_ID
    f["response"] = 1 - f.AUC
    f["interaction"] = f.CANCER_TYPE + " / " + f.PATHWAY_NAME
    return f.groupby(["line", "drug"], as_index=False).agg(
        response=("response", "mean"),
        target=("PUTATIVE_TARGET", "first"),
        cancer=("CANCER_TYPE", "first"),
        pathway=("PATHWAY_NAME", "first"),
        interaction=("interaction", "first"),
    )


SETTINGS = [(1, 0.1, 3, 5), (0.3, 0.3, 5, 2), (2, 1, 1, 10)]


def run():
    OUT.mkdir(exist_ok=True)
    f = data()
    y = f.response.to_numpy()
    results, intervals = [], []
    for seed in range(41, 51):
        for mode in MODES:
            train, cal, test = split(f, seed, mode)
            actual = y[test]
            inner = f.loc[train].reset_index(drop=True)
            learn, _, validation = split(inner, 123, mode)
            settings = SETTINGS

            def loss(option):
                output = fit(inner, learn, option)
                return np.mean(
                    (output[validation] - inner.response.to_numpy()[validation]) ** 2
                )

            choice = min(settings, key=loss)
            for name, cols in [
                ("Mean", []),
                ("Identity", ["line", "drug"]),
                ("Annotated", ["line", "drug", "cancer", "pathway", "interaction"]),
                ("Kernel", None),
            ]:
                if cols is None:
                    prediction = fit(f, train, choice)
                elif cols:
                    enc = OneHotEncoder(handle_unknown="ignore").fit(f.loc[train, cols])
                    x = enc.transform(f[cols])
                    prediction = (
                        Ridge(alpha=10, solver="lsqr", tol=1e-6)
                        .fit(x[train], y[train])
                        .predict(x)
                        .clip(0, 1)
                    )
                else:
                    prediction = np.full(len(y), y[train].mean())
                pred = prediction[test]
                diff = actual - pred
                bydrug = pd.DataFrame(dict(drug=f.drug[test], actual=actual, pred=pred))
                within = bydrug.groupby("drug")[["actual", "pred"]].rank()
                within -= within.groupby(bydrug.drug).transform("mean")
                results.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        model=name,
                        train=train.sum(),
                        cal=cal.sum(),
                        test=test.sum(),
                        lines=f.line.nunique(),
                        groups=f.drug.nunique(),
                        rmse=np.sqrt(np.mean(diff**2)),
                        mae=np.abs(diff).mean(),
                        rho=spearmanr(actual, pred).statistic
                        if np.ptp(pred) > 1e-10
                        else np.nan,
                        within=within.actual.corr(within.pred)
                        if within.pred.std() > 1e-10
                        else np.nan,
                    )
                )
                if name == "Kernel":
                    results[-1]["setting"] = settings.index(choice) + 1
                    for target in (0.8, 0.9, 0.95):
                        q = radius(abs(y[cal] - prediction[cal]), target)
                        intervals.append(
                            dict(
                                seed=seed,
                                mode=mode,
                                target=target,
                                radius=q,
                                coverage=(abs(diff) <= q).mean(),
                                width=(
                                    np.minimum(1, pred + q) - np.maximum(0, pred - q)
                                ).mean(),
                            )
                        )
            print(seed, mode, flush=True)
    pd.DataFrame(results).to_csv(OUT / "sensitivity.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "intervals.csv", index=False)


if __name__ == "__main__":
    run()
