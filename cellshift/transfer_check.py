"""Paired re-evaluation of the kernel for unseen compounds."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from .gdsc import verified
from .sensitivity import data, fit, split, SETTINGS, OUT

GDSC1 = "https://cmp.cog.sanger.ac.uk/download/GDSC1_fitted_dose_response_27Oct23.xlsx"
HASH = "6dfad242263d93b6814cc51146b15346d3c69abe1aba834a0977ba9e3fd3b6a5"
# Fixed before the GDSC1 check. Reduce dependence on coarse annotations.
SHRUNK = (0.05, 0.1, 0.2, 2)


def errors(f, pred):
    residual = f.response.to_numpy() - pred
    means = pd.Series(residual).groupby(f.drug.to_numpy()).transform("mean").to_numpy()
    return dict(
        n=len(f),
        drugs=f.drug.nunique(),
        lines=f.line.nunique(),
        rmse=np.mean(residual**2) ** 0.5,
        mae=np.mean(abs(residual)),
        between_mse=np.mean(means**2),
        within_mse=np.mean((residual - means) ** 2),
    )


def external(source, other):
    held = other[~other.drug.isin(source.drug)].copy()
    # Keep the source labels for shared lines regardless of screen.
    labels = source.drop_duplicates("line").set_index("line").cancer
    held["cancer"] = held.line.map(labels).fillna(held.cancer)
    held["interaction"] = held.cancer + " / " + held.pathway
    frame = pd.concat([source, held], ignore_index=True)
    train = np.arange(len(frame)) < len(source)
    seen = frame.line.isin(source.line).to_numpy()
    return frame, train, {"New drug": ~train & seen, "Both new": ~train & ~seen}


def assess(f, train, tests, screen, seed, rows, groups, previous=None):
    cols = ["line", "drug", "cancer", "pathway", "interaction"]
    x = (
        OneHotEncoder(handle_unknown="ignore")
        .fit(f.loc[train, cols])
        .transform(f[cols])
    )
    y = f.response.to_numpy()[train]
    models = {
        "Mean": np.full(len(f), y.mean()),
        "Annotated": Ridge(alpha=10, solver="lsqr", tol=1e-6)
        .fit(x[train], y)
        .predict(x)
        .clip(0, 1),
        "Shrunk": fit(f, train, SHRUNK),
    }
    if previous is not None:
        models["Kernel"] = fit(f, train, previous)
    for mode, mask in tests.items():
        if not mask.any():
            continue
        test = f.loc[mask].reset_index(drop=True)
        assert not set(test.drug) & set(f.drug[train])
        for name, pred in models.items():
            meta = dict(screen=screen, seed=seed, mode=mode, model=name)
            rows.append(dict(**meta, **errors(test, pred[mask])))
            if screen == "GDSC1":
                for path, sub in test.groupby("pathway"):
                    groups.append(
                        dict(**meta, pathway=path, **errors(sub, pred[mask][sub.index]))
                    )
    print(screen, seed, list(tests), flush=True)


def external_scores(source, raw, rows, groups):
    assert raw.DATASET.eq("GDSC1").all()
    f, tr, tests = external(source, data(raw))
    for mode, mask in tests.items():
        learn, _, val = split(source, 123, mode)

        def mse(setting):
            prediction = fit(source, learn, setting)
            return np.mean((prediction[val] - source.response.to_numpy()[val]) ** 2)

        setting = min(SETTINGS, key=mse)
        assess(f, tr, {mode: mask}, "GDSC1", 0, rows, groups, setting)


def run():
    source = data()
    old = (
        pd.read_csv(OUT / "sensitivity.csv")
        .query("model=='Kernel'")
        .set_index(["seed", "mode"])
    )
    rows, groups = [], []
    for seed in range(41, 51):
        for mode in ["New drug", "Both new"]:
            train, _, test = split(source, seed, mode)
            setting = SETTINGS[int(old.loc[(seed, mode), "setting"]) - 1]
            assess(source, train, {mode: test}, "GDSC2", seed, rows, groups, setting)
            np.testing.assert_allclose(
                rows[-1]["rmse"], old.loc[(seed, mode), "rmse"], rtol=1e-6
            )
    raw = pd.read_excel(verified(Path("data/gdsc"), GDSC1, HASH))
    external_scores(source, raw, rows, groups)
    pd.DataFrame(rows).to_csv(OUT / "transfer.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "pathways.csv", index=False)


if __name__ == "__main__":
    run()
