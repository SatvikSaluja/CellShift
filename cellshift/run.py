import argparse
import time
import jax
from .analysis import distributions, gene_set_errors, permutation_test, select_panel
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import aggregate, download, fixture, load_h5ad
from .models import baselines, distances, ensemble, leave_context_out, make_split, matched_celltype_transfer

LOW_RANK = "Low-rank ensemble"
TRANSFER = "Same perturbation mean"


def score(prediction, actual):
    abs_error = np.abs(prediction - actual)
    top = np.argsort(-np.abs(actual), axis=1, kind="stable")[:, :min(50, actual.shape[1])]
    true_top = np.take_along_axis(actual, top, axis=1)
    pred_top = np.take_along_axis(prediction, top, axis=1)
    active = true_top != 0
    direction = np.divide(
        ((np.sign(true_top) == np.sign(pred_top)) & active).sum(axis=1),
        active.sum(axis=1), out=np.full(len(actual), np.nan), where=active.any(axis=1),
    )
    return {
        "rmse": np.sqrt(np.mean(abs_error ** 2, axis=1)),
        "mae": abs_error.mean(axis=1),
        "top50_mae": np.abs(true_top - pred_top).mean(axis=1),
        "top50_direction": direction,
    }


def risk_curve(error, scores):
    # Use a fixed secondary order for tied uncertainty scores.
    order = np.lexsort((np.random.default_rng(29).permutation(len(error)), scores))
    n = np.arange(1, len(error) + 1)
    return n / len(error), np.cumsum(error[order]) / n


def interval(delta, seed):
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(3000, len(delta)), replace=True).mean(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def fit_router(features, loss_difference, seed):
    """Use cross-fitted calibration predictions to choose a decision margin."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    out_of_fold = cross_val_predict(model, features, loss_difference, cv=folds)
    margins = [0., *np.maximum(0., -np.quantile(out_of_fold, [.10, .25, .50])), np.inf]
    # On ties, choose the more conservative policy.
    margin = min(margins, key=lambda value: (loss_difference[out_of_fold < -value].sum(), -value))
    return model.fit(features, loss_difference), margin


def benchmark(args):
    started = time.perf_counter()
    backend = jax.default_backend()
    if args.require_gpu and backend != "gpu":
        raise RuntimeError("GPU requested but JAX did not initialize a GPU backend")
    if args.permutations < 0:
        raise ValueError("Permutation count must be nonnegative")
    if args.members < 2 or args.min_cells < 1:
        raise ValueError("Use at least two ensemble members and one cell per group")
    if args.synthetic:
        dataset = fixture()
        digest = None
    else:
        if not args.input or not args.context or not args.treatment or not args.control or not args.scale:
            raise ValueError("Observed runs require --input, --context, --treatment, --control and --scale")
        if (args.dose_column is None) != (args.dose is None):
            raise ValueError("Specify --dose-column and --dose together")
        if args.dose is None and not args.single_dose_confirmed:
            raise ValueError("Specify a fixed dose or confirm that the input has one dose per intervention")
        dataset = load_h5ad(args.input, args.context, args.treatment, args.control, args.scale, args.dose_column, args.dose, args.layer, args.batch_column)
        with args.input.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
    extras = {}
    held_out = args.holdout_context
    if args.holdout_prefix:
        if held_out:
            raise ValueError("Choose either a context or a context prefix")
        held_out = [c for c in np.unique(dataset[1]) if c.startswith(args.holdout_prefix)]
        if not held_out:
            raise ValueError("Holdout prefix matches no contexts")
    source_only = held_out
    if args.panel_size is not None:
        dataset, extras["panel"] = select_panel(dataset, source_only, args.panel_size)
    y, labels, sizes, contexts, state, genes = aggregate(
        *dataset, args.min_cells, args.representation, source_only)
    extras["states"] = pd.DataFrame(state, index=contexts).rename_axis("context").reset_index()
    partition = (leave_context_out(labels, held_out, args.seed)
                 if held_out else make_split(labels, args.seed))
    train, tune, cal, test = (partition == name for name in ("train", "tune", "calibration", "test"))
    c = np.searchsorted(contexts, labels[:, 0])
    p = np.unique(labels[:, 1], return_inverse=True)[1]
    preds, ridge = baselines(y, c, p, state, train, tune)
    if args.holdout_prefix:
        mean, shrunk, weight, available = matched_celltype_transfer(y, labels, train, tune, preds[TRANSFER])
        preds["Same cell type transfer"] = mean
        preds["Shrunken cell type transfer"] = shrunk
        ridge["celltype_transfer_weight"] = weight
        ridge["celltype_transfer_supported_test_pairs"] = int(available[test].sum())
    preds[LOW_RANK], disagreement, rank, programs = ensemble(y, c, p, state, train, tune, args.seed, args.members)
    dist = distances(c, p, state, train)
    transfer_strength = np.sqrt(np.mean(preds[TRANSFER] ** 2, axis=1))
    features = np.column_stack((disagreement, dist, transfer_strength))
    scored = tune | cal | test
    if not np.isfinite(features[scored]).all():
        raise ValueError("Each held-out pair must have a source with the same perturbation")
    errors = score(preds[LOW_RANK], y)["rmse"]
    calibrator = make_pipeline(StandardScaler(), Ridge(alpha=5.0)).fit(features[cal], errors[cal])
    risk = np.full(len(y), np.nan)
    risk[scored] = calibrator.predict(features[scored])
    reference = preds["Shrunken transfer"]
    model_gap = np.sqrt(np.mean((preds[LOW_RANK] - reference) ** 2, axis=1))
    router_features = np.column_stack((features, model_gap))
    calibration_delta = errors[cal] - score(reference[cal], y[cal])["rmse"]
    router, margin = fit_router(router_features[cal], calibration_delta, args.seed)
    expected_delta = router.predict(router_features[test])
    use_ensemble = expected_delta < -margin
    preds["Relative-error router"] = reference.copy()
    preds["Relative-error router"][np.flatnonzero(test)[use_ensemble]] = preds[LOW_RANK][test][use_ensemble]
    cutoff = float(np.quantile(risk[cal], .75))
    failure_cutoff = float(np.quantile(errors[cal], .75))
    meta = pd.DataFrame({"context": labels[:, 0], "perturbation": labels[:, 1], "partition": partition, "cells": sizes})
    metrics = pd.concat([meta[test].assign(model=model, **score(pred[test], y[test])) for model, pred in preds.items()], ignore_index=True)
    baserr = score(preds[TRANSFER][test], y[test])["rmse"]
    atlas = meta[test].assign(
        rmse=errors[test], reference_rmse=baserr, rmse_delta=errors[test] - baserr,
        risk=risk[test], flagged=risk[test] > cutoff, large_error=errors[test] > failure_cutoff,
        expected_delta=expected_delta, use_ensemble=use_ensemble,
        distance=dist[test], disagreement=disagreement[test], transfer_strength=transfer_strength[test],
    )
    top = np.argsort(-np.abs(y[test]), axis=1, kind="stable")[:, :min(10, len(genes))]
    top_genes = pd.DataFrame({
        "context": np.repeat(labels[test, 0], top.shape[1]),
        "perturbation": np.repeat(labels[test, 1], top.shape[1]),
        "gene": genes[top].ravel(),
        "observed_effect": np.take_along_axis(y[test], top, axis=1).ravel(),
        "predicted_effect": np.take_along_axis(preds[LOW_RANK][test], top, axis=1).ravel(),
        "transfer_effect": np.take_along_axis(preds[TRANSFER][test], top, axis=1).ravel(),
    })
    curves = []
    for name, values in {
        "Calibrated risk": risk[test], "Ensemble disagreement": disagreement[test],
        "Baseline distance": dist[test], "Transferred effect magnitude": transfer_strength[test],
    }.items():
        coverage, retained = risk_curve(errors[test], values)
        curves.append(pd.DataFrame({"signal": name, "coverage": coverage, "rmse": retained}))
    curves.append(pd.DataFrame({"signal": "Expected random retention", "coverage": coverage, "rmse": errors[test].mean()}))
    metrics_summary = metrics.groupby("model")[["rmse", "mae", "top50_mae", "top50_direction"]].mean()
    best = metrics_summary.drop(index="Relative-error router").rmse.idxmin()
    control_delta = atlas.rmse.to_numpy() - score(preds["Control"][test], y[test])["rmse"]
    reference_error = score(reference[test], y[test])["rmse"]
    shrinkage_delta = errors[test] - reference_error
    routed_error = score(preds["Relative-error router"][test], y[test])["rmse"]
    routing_delta = routed_error - reference_error
    all_curves = pd.concat(curves, ignore_index=True)
    orders = np.argsort(-np.abs(programs), axis=1)[:, :min(15, len(genes))]
    gene_programs = pd.DataFrame({"program": np.repeat(np.arange(rank) + 1, orders.shape[1]),
                                 "gene": genes[orders].ravel(),
                                 "loading": np.take_along_axis(programs, orders, axis=1).ravel()})
    large = atlas.large_error
    flag = atlas.flagged

    def correlation(values):
        if np.ptp(values) == 0 or np.ptp(atlas.rmse) == 0:
            return None
        return float(spearmanr(values, atlas.rmse).statistic)

    summary = {
        "dataset": "Synthetic fixture" if args.synthetic else args.dataset_name,
        "synthetic": args.synthetic, "source_sha256": digest, "seed": args.seed,
        "parameters": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "software": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "jax", "h5py", "matplotlib")},
        "genes": len(genes), "controls_by_context": {name: int(np.sum((dataset[1] == name) & dataset[3])) for name in contexts},
        "counts": {name: int(np.sum(partition == name)) for name in np.unique(partition)},
        "ridge": ridge, "rank": rank, "ensemble_members": args.members, "best_model": best,
        "paired_delta": float(atlas.rmse_delta.mean()), "paired_interval": interval(atlas.rmse_delta.to_numpy(), args.seed),
        "routing": {
            "ensemble_pairs": int(use_ensemble.sum()),
            "margin": None if np.isinf(margin) else float(margin),
            "delta": float(routing_delta.mean()),
            "interval": interval(routing_delta, args.seed),
            "oracle_delta": float(np.minimum(shrinkage_delta, 0.).mean()),
        },
        "shrinkage_delta": float(shrinkage_delta.mean()),
        "shrinkage_interval": interval(shrinkage_delta, args.seed),
        "control_delta": float(control_delta.mean()),
        "control_interval": interval(control_delta, args.seed),
        "rank_correlations": {name: correlation(atlas[name]) for name in ("risk", "distance", "disagreement", "transfer_strength")},
        "risk_coverage_area": all_curves.groupby("signal").rmse.mean().to_dict(),
        "flag_cutoff": cutoff, "large_error_cutoff": failure_cutoff,
        "flagged": int(flag.sum()), "coverage": float((~flag).mean()),
        "retained_rmse": float(atlas.loc[~flag, "rmse"].mean()) if (~flag).any() else None,
        "flagged_rmse": float(atlas.loc[flag, "rmse"].mean()) if flag.any() else None,
        "flag_precision": float(large[flag].mean()) if flag.any() else None,
        "flag_recall": float(flag[large].mean()) if large.any() else None,
        "large_error_prevalence": float(large.mean()),
        "average_precision": float(average_precision_score(large, atlas.risk)) if large.any() and (~large).any() else None,
        "spearman": correlation(atlas.risk), "distance_spearman": correlation(atlas.distance),
    }
    if args.distributions:
        extras["distributions"] = distributions(dataset, labels[test], {k: v[test] for k, v in preds.items()})
    if args.gene_sets:
        extras["gene_sets"] = gene_set_errors(args.gene_sets, genes, y[test], preds[LOW_RANK][test])
        summary["gene_sets_sha256"] = hashlib.sha256(args.gene_sets.read_bytes()).hexdigest()
    if args.permutations:
        summary["negative_control"] = permutation_test(y[test], preds[LOW_RANK][test], labels[test],
                                                       args.permutations, args.seed)
    summary["compute"] = {"jax_backend": backend, "device": jax.devices()[0].device_kind,
                          "analysis_seconds": time.perf_counter() - started}
    summary["analysis_tables"] = list(extras)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        **extras, "splits": meta, "pair_metrics": metrics, "benchmark": metrics_summary.reset_index(),
        "failure_atlas": atlas, "top_gene_errors": top_genes, "program_loadings": gene_programs,
        "risk_coverage": all_curves,
        "context_metrics": metrics.groupby(["context", "model"], as_index=False)[["rmse", "top50_direction"]].mean(),
    }.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    np.savez_compressed(args.out / "test_predictions.npz", genes=genes.astype(str), labels=labels[test].astype(str), actual=y[test],
                        **{name: prediction[test] for name, prediction in preds.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    from .render import render
    render(args.out)
    print(metrics_summary.to_string(float_format=lambda value: f"{value:.4f}"))


def main():
    parser = argparse.ArgumentParser(description="CellShift pair-transfer benchmark")
    parser.add_argument("--download", type=Path, metavar="H5AD")
    parser.add_argument("--inspect", type=Path, metavar="H5AD")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--input", type=Path)
    parser.add_argument("--dataset-name", default="Observed H5AD")
    parser.add_argument("--source-url")
    parser.add_argument("--context")
    parser.add_argument("--treatment")
    parser.add_argument("--control", action="append")
    parser.add_argument("--scale", choices=["counts", "processed"])
    parser.add_argument("--layer")
    parser.add_argument("--batch-column")
    parser.add_argument("--feature-note")
    parser.add_argument("--holdout-context", help="Reserve all treated pairs from this context for testing")
    parser.add_argument("--holdout-prefix", help="Hold out every context beginning with this prefix")
    parser.add_argument("--dose-column")
    parser.add_argument("--dose")
    parser.add_argument("--single-dose-confirmed", action="store_true")
    parser.add_argument("--representation", choices=["pca", "projection", "autoencoder", "constant"], default="pca")
    parser.add_argument("--panel-size", type=int, help="Select genes by source control variance")
    parser.add_argument("--distributions", action="store_true")
    parser.add_argument("--gene-sets", type=Path, help="CSV with gene_set and gene columns")
    parser.add_argument("--permutations", type=int, default=0)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--min-cells", type=int, default=20)
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    args = parser.parse_args()
    if args.download:
        download(args.download)
    elif args.inspect:
        import h5py
        from .data import strings
        with h5py.File(args.inspect) as file:
            for key in file["obs"]:
                values = np.unique(strings(file["obs"][key]))
                print(f"{key}: {len(values)} unique values, examples {values[:15].tolist()}")
            print("Layers:", list(file.get("layers", {})))
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
