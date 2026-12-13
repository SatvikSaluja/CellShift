"""Control-only representation fitting and post-prediction population diagnostics."""
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.random_projection import GaussianRandomProjection


def dense(matrix):
    return matrix.toarray() if issparse(matrix) else np.asarray(matrix)


def select_panel(dataset, held_out, count):
    matrix, context, treatment, control, genes, batch = dataset
    source = control.copy()
    if held_out:
        source &= ~np.isin(context, held_out)
    if source.sum() < 2 or count < 2:
        raise ValueError("Panel selection requires two source controls and at least two genes")
    if len(np.unique(genes)) != len(genes):
        raise ValueError("Provide unique gene identifiers for panel selection")
    controls = matrix[source].astype(np.float64)
    squares = controls.multiply(controls) if issparse(controls) else controls ** 2
    variance = np.asarray(squares.mean(axis=0)).ravel() - np.asarray(controls.mean(axis=0)).ravel() ** 2
    index = np.argsort(-variance, kind="stable")[:count]
    panel = pd.DataFrame({"gene": genes[index], "source_control_variance": variance[index]})
    return (matrix[:, index], context, treatment, control, genes[index], batch), panel


def encode(fit, baselines, method, source_contexts=None):
    width = min(16, *fit.shape)
    if method == "pca":
        states = PCA(width, svd_solver="randomized", random_state=19).fit(fit).transform(baselines)
    elif method == "projection":
        states = GaussianRandomProjection(width, random_state=19).fit(fit).transform(baselines - fit.mean(axis=0))
    elif method == "autoencoder":
        center = fit.mean(axis=0)
        network = MLPRegressor(hidden_layer_sizes=(width,), activation="tanh", random_state=19,
                               max_iter=200, batch_size=min(64, len(fit)), tol=1e-4)
        network.fit(fit - center, fit - center)
        states = np.tanh((baselines - center) @ network.coefs_[0] + network.intercepts_[0])
    elif method == "constant":
        return np.zeros((len(baselines), width), dtype=np.float32)
    else:
        raise ValueError(f"Unknown representation {method}")
    scale_states = states if source_contexts is None else states[source_contexts]
    return states / max(float(np.sqrt(np.mean(scale_states ** 2))), 1e-8)


def distributions(dataset, labels, predictions):
    """Compare unpaired marginal distributions after matched control translation."""
    matrix, context, treatment, control, _, batch = dataset
    levels = np.linspace(.05, .95, 19)
    records = []
    cache = {}
    for i, (name, drug) in enumerate(labels):
        target = (context == name) & (treatment == drug) & ~control
        strata = np.unique(batch[target]) if batch is not None else [None]
        for value in strata:
            mask = context == name if value is None else (context == name) & (batch == value)
            key = name, value
            if key not in cache:
                cache[key] = np.quantile(dense(matrix[mask & control]), levels, axis=0)
            baseline = cache[key]
            observed = np.quantile(dense(matrix[mask & target]), levels, axis=0)
            for model, effects in predictions.items():
                residual = observed - (baseline + effects[i])
                records.append({
                    "context": name, "perturbation": drug, "batch": value, "model": model,
                    "cells": int((target & mask).sum()), "quantile_mae": np.abs(residual).mean(),
                    "lower_tail_mae": np.abs(residual[0]).mean(),
                    "upper_tail_mae": np.abs(residual[-1]).mean(),
                    "iqr_mae": np.abs(residual[14] - residual[4]).mean(),
                })
    return pd.DataFrame(records)


def gene_set_errors(path, genes, observed, predicted):
    groups = pd.read_csv(path, dtype=str, keep_default_na=False)
    records = []
    for name, group in groups.groupby("gene_set"):
        mask = np.isin(genes, group.gene)
        if not mask.any():
            continue
        diff = predicted[:, mask] - observed[:, mask]
        records.append({"gene_set": name, "matched_genes": int(mask.sum()),
                        "requested_genes": group.gene.nunique(),
                        "mean_pair_rmse": np.sqrt((diff ** 2).mean(axis=1)).mean(),
                        "signed_bias": diff.mean()})
    if not records:
        raise ValueError("No gene-set identifiers overlap the evaluated panel")
    return pd.DataFrame(records)


def permutation_test(actual, prediction, labels, repeats, seed):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(labels[:, 0] == name) for name in np.unique(labels[:, 0])]
    def loss(index):
        return float(np.sqrt(((prediction[index] - actual) ** 2).mean(axis=1)).mean())

    index = np.arange(len(actual))
    observed = loss(index)
    null = []
    for _ in range(repeats):
        for rows in strata:
            index[rows] = rng.permutation(rows)
        null.append(loss(index))
    return {"observed_rmse": observed, "shuffled_mean_rmse": float(np.mean(null)),
            "permutations": repeats, "p_lower": (1 + sum(x <= observed for x in null)) / (1 + repeats)}
