"""Compare empirical marginal distributions without pairing individual cells."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .analysis import dense, gene_set_errors
from .data import load_h5ad


def quantile_transfer(dataset, split):
    matrix, context, drug, control, _, batch = dataset
    levels = np.linspace(.05, .95, 19)
    controls = {}

    def groups(name, treatment):
        target = (context == name) & (drug == treatment) & ~control
        for stratum in np.unique(batch[target]) if batch is not None else [None]:
            matched = context == name
            if batch is not None:
                matched &= batch == stratum
            key = (name, stratum)
            if key not in controls:
                controls[key] = np.quantile(dense(matrix[matched & control]), levels, axis=0)
            cells = matrix[matched & target]
            yield cells.shape[0], controls[key], np.quantile(dense(cells), levels, axis=0)

    results = []
    for row in split[split.partition == "test"].itertuples():
        sources = split[(split.partition == "train") & (split.perturbation == row.perturbation)]
        if sources.empty or row.context in set(sources.context):
            raise ValueError("Invalid transfer split")
        changes = []
        for source in sources.itertuples():
            delta = sum(n * (treated - vehicle) for n, vehicle, treated in groups(source.context, row.perturbation))
            changes.append(delta / source.cells)
        transfer = np.mean(changes, axis=0)
        for n, vehicle, observed in groups(row.context, row.perturbation):
            # Rearrangement restores monotonicity after transferring quantile differences.
            predicted = np.sort(np.maximum(0., vehicle + transfer), axis=0)
            result = {"context": row.context, "perturbation": row.perturbation, "cells": n}
            for label, estimate in [("vehicle", vehicle), ("transfer", predicted)]:
                error = estimate - observed
                result[label + "_mae"] = np.abs(error).mean()
                result[label + "_iqr"] = np.abs(error[14] - error[4]).mean()
            results.append(result)
    return pd.DataFrame(results)


def analyze(root):
    params = json.loads((root / "summary.json").read_text())["parameters"]
    data = load_h5ad(params["input"], params["context"], params["treatment"], params["control"],
                     params["scale"], params["dose_column"], params["dose"], params["layer"],
                     params["batch_column"])
    with np.load(root / "test_predictions.npz", allow_pickle=False) as arrays:
        genes = pd.read_csv(root / "panel.csv", keep_default_na=False).gene.to_numpy()
        index = pd.Index(data[4]).get_indexer(genes)
        if (index < 0).any():
            raise ValueError("Prediction panel missing from input")
        selected = (data[0][:, index], *data[1:4], genes, data[5])
        sets = gene_set_errors(Path("data/hallmark.csv"), genes, arrays["actual"], arrays["Low-rank ensemble"])
        sets.to_csv(root / "hallmark.csv", index=False)
    split = pd.read_csv(root / "splits.csv", keep_default_na=False)
    result = quantile_transfer(selected, split)
    result.to_csv(root / "quantile_transfer.csv", index=False)
    print(result.mean(numeric_only=True))


if __name__ == "__main__":
    import sys
    analyze(Path(sys.argv[1]))
