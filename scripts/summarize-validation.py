"""Summarize the fixed split, five sensitivity splits, and three held-out contexts."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cellshift.render import make_report

runs = Path("runs")
primary = runs / "sciplex3"
experiments = [
    ("Primary", primary),
    *[(f"Seed {seed}", runs / "sensitivity" / str(seed)) for seed in range(20261212, 20261217)],
    *[(f"Hold out {name}", runs / "leave-context-out" / name) for name in ("A549", "K562", "MCF7")],
]
records = []
for name, path in experiments:
    manifest = json.loads((path / "summary.json").read_text())
    metrics = pd.read_csv(path / "benchmark.csv").set_index("model")
    atlas = pd.read_csv(path / "failure_atlas.csv")
    baseline = pd.read_csv(path / "pair_metrics.csv").query("model == 'Shrunken transfer'")
    fallback = atlas.merge(baseline[["context", "perturbation", "rmse"]],
                           on=["context", "perturbation"], suffixes=("", "_shrunken"),
                           validate="one_to_one")
    if len(fallback) != manifest["counts"]["test"]:
        raise ValueError(f"Missing test predictions for {name}")
    fallback_rmse = fallback.rmse.where(~fallback.flagged, fallback.rmse_shrunken).mean()
    records.append({
        "experiment": name, "test_pairs": manifest["counts"]["test"],
        "rmse_winner": manifest["best_model"],
        "top50_mae_winner": metrics.top50_mae.idxmin(),
        "ensemble_minus_transfer": manifest["paired_delta"],
        "ensemble_minus_shrunken": manifest["shrinkage_delta"],
        "ensemble_minus_control": manifest["control_delta"],
        "risk_spearman": manifest["spearman"],
        "disagreement_spearman": manifest["rank_correlations"]["disagreement"],
        "coverage": manifest["coverage"],
        "router_ensemble_pairs": manifest["routing"]["ensemble_pairs"],
        "router_minus_shrunken": manifest["routing"]["delta"],
        "oracle_minus_shrunken": manifest["routing"]["oracle_delta"],
        "fallback_rmse": fallback_rmse,
        "fallback_minus_ensemble": fallback_rmse - metrics.loc["Low-rank ensemble", "rmse"],
        "fallback_minus_shrunken": fallback_rmse - metrics.loc["Shrunken transfer", "rmse"],
    })

table = pd.DataFrame(records)
table.to_csv(primary / "site" / "validation.csv", index=False)
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
for ax, columns, labels, title in (
    (left, ["ensemble_minus_transfer", "ensemble_minus_shrunken", "ensemble_minus_control"],
     ["Same-perturbation mean", "Shrunken transfer", "Zero change"], "Ensemble RMSE minus baseline"),
    (middle, ["router_minus_shrunken", "fallback_minus_shrunken", "oracle_minus_shrunken"],
     ["Relative-error router", "Absolute-risk fallback", "Hindsight oracle"], "Policy RMSE minus shrunken transfer"),
    (right, ["risk_spearman", "disagreement_spearman"], ["Calibrated risk", "Ensemble disagreement"],
     "Spearman correlation with error"),
):
    for column, label in zip(columns, labels):
        ax.plot(table.index, table[column], marker="o", label=label)
    ax.axhline(0, linewidth=.7, color="#52635a")
    ax.axvline(5.5, linewidth=.7, linestyle="--", color="#52635a")
    ax.set(xticks=table.index, xticklabels=["Primary", "S1", "S2", "S3", "S4", "S5", "A549", "K562", "MCF7"], title=title)
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=.2)
fig.savefig(primary / "site" / "validation.png", dpi=160)
plt.close(fig)

def describe(rows):
    return (
        f"The ensemble had lower RMSE than shrunken transfer in {sum(rows.ensemble_minus_shrunken < 0)} of {len(rows)} runs. "
        f"Risk–error Spearman correlation ranged from {rows.risk_spearman.min():.3f} to {rows.risk_spearman.max():.3f}."
    )

section = (
    '<section id="validation"><h2>Validation beyond the primary split</h2>'
    f'<p><strong>Five additional pair splits.</strong> {describe(table.iloc[1:6])} '
    'These splits reuse observations and summarize sensitivity to split assignment.</p>'
    f'<p><strong>Three held-out cell lines.</strong> {describe(table.iloc[6:])} '
    'Target vehicle profiles are available and all target treated responses are excluded from fitting and calibration.</p>'
    '<p><strong>Fallback policy.</strong> The calibration threshold switches flagged cases to shrunken transfer. '
    f'This reduced RMSE relative to always using the ensemble in {sum(table.fallback_minus_ensemble < 0)} of {len(table)} runs '
    f'and relative to always using shrunken transfer in {sum(table.fallback_minus_shrunken < 0)} of {len(table)} runs.</p>'
    '<p><strong>Relative-error router.</strong> '
    f'It beat always-shrunken transfer in {sum(table.router_minus_shrunken < 0)} of {len(table)} runs. '
    f'The largest increase in RMSE was {table.router_minus_shrunken.max():.4f}. '
    'Shrunken transfer is the default for a new cell line. The CSV includes routing counts, observed gains and a hindsight oracle.</p>'
    '<figure><img src="validation.png" alt="Baseline deltas, routing, and error-ranking results across all nine runs"></figure>'
    '<p><a href="validation.csv">Download the validation results</a></p></section>'
)
page = primary / "site" / "index.html"
content = page.read_text()
if 'id="validation"' not in content:
    content = content.replace('<a href="#atlas">', '<a href="#validation">Validation</a><a href="#atlas">')
    content = content.replace('<section id="atlas">', section + '\n<section id="atlas">')
else:
    start = content.index('<section id="validation">')
    end = content.index('<section id="atlas">', start)
    content = content[:start] + section + "\n" + content[end:]
page.write_text(content)
make_report(
    primary, json.loads((primary / "summary.json").read_text()),
    pd.read_csv(primary / "benchmark.csv"), pd.read_csv(primary / "failure_atlas.csv"),
    pd.read_csv(primary / "top_gene_errors.csv"), validation=table,
)
shutil.copy2(primary / "CellShift-report.pdf", primary / "site" / "CellShift-report.pdf")
print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
