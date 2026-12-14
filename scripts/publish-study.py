"""Build an analysis supplement from the completed study. Run from the repository root."""
import html
import json
from pathlib import Path
import shutil
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

root = Path("runs/full")
site = Path("docs/study")
site.mkdir(exist_ok=True)
runs = pd.read_csv(root / "comparison.csv")
if len(runs) != 8 or set(runs.Dataset) != {"OP3", "sci-Plex3"}:
    raise ValueError("Complete all eight study tasks before publishing")
green = "#105e50"
ink = "#172c25"


def interval(values):
    random = np.random.default_rng(42)
    boot = random.choice(values, (3000, len(values))).mean(axis=1)
    return np.quantile(boot, [.025, .975])


def page(pdf, title, paragraphs, figure=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.09, .94, "CELLSHIFT    /    REPRESENTATION STUDY", weight="bold", color=green)
    fig.text(.09, .875, title, size=21, weight="bold", color=ink)
    y = .82
    for paragraph in paragraphs:
        lines = fill(paragraph, 84)
        fig.text(.09, y, lines, va="top", size=11, color=ink, linespacing=1.4)
        y -= .020 * len(lines.splitlines()) + .023
    if figure:
        ax = fig.add_axes([.06, .07, .88, min(.36, y - .08)])
        ax.imshow(plt.imread(figure))
        ax.axis("off")
    fig.text(.09, .04, "CellShift    /    " + str(pdf.get_pagecount() + 1), color=green)
    pdf.savefig(fig)
    plt.close(fig)


sections = []
records = []
with PdfPages(site / "Study.pdf", metadata={"Title": "CellShift | Representation and population study"}) as pdf:
    page(pdf, "Can a better cell representation transfer?", [
        "We compare four control-state representations on two public drug-response datasets. "
        "Every experiment fits its own models within one dataset. The second dataset tests whether a pattern repeats "
        "after retraining. Transferring a frozen model between datasets remains an open question.",
        "One cell context by compound pair is withheld per eligible compound. We use disjoint held-out compounds for "
        "tuning, calibration and testing, while retaining training observations in other contexts. We require 20 cells "
        "per pair and retain the 1,000 genes with greatest control variance. The source sci-Plex3 release already "
        "restricts the available genes to 2,000. OP3 uses raw counts normalized per cell and log transformed.",
        "All variants use matched controls. Each gate receives a PCA embedding, Gaussian projection, a tanh "
        "autoencoder embedding, or a constant zero vector. The latter removes state information from the gate. "
        "The eight-member ensemble learns a low-rank response basis from training pairs. Tuning chooses rank. "
        "Calibration estimates error from disagreement, control distance and source response magnitude.",
        "Each comparison uses identical test pairs and gene panels within a dataset. We resample pairs 3,000 times "
        "for descriptive 95% intervals on differences from PCA. The permutation check shuffles predicted "
        "profiles within context 999 times. Its lower-tail p-value assumes exchangeability. Multiple comparisons "
        "and reuse of the original sci-Plex3 split make these analyses exploratory.",
        "Data sources include Srivatsan et al., Science, doi:10.1126/science.aax6234 (scFATE release), and "
        "Open Problems Perturbation Prediction (NeurIPS 2024). Gene-set summaries use the Enrichr MSigDB Hallmark "
        "2020 collection. Input checksums and configuration accompany the research code.",
    ])
    for dataset, rows in runs.groupby("Dataset", sort=False):
        prefix = rows.iloc[0].Run.rsplit("-", 1)[0]
        base = root / (prefix + "-pca")
        split = (base / "splits.csv").read_bytes()
        panel = (base / "panel.csv").read_bytes()
        reference = None
        details = []
        links = []
        if list(rows.Run) != [f"{prefix}-{method}" for method in ("pca", "projection", "autoencoder", "constant")]:
            raise ValueError("Unexpected representation order")
        for identifier in rows.Run:
            path = root / identifier
            if (path / "splits.csv").read_bytes() != split or (path / "panel.csv").read_bytes() != panel:
                raise ValueError("Unmatched split or gene panel")
            manifest = json.loads((path / "summary.json").read_text())
            method = manifest["parameters"]["representation"]
            dest = site / identifier / "site"
            shutil.copytree(path / "site", dest, dirs_exist_ok=True)
            shutil.copy2(path / "pair_metrics.csv", dest / "pair_metrics.csv")
            manifest["parameters"]["out"] = str(path)
            (dest / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
            links.append(f'<a href="{identifier}/site/index.html">{method}</a>')
            metrics = pd.read_csv(path / "pair_metrics.csv")
            errors = metrics[metrics.model == "Low-rank ensemble"].rmse.to_numpy()
            if method == "pca":
                reference = errors
            low, high = interval(errors - reference)
            record = {"dataset": dataset, "method": method, "pairs": len(errors),
                      "rmse": errors.mean(), "delta_pca": (errors-reference).mean(),
                      "low": low, "high": high, "risk_rho": manifest["spearman"],
                      "shuffle_p": manifest["negative_control"]["p_lower"],
                      "cpu_seconds": manifest["compute"]["analysis_seconds"]}
            records.append(record)
            details.append(record)
        frame = pd.DataFrame(details)
        best = frame.loc[frame.rmse.idxmin()]
        strongest = frame.loc[frame.risk_rho.idxmax()]
        models = pd.read_csv(base / "benchmark.csv").set_index("model")
        simple = models.loc["Shrunken transfer", "rmse"]
        quantiles = pd.read_csv(base / "quantile_transfer.csv")
        sets = pd.read_csv(base / "hallmark.csv")
        for file in ("hallmark.csv", "quantile_transfer.csv"):
            shutil.copy2(base / file, site / f"{prefix}-{file}")
        well_covered = sets[sets.matched_genes >= 20]
        annotation = ""
        if not well_covered.empty:
            top = well_covered.nlargest(1, "mean_pair_rmse").iloc[0]
            annotation = (f" Among sets with at least 20 matches, {top.gene_set} had highest error "
                          f"({top.mean_pair_rmse:.4f}, {top.matched_genes} matched genes).")
        figure = site / f"{prefix}.png"
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
        for ax, col, title in zip(axes, ["rmse", "risk_rho"], ["Mean pair RMSE · lower is better", "Risk–error correlation · higher is better"]):
            bars = ax.barh(frame.method, frame[col], color=[green, "#468777", "#c67a43", "#788397"])
            ax.bar_label(bars, fmt="%.4f", padding=4)
            ax.set_xlim(min(0, frame[col].min()*1.2), max(.001, frame[col].max()*1.3))
            ax.set_title(title)
            ax.spines[["top","right","left"]].set_visible(False)
        fig.savefig(figure, dpi=140)
        plt.close(fig)
        atlas = pd.read_csv(base / "failure_atlas.csv")
        detected = int((atlas.flagged & atlas.large_error).sum())
        paragraphs = [
            f"{len(reference)} test pairs. The lowest observed ensemble RMSE was {best.rmse:.5f} with "
            f"{best.method}. Shrunken transfer scored {simple:.5f}. The highest risk–error correlation was "
            f"{strongest.risk_rho:.3f} with {strongest.method}.",
            f"Autoencoder minus PCA RMSE was {frame.iloc[2].delta_pca:+.5f} "
            f"(paired 95% interval {frame.iloc[2].low:+.5f} to {frame.iloc[2].high:+.5f}). "
            "The paired interval conditions on this split and the fitted models.",
            f"With PCA the calibration threshold flagged {atlas.flagged.sum()} pairs and identified "
            f"{detected} of {atlas.large_error.sum()} large errors. Mean RMSE was "
            f"{atlas.loc[atlas.flagged, 'rmse'].mean():.4f} for flagged pairs and "
            f"{atlas.loc[~atlas.flagged, 'rmse'].mean():.4f} for retained pairs.",
            f"Distribution errors average over {len(quantiles)} pair and batch groups. Transferring marginal quantile "
            f"shifts scored {quantiles.transfer_mae.mean():.5f} MAE versus {quantiles.vehicle_mae.mean():.5f} for "
            f"matched vehicle alone. Interquartile range errors were {quantiles.transfer_iqr.mean():.5f} and "
            f"{quantiles.vehicle_iqr.mean():.5f}, respectively.",
            f"{len(sets)} Hallmark sets overlapped the PCA panel. The downloadable table reports gene coverage, "
            "signed bias and mean pair RMSE. Gene sets overlap and their errors depend on expression scale." + annotation,
        ]
        page(pdf, dataset, paragraphs, figure)
        sections.append(f'<section><h2>{html.escape(dataset)}</h2>' +
                        ''.join(f'<p>{html.escape(p)}</p>' for p in paragraphs) +
                        f'<img src="{figure.name}" alt="Model error and risk correlations for four representations">' +
                        '<h3>Open a run</h3><nav>' + ''.join(links) + '</nav>' +
                        f'<nav><a href="{prefix}-hallmark.csv">Gene-set errors</a>'
                        f'<a href="{prefix}-quantile_transfer.csv">Population results</a></nav></section>')
    page(pdf, "What the distribution test measures", [
        "Each context has a distribution of expression values for every gene. The mean-response benchmark can "
        "miss changes in spread. We compare the 5th through 95th percentiles in steps of five percentage points "
        "within each matched group. Per-run dashboards show the effect of translating controls by each point prediction.",
        "The additional quantile-transfer baseline allows spread to change. For each compound we estimate "
        "treated minus vehicle quantiles in training contexts, weighting batches by treated cell counts and "
        "then averaging contexts equally. We add this profile to target vehicle quantiles, clip negative "
        "values to zero and sort quantiles per gene. The observed target contributes only to scoring.",
        "These marginal summaries leave joint gene dependence and individual trajectories unresolved. "
        "Sensitivity and resistance require independent response labels. Sparse expression, batch composition "
        "and differing group sizes can affect tail estimates.",
        "The software records analysis time from data loading to metric generation. Runs used CPU JAX. Timings "
        "include compilation and exclude report rendering and the separate population analysis. They are single "
        "observations on a shared host. GPU and cluster performance remain unmeasured.",
        "Each source uses a different expression panel and scale. Compare models within dataset. Independent "
        "replication with new splits, additional donors and separately measured drug-response outcomes would "
        "be needed to assess broader generalization.",
    ])
pd.DataFrame(records).to_csv(site / "comparison.csv", index=False)
(site / "index.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CellShift | Representation study</title>
<style>body{max-width:960px;margin:auto;padding:30px 5%;background:#faf9f5;color:#172c25;font:17px/1.6 system-ui}
h1,h2{font:normal clamp(32px,5vw,55px)/1.12 Georgia}h2{font-size:36px}section{margin:42px 0;border-top:1px solid #cad7cf}
nav{display:flex;flex-wrap:wrap;gap:18px;margin:14px 0}a{color:#105e50;text-underline-offset:4px}img{width:100%}</style>
<a href="../">← CellShift</a><p><a href="../research/validation/"><strong>Validation across five seeds, GDSC2 and Tahoe</strong></a> · Representation rankings changed across splits.</p><h1>How well does cell state predict response?</h1>
<p>Four representations, two independently fitted datasets. Compare models within each dataset.</p>
<p>On the original split, the autoencoder lowered ensemble RMSE on sci-Plex3 and raised it on OP3. PCA ranked errors most accurately on that split in both datasets. Across five splits, the autoencoder beat PCA three times per dataset. Transferring expression quantiles produced higher error than matched controls on both.</p>
<nav><a href="Study.pdf">Read the study</a><a href="comparison.csv">Download results</a></nav>""" +
"".join(sections) + "</html>")

landing = Path("docs/sciplex3.html")
original = landing.read_text()
if 'href="study/"' not in original:
    landing.write_text(original.replace('<a href="#benchmark">', '<a href="study/">Two-dataset study</a><a href="#benchmark">'))
