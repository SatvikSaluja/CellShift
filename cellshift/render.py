import html
import json
import shutil
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

INK = "#16231e"
GREEN = "#146750"
MUTED = "#54655c"


def charts(root, atlas, curves, context, synthetic):
    prefix = "Synthetic · " if synthetic else ""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for name, data in curves.groupby("signal", sort=False):
        style = "--" if name.startswith("Expected") else "-"
        left.plot(data.coverage, data.rmse, style, label=name, linewidth=1.5)
    left.set(title=prefix + "Risk versus coverage", xlabel="Fraction retained", ylabel="Mean pair RMSE")
    left.legend(fontsize=7, frameon=False)
    for name, data in atlas.groupby("context"):
        right.scatter(data.distance, data.rmse, s=24, alpha=.65, label=name)
    right.set(title="Baseline context shift", xlabel="Distance to nearest source context", ylabel="Pair RMSE")
    right.legend(fontsize=7, frameon=False)
    for axis in (left, right):
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "reliability.png", dpi=160)
    plt.close(fig)

    ordered = atlas.sort_values("perturbation")
    matrix = ordered.pivot(index="context", columns="perturbation", values="rmse_delta")
    fig, ax = plt.subplots(figsize=(11, max(3.0, len(matrix) * .4 + 1.8)), layout="constrained")
    extreme = max(float(np.abs(atlas.rmse_delta).max()), 1e-8)
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("#eeeeea")
    plotted = ax.imshow(matrix, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -extreme, extreme))
    for row in atlas[atlas.flagged].itertuples():
        ax.scatter(matrix.columns.get_loc(row.perturbation), matrix.index.get_loc(row.context),
                   s=12, marker="x", c="#141a17")
    ax.set(yticks=np.arange(len(matrix)), yticklabels=matrix.index, xticks=[],
           xlabel="Held-out perturbations, ordered by label · × marks flagged pairs",
           title=prefix + "Failure atlas")
    fig.colorbar(plotted, ax=ax, orientation="horizontal", shrink=.7,
                 label="Ensemble RMSE minus same-perturbation mean RMSE")
    fig.savefig(root / "atlas.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    context.pivot(index="context", columns="model", values="rmse").plot.bar(ax=ax, rot=0, width=.82)
    ax.set(title=prefix + "Transfer error by target context", xlabel="", ylabel="Mean pair RMSE")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(root / "contexts.png", dpi=160)
    plt.close(fig)


def fmt(value):
    return "Unavailable" if value is None or pd.isna(value) else f"{value:.4f}"


def make_report(root, summary, table, atlas, top_genes, validation=None):
    dataset_description = (
        "Synthetic fixture. Every number and figure in this report comes from simulated data. "
        "The simulation exercises the benchmark and supports no biological conclusion."
        if summary["synthetic"] else
        "Observed data supplied through H5AD. Results apply to the dataset, expression scale, controls "
        "and intervention filter recorded in the run manifest."
    )
    source_url = summary["parameters"].get("source_url")
    provenance = [f"Dataset release: {source_url}"] if source_url else []
    feature_note = summary["parameters"].get("feature_note")
    batch = summary["parameters"].get("batch_column")
    target = summary["parameters"].get("holdout_context") or summary["parameters"].get("holdout_prefix")
    split_description = (
        f"All treated observations from {target} are withheld from fitting and calibration. Its vehicle measurements "
        "provide the target baseline. Tuning and calibration use held-out pairs in source contexts. "
        "The source split's test rows remain unused."
        if target else
        "The benchmark assigns at most one pair per perturbation to tuning, calibration or test. "
        "Other eligible contexts for that perturbation remain in training. The seed fixes assignments. "
        "Pair eligibility uses cell counts and metadata. Each retained intervention condition contributes equally to metrics."
    )
    matching = (
        f"Vehicle expression is matched by context and {batch}, then weighted by treated cell counts across batches."
        if batch else "Vehicle expression is matched within the target context."
    )
    low, high = summary["paired_interval"]
    control_low, control_high = summary["control_interval"]
    shrink_low, shrink_high = summary["shrinkage_interval"]
    signals = summary["rank_correlations"]
    area = summary["risk_coverage_area"]
    top_model = table.sort_values("top50_mae").iloc[0]
    counts = ", ".join(f"{key} {value}" for key, value in sorted(summary["counts"].items()))
    context_names = (f"{len(summary["controls_by_context"])} donor–cell-type contexts"
                     if summary["parameters"].get("holdout_prefix") else
                     ", ".join(sorted(summary["controls_by_context"])))
    worst = atlas.nlargest(3, "rmse_delta")
    examples = [
        f"{r.context} / {r.perturbation}. Ensemble RMSE {r.rmse:.4f}, reference RMSE {r.reference_rmse:.4f}, "
        f"flagged {'yes' if r.flagged else 'no'}."
        for r in worst.itertuples()
    ]
    largest = worst.iloc[0]
    genes = top_genes[(top_genes.context == largest.context) & (top_genes.perturbation == largest.perturbation)]
    example = genes.assign(error=(genes.observed_effect - genes.predicted_effect).abs()).nlargest(1, "error").iloc[0]
    gene_example = (
        f"For {largest.context} / {largest.perturbation}, {example.gene} shifted by "
        f"{example.observed_effect:+.3f}. The ensemble predicted {example.predicted_effect:+.3f} "
        f"and the transfer mean predicted {example.transfer_effect:+.3f} on the same expression scale."
    )
    pages = [
        ("CellShift", [
            "A virtual cell that knows when it is wrong",
            dataset_description,
            "We ask whether a predictor can estimate the average transcriptional response for a held-out "
            "cellular context × perturbation pair, and whether its pre-outcome risk score identifies large errors. "
            "Every evaluated intervention occurs in another training context and the target context has matched controls.",
            "The project takes its research motivation from MVCBench and complementary context-generalization "
            "benchmarks. The experiment isolates held-out pairs within a dataset with observed control states.",
            f"This run used {summary['genes']} expression features across {context_names}. Pair counts were {counts}. "
            f"Among base models, {summary['best_model']} had the lowest mean test RMSE.",
            f"The ensemble minus same-perturbation mean RMSE difference was {summary['paired_delta']:+.4f}. "
            f"The paired bootstrap 95% interval was [{low:+.4f}, {high:+.4f}]. "
            f"Against zero change, the difference was {summary['control_delta']:+.4f} "
            f"[{control_low:+.4f}, {control_high:+.4f}]. "
            f"Against shrunken transfer, the difference was {summary['shrinkage_delta']:+.4f} "
            f"[{shrink_low:+.4f}, {shrink_high:+.4f}]. "
            f"{top_model.model} had the lowest top-50 MAE ({top_model.top50_mae:.4f}).",
            *provenance,
            "Li et al. MVCBench. Nature Communications (2026). doi:10.1038/s41467-026-80303-3",
            "Benchmarking algorithms for generalizable single-cell perturbation response prediction. "
            "Nature Methods. doi:10.1038/s41592-025-02980-0",
        ], None),
        ("Design and models", [
            split_description,
            "For raw counts, each cell is library-normalized to 10,000 counts and log1p transformed. "
            "The outcome is the mean treated expression vector minus the mean matched vehicle vector in the target context. "
            "Processed inputs retain their supplied expression scale. " + matching,
            f"Baseline representation: {summary['parameters'].get('representation', 'pca')}. "
            "The mean vehicle vector from each context is mapped into that "
            "basis. Target-context control observations are available at prediction time.",
            "The control predictor outputs zero change. The transfer mean averages available training responses to the same "
            "intervention. Additive regression uses context and intervention indicators. Ridge regression additionally "
            "uses baseline-state by intervention interactions. Shrunken transfer scales the same-perturbation mean toward zero using a single weight selected by tuning mean pair RMSE.",
            "The proposed predictor learns a training-only truncated SVD basis U for perturbation-response vectors. "
            "In that basis it fits a perturbation embedding z and a linear baseline-state gate g. "
            "The decoder computes U[z × (1 + g)]. Separate positive Bayesian-bootstrap weights perturb member fits "
            "while retaining each intervention's training support.",
            f"Tuning selected rank {summary['rank']}, ridge penalty {summary['ridge']['alpha']}, "
            f"and ridge interaction scale {summary['ridge']['interaction_scale']}. "
            f"The ensemble averages {summary['ensemble_members']} member predictions.",
        ], None),
        ("Prediction accuracy", [
            "RMSE and MAE are computed over expression features, then averaged over held-out pairs. "
            "Top-50 MAE and sign accuracy use genes ranked by absolute observed response within each pair. "
            "This outcome-dependent ranking is used only to score predictions. Exact zero observed effects are excluded from the sign denominator.",
            "The primary comparison resamples held-out pairs with replacement to estimate a paired interval. "
            "Each tested perturbation appears once, and the interval is conditional on the fixed contexts and split.",
            *[f"{r.model}   |   RMSE {fmt(r.rmse)}   |   MAE {fmt(r.mae)}   |   "
              f"Top-50 MAE {fmt(r.top50_mae)}   |   Direction {fmt(r.top50_direction)}"
              for r in table.sort_values("rmse").itertuples()],
        ], "contexts.png"),
        ("Reliability and context shift", [
            "The relative-error router regresses ensemble minus shrunken-transfer RMSE on the three risk features "
            "and the distance between predictions. A cross-fitted margin governs when it selects the ensemble.",
            "Calibration regresses held-out RMSE on ensemble disagreement, nearest matched-source baseline distance, "
            "and the magnitude of the transferred response. The calibration partition sets both the flagging threshold "
            "and the definition of a large error at their respective 75th percentiles.",
            f"Test Spearman correlation was {fmt(summary['spearman'])} for calibrated risk and "
            f"{fmt(summary['distance_spearman'])} for baseline distance alone. The flagging rule retained "
            f"{summary['coverage']:.0%} of pairs with mean RMSE {fmt(summary['retained_rmse'])}. "
            f"Flagged pairs had mean RMSE {fmt(summary['flagged_rmse'])}.",
            f"Disagreement alone gave Spearman {fmt(signals['disagreement'])}. Transferred response magnitude gave "
            f"{fmt(signals['transfer_strength'])}. Area under the discrete risk–coverage curve was "
            f"{fmt(area['Calibrated risk'])} for calibrated risk and {fmt(area['Ensemble disagreement'])} for disagreement.",
            f"Flag precision was {fmt(summary['flag_precision'])}, recall was {fmt(summary['flag_recall'])}, "
            f"and test large-error prevalence was {fmt(summary['large_error_prevalence'])}. "
            "Random retention has expected mean RMSE equal to the full test mean at each coverage.",
        ], "reliability.png"),
        ("Failure atlas and limitations", [
            "The atlas shows error relative to the same-perturbation mean. A positive difference identifies "
            "pairs where the ensemble produced larger RMSE. Crosses show predictions marked unreliable before evaluation.",
            *examples,
            gene_example,
            "The accompanying tables link each pair to its largest observed expression changes and predicted directions. "
            "High-loading genes from one ensemble member support inspection of its statistical programs.",
            "Cell-type and cell-line conclusions are conditional on the input data. The design evaluates mean expression "
            "shifts. It leaves single-cell distributions, entirely new interventions, external datasets, independent "
            "batch replication and causal program validation open. Baseline distance has limited resolution with few contexts.",
            *([feature_note] if feature_note else []),
            "Reproducibility files include the partition manifest, all pair metrics, test prediction arrays, "
            "calibration summary, gene-level errors, program loadings, dependency versions and the observed input hash when applicable.",
        ], "atlas.png"),
    ]
    if validation is not None:
        held_out = validation.iloc[6:]
        pages.append(("Validation across splits and cell lines", [
            "Five additional split seeds assess sensitivity to pair assignment. Each split fits and tunes its own models "
            "and calibrates risk separately. The runs reuse observations, so their results are descriptive.",
            "Three additional runs withhold all treated responses from one cell line at a time. Vehicle profiles from the "
            "target line provide its baseline. Model fitting, tuning and risk calibration use source responses.",
            *[
                f"{row.experiment} included {row.test_pairs} pairs. {row.rmse_winner} led the base models on mean RMSE. "
                f"The risk–error Spearman correlation was {row.risk_spearman:.3f}."
                for row in held_out.itertuples()
            ],
            "Switching flagged predictions to shrunken transfer used the fixed calibration threshold. The hybrid "
            f"reduced mean RMSE versus the ensemble in {sum(validation.fallback_minus_ensemble < 0)} of 9 runs and "
            f"versus shrunken transfer alone in {sum(validation.fallback_minus_shrunken < 0)} of 9 runs.",
            f"The relative-error router beat shrunken transfer in {sum(validation.router_minus_shrunken < 0)} "
            f"of {len(validation)} runs. Its margin was selected using out-of-fold predictions on the calibration set. "
            "The hindsight oracle chooses the lower-error model for each test pair and estimates the available headroom.",
            "The webpage includes a downloadable table for all nine runs. The three cell-line holdouts share a "
            "dataset and gene panel. Their results assess transfer across cell lines within this experimental release.",
        ], "site/validation.png"))
    with PdfPages(root / "CellShift-report.pdf", metadata={"Title": "CellShift research report", "Author": "CellShift"}) as pdf:
        for number, (title, paragraphs, plot) in enumerate(pages, start=1):
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            fig.text(.10, .955, "CELLSHIFT  /  " + summary["dataset"].upper(), color=GREEN, size=10, weight="bold")
            fig.text(.10, .899, title, color=INK, size=25, weight="bold")
            y = .850
            for paragraph in paragraphs:
                wrapped = fill(paragraph, 87)
                fig.text(.10, y, wrapped, color=INK, size=10.5, va="top", linespacing=1.45)
                y -= (.019 * (wrapped.count("\n") + 1) + .019)
            if plot:
                height = min(.31, y - .073)
                ax = fig.add_axes([.08, .064, .84, height])
                ax.imshow(plt.imread(root / plot))
                ax.axis("off")
            fig.text(.10, .030, f"CellShift research report     /     {number} of {len(pages)}", size=9, color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)


def make_site(root, summary, table, atlas):
    site = root / "site"
    site.mkdir(exist_ok=True)
    for name in ("atlas.png", "contexts.png", "reliability.png", "benchmark.csv", "failure_atlas.csv",
                 "splits.csv", "summary.json", "top_gene_errors.csv", "program_loadings.csv",
                 "risk_coverage.csv", "context_metrics.csv", "CellShift-report.pdf"):
        shutil.copy2(root / name, site / name)
    analysis = []
    for key in summary.get("analysis_tables", []):
        shutil.copy2(root / f"{key}.csv", site / f"{key}.csv")
        analysis.append(f'<a href="{key}.csv">{key.replace("_", " ").title()} CSV</a>')
    sections = []
    if "distributions" in summary.get("analysis_tables", []):
        quantiles = pd.read_csv(root / "distributions.csv")
        columns = ["quantile_mae", "lower_tail_mae", "upper_tail_mae", "iqr_mae"]
        grouped = quantiles.groupby("model")[columns].mean().reset_index()
        sections.append("<h2>Response distributions</h2><p>Mean errors across pair–batch groups. Each model "
                        "translates matched vehicle quantiles by its predicted mean shift. Translation preserves "
                        "the interquartile range, so spread error is shared across models.</p>" +
                        grouped.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}"))
    if "gene_sets" in summary.get("analysis_tables", []):
        sets = pd.read_csv(root / "gene_sets.csv")
        sections.append("<h2>Gene-set errors</h2>" + sets.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}"))
    if "negative_control" in summary:
        null = summary["negative_control"]
        sections.append(f"<h2>Within-context shuffle</h2><p>Ensemble RMSE {null['observed_rmse']:.4f}, "
                        f"shuffled mean {null['shuffled_mean_rmse']:.4f}, lower-tail permutation "
                        f"p = {null['p_lower']:.4g} over {null['permutations']} permutations.</p>")
    template = Path(__file__).with_name("site.html").read_text()
    stats = table.sort_values("rmse").rename(columns={
        "model": "Model", "rmse": "RMSE", "mae": "MAE",
        "top50_mae": "Top-50 MAE", "top50_direction": "Top-50 sign accuracy",
    })
    template = template.replace("@@ANALYSIS@@", "".join(f'<section class="scroll">{part}</section>' for part in sections))
    genes = pd.read_csv(root / "top_gene_errors.csv", keep_default_na=False,
                        dtype={"gene": str, "context": str, "perturbation": str})
    template = template.replace("@@GENES@@", genes.to_json(orient="records").replace("<", r"\u003c"))
    template = template.replace("@@EXTRA@@", " ".join(analysis))
    rows = []
    for row in atlas.sort_values("rmse_delta", ascending=False).itertuples():
        rows.append(
            f'<tr data-flagged="{str(row.flagged).lower()}"><td>{html.escape(str(row.context))}</td>'
            f'<td>{html.escape(str(row.perturbation))}</td><td>{row.rmse:.4f}</td>'
            f'<td>{row.rmse_delta:+.4f}</td><td>{row.risk:.4f}</td>'
            f'<td>{"Flagged" if row.flagged else "Retained"}</td>'
            f'<td>{row.expected_delta:+.4f}</td><td>{"Ensemble" if row.use_ensemble else "Shrunken transfer"}</td></tr>'
        )
    notice = (
        "Synthetic demonstration. All figures and metrics on this page come from simulated expression."
        if summary["synthetic"] else
        f"All treated responses in {summary['parameters']['holdout_context']} were held out."
        if summary["parameters"].get("holdout_context") else
        "Observed expression benchmark. Input provenance and configuration are in the run manifest."
    )
    low, high = summary["paired_interval"]
    routing = summary["routing"]
    route_low, route_high = routing["interval"]
    fields = {
        "ROUTE_PAIRS": str(routing["ensemble_pairs"]),
        "ROUTE_DELTA": f"{routing['delta']:+.4f} [{route_low:+.4f}, {route_high:+.4f}]",
        "ORACLE_DELTA": f"{routing['oracle_delta']:+.4f}",
        "NOTICE": notice, "DATASET": summary["dataset"], "BEST": summary["best_model"],
        "NTEST": str(summary["counts"]["test"]), "COVERAGE": f'{summary["coverage"]:.0%}',
        "RETAINED": fmt(summary["retained_rmse"]), "RHO": fmt(summary["spearman"]),
        "DELTA": f'{summary["paired_delta"]:+.4f} [{low:+.4f}, {high:+.4f}]',
        "FLAGGED": fmt(summary["flagged_rmse"]),
        "FEATURE_NOTE": summary["parameters"].get("feature_note") or "",
    }
    for name, value in fields.items():
        template = template.replace(f"@@{name}@@", html.escape(value))
    template = template.replace("@@TABLE@@", stats.to_html(index=False, border=0, float_format=lambda x: fmt(x)))
    (site / "index.html").write_text(template.replace("@@ROWS@@", "\n".join(rows)))


def render(root):
    summary = json.loads((root / "summary.json").read_text())
    table = pd.read_csv(root / "benchmark.csv")
    atlas = pd.read_csv(root / "failure_atlas.csv", dtype={"context": str, "perturbation": str}, keep_default_na=False)
    curves = pd.read_csv(root / "risk_coverage.csv")
    context = pd.read_csv(root / "context_metrics.csv")
    charts(root, atlas, curves, context, summary["synthetic"])
    make_report(root, summary, table, atlas, pd.read_csv(root / "top_gene_errors.csv", dtype={"context": str, "perturbation": str}, keep_default_na=False))
    make_site(root, summary, table, atlas)
