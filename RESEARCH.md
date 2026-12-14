# CellShift research and reproduction guide

[Overview](README.md) · [Unseen drugs](#unseen-drugs-and-cross-screen-validation) · [Single-cell experiments](#two-dataset-study) · [Reproduction](#reproduce)

## Original sensitivity benchmark

[Interactive sensitivity study](https://satviksaluja.github.io/CellShift/evidence/) · [Report](docs/evidence/CellShift.pdf) · [Scientific poster](docs/evidence/poster.pdf)

**Predicting drug sensitivity in GDSC2.** We evaluated 196,782 line–compound pairs across 969 cell lines and 232 chemical connectivity groups. The outcome is 1 − fitted viability AUC. The model uses prior screening responses and annotations. The single-cell expression experiments below address a separate question.

| Held out | Annotated ridge RMSE | Kernel RMSE | Error reduction, seeds 41–45 | Error reduction, seeds 46–50 |
|---|---:|---:|---:|---:|
| Pair | 0.0866 | 0.0744 | +14.6% | +13.7% |
| New line | 0.0922 | 0.0871 | +5.8% | +5.2% |
| New drug | 0.1336 | 0.1322 | +1.8% | +0.1% |
| Both new | 0.1371 | 0.1395 | -0.2% | -3.3% |

RMSE columns average ten splits. Reductions compare mean RMSE against annotated ridge within each seed range. Each seed uses identical test observations across models and designs. The additional seeds reuse the same screen and can overlap with the original tests.

<details><summary>Model and validation protocol</summary>

Pair similarity is the product of two scores. The line score is 5 plus an identity match plus a weighted cancer-type match. The drug score is 0.25 plus an identity match, a weighted pathway match and weighted cosine similarity of comma-separated target counts. Kernel ridge fits training responses centered on their mean and clips final estimates to [0, 1].

Within each training set, seed 123 repeats the outer holdout design. Minimum validation MSE selects the cancer, pathway, target and penalty weights from (1, 0.1, 3, 5), (0.3, 0.3, 5, 2) and (2, 1, 1, 10), numbered 1–3 in [the results](docs/evidence/sensitivity.csv). The chosen model refits on all outer training rows. Only then do calibration residuals set interval widths. Lines and compounds repeat within splits, so coverage is empirical.

</details>

## Unseen drugs and cross-screen validation

[Detailed results](https://satviksaluja.github.io/CellShift/evidence/#transfer) · [Per-split errors](docs/evidence/transfer.csv) · [Pathway annotations](docs/evidence/pathways.csv)

We revisited the two designs with unfamiliar drugs after seeing the original results. A check within seed 41’s training sets used inner seeds 123–125 to explore weaker annotation weights. We fixed cancer, pathway, target and penalty weights at (0.05, 0.1, 0.2, 2) for both designs before scoring GDSC1. The revised model is labeled Shrunk. This is a change to kernel regression, separate from the expression transfer estimator below. Several parameters changed together, so the comparison cannot isolate a single cause.

| Screen and held-out identities | Mean RMSE | Annotated ridge | Original kernel | Revised kernel |
|---|---:|---:|---:|---:|
| GDSC2, drug | 0.1398 | 0.1336 | 0.1322 | 0.1302 |
| GDSC2, both | 0.1399 | 0.1371 | 0.1395 | 0.1365 |
| GDSC1, drug | 0.1977 | 0.1967 | 0.1977 | 0.1947 |
| GDSC1, both | 0.1759 | 0.1707 | 0.1746 | 0.1715 |

The GDSC2 rows reuse the same ten test splits. The revised model lowered RMSE against the original kernel in eight splits per design. For unfamiliar drugs on familiar lines, MAE increased from 0.0910 to 0.0916. The original intervals, PDF and poster refer only to the original fit.

For the separate [GDSC1 screen](https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/), we trained on all eligible GDSC2 pairs. The original kernel selected settings using a GDSC2-only split with seed 123. We excluded GDSC1 groups without a standard InChIKey, those with conflicting target or pathway annotations and every connectivity group present in training. We retained GDSC2 cancer labels for shared lines. GDSC1 supplied no training outcomes. Seed 0 denotes a single external evaluation. Shared lines contributed 145,670 pairs across 181 drug groups and 961 lines. The remaining 955 pairs span 180 drug groups and just nine lines. Shared institutions and cell lines limit independence. Assay differences and the different compound mix complicate comparisons of absolute errors between screens.

For both identities unseen, drug-specific mean residuals accounted for 54.5% of original GDSC2 squared error, averaged over splits. The revised model reduced that share to 50.5%. On GDSC1 the revised share was 63.8%. We weight squared drug means by observation count. The remaining squared error measures variation around those means. Neither component identifies a causal mechanism.

On shared GDSC1 lines, mean effects accounted for about 77% of error for the 13 histone acetylation groups, versus about 37% for the nine mitosis groups. This suggests different limitations of a shared pathway label. Errors in average response dominated the first group, while variation between lines mattered more in the second. The analysis is descriptive and does not establish drug resistance in patients.

Run `python -m cellshift.transfer_check` after `python -m cellshift.sensitivity`. Both workbooks and the compound annotations are checksum-verified. Only aggregate statistics are published.

Run `bash scripts/evidence.sh` from the repository root with the dependencies in requirements-research.txt to test and regenerate the report, poster and interactive tables from tracked summaries. Add `--fit` to rerun the benchmarks after the original PCA studies. Missing GDSC inputs download automatically. Only aggregate sensitivity scores are distributed. See [Genome Research Limited data terms](https://depmap.sanger.ac.uk/documentation/data-usage-policy/).


[Same drug, two cell lines](https://satviksaluja.github.io/CellShift/evidence/paired/) · [Five-seed comparison](docs/evidence/paired/seeds.csv)

Across 31 complete compounds, a ridge model using the third line’s measured expression response reduced sensitivity-gap MAE by 5.7% versus the average gap for the other 30 drugs. Transferring expression first reduced MAE by only 0.9%. The simple average had the highest overall sign accuracy. Both target expression profiles were hidden simultaneously. This follow-up reuses the original assays.

With the sci-Plex3 release in data/, run `python -m cellshift.paired` and then `python scripts/paired-report.py`. All three GDSC2 analyses verify the original workbook and rebuild the CSV cache if missing or damaged. The report rebuild also works directly from the aggregate CSVs.

[Five-seed results, measured drug response and Tahoe validation](docs/research/validation/index.html)

The constant-state ensemble had the lowest OP3 ensemble RMSE on all five splits. The autoencoder beat PCA on three splits per dataset. Across 56 matched pairs the correlation with GDSC2 sensitivity was 0.581. Within-drug centering gave 0.100 on 43 pairs. This leaves sensitivity differences between cell lines unresolved.

To reproduce after the original eight runs, install the research dependencies and run from the repository root with fresh Tahoe run directories.

```bash
python -m pip install -r requirements-research.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
python scripts/repeated-seeds.py
python scripts/drug-response-link.py
python scripts/fetch-tahoe.py
python -m cellshift.tahoe
python -m cellshift.study scripts/tahoe-study.json --out runs/tahoe
python -m cellshift.study scripts/tahoe-holdout.json --out runs/tahoe-holdout
python scripts/validation.py
python scripts/verify-research.py
```

The sweep reuses the first seed and omits distribution and permutation diagnostics on the additional runs. The GDSC2 workbook and joined measurements stay local. Credit goes to Genome Research Limited, [Sanger](https://depmap.sanger.ac.uk/documentation/data-usage-policy/). The third dataset is a bounded [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) subset.

A virtual cell that knows when it is wrong. CellShift predicts the mean transcriptional response for a held-out cell line × perturbation pair and tests whether a pre-outcome risk score identifies large errors.

[Results and interactive failure atlas](https://satviksaluja.github.io/CellShift/sciplex3.html) · [Six-page research report](docs/CellShift-report.pdf) · [Fixed split](docs/splits.csv) · [Run manifest](docs/summary.json) · [Nine-run validation](docs/validation.csv)

## Research package

[Prediction walkthrough and biological cases](https://satviksaluja.github.io/CellShift/research/) · [One-page brief](docs/research/CellShift-research-brief.pdf) · [Interview guide](docs/research/interview-guide.md) · [Donor results](docs/research/donor-results.csv)

The walkthrough displays saved held-out predictions and calibration-defined risk flags before revealing measured outcomes. It is an offline benchmark explorer, not a live model service. Genes are ranked using predictions before the reveal. Two post-hoc biological cases use a deterministic selection rule and include matched donor/plate cell-expression quartiles and Hallmark gene-set diagnostics. All test pairs remain available, including errors.

The donor experiment holds out each of the three OP3 donors in turn. Each fold selects 1,000 genes from **source-donor vehicle cells only**, fits PCA and state scaling on source controls, and tunes and calibrates exclusively on source responses. Untreated target-donor cells provide the baseline state. Every tested compound occurs in source training data. Contexts are donor × cell type, with donor/plate-matched vehicle subtraction. A same-cell-type compound-transfer baseline and its tuned shrinkage version supplement the original predictors. The fallback for a missing same-cell-type training match is the all-cell-type training mean for that compound; support counts are published.

Donor and plate are confounded. Panels differ by fold, so compare models within donors. Three donor folds are not enough for population-level confidence intervals. Risk calibration under this stronger shift is assessed without using target-donor outcomes. A negative result is retained in the report.

To reproduce the research additions after downloading data and completing the two-dataset study, run from the repository root. Preparation reads the full OP3 count matrix and normalizes across all genes before feature selection. It uses several GB of RAM; derived donor panels require about 3 GB of disk in addition to the existing data.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
PYTHONPATH=. python scripts/donor-study.py
PYTHONPATH=. python scripts/research-package.py
PYTHONPATH=. python scripts/publish-research.py
python -m unittest discover -s tests -v
python -m http.server 8000 --directory docs
```

Then visit `/research/`. The donor runner resumes completed folds, and immutable published manifests record input hashes, software versions, partitions and parameter settings. To intentionally rerun completed folds after changing the method, use a fresh `runs/donors` directory; to change panel preparation, also regenerate the derived `data/op3-Donor *.h5` files. Existing combination-study outputs are preserved. The new source-only state scaling applies to new context/donor holdout runs; historical reports retain their recorded results.

Biological references: [OP3 data record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279945), [Hallmark collection](https://pubmed.ncbi.nlm.nih.gov/26771021/). Gene-set summaries are descriptive, not enrichment tests. Transcriptional changes are not validated sensitivity, resistance or viability endpoints.

## Reliability under donor shift

[Reliability audit](https://satviksaluja.github.io/CellShift/research/reliability/) · [Cell-type diagnostics](docs/research/reliability/summary.csv) · [Paired intervals](docs/research/reliability/paired-comparisons.csv)

The audit separates ranking errors from accurately estimating their magnitude. It reuses five frozen PCA experiments, with all calibration thresholds unchanged, and reports missed failures, false alarms, error-estimate bias and retained-pair comparisons. The ensemble and shrunken transfer are compared on exactly the same retained pairs. In Donor 2, the retained ensemble has higher RMSE by 0.00962, with a compound-cluster 95% interval of [0.00663, 0.01282]. Risk filtering therefore does not establish an improvement over a simple predictor.

Intervals use 5,000 whole-compound bootstrap draws, preserving correlated cell-type responses and the pair-weighted mean. They are pointwise, exploratory intervals conditional on each fitted model and observed donor, not population-level donor uncertainty. No new threshold or model is fitted using test outcomes. Risk bins are descriptive, based only on test prediction scores.

This analysis can be reproduced from the published tables alone, without raw matrices or retraining:

```bash
PYTHONPATH=. python scripts/reliability-audit.py
python scripts/verify-research.py
```

The verifier checks pair alignment, donor exclusions, transfer support, benchmark means, calibration thresholds, walkthrough records, audit hashes and local page links. CI runs it on every change to catch stale or inconsistent published artifacts.

## Two-dataset study

[Study dashboard](https://satviksaluja.github.io/CellShift/study/) · [Study PDF](docs/study/Study.pdf) · [Paired intervals and CPU timings](docs/study/comparison.csv)

On the original split, the same representation change had opposite effects across datasets. Relative to PCA, the autoencoder lowered ensemble RMSE by **9.9% on sci-Plex3** and raised it by **4.7% on OP3**. The paired 95% intervals for the absolute differences were [−0.00713, −0.00200] and [+0.00134, +0.00964]. PCA gave the strongest observed error ranking on both datasets. In OP3 it identified **20 of 23** large errors among **22 flagged pairs**. The simplest constant-state ensemble had the lowest OP3 RMSE among the four ensembles. Ridge with a projected baseline achieved lower error still.

Each dataset has its own fitted models, matched controls and 1,000-gene panel. OP3 uses four immune cell types and excludes two active positive controls. DMSO controls are matched within donor, plate and cell type. The study compares 93 and 71 held-out pairs respectively. One split per dataset and multiple exploratory comparisons limit inference.

## Original sci-Plex3 results

The sci-Plex3 benchmark held out **93 pairs** across A549, K562, and MCF7 at 10 µM. Vehicle expression was matched by cell line and batch. All metrics use the processed expression scale.

| Predictor | Mean pair RMSE | Mean top-50 MAE | Top-50 sign accuracy |
|---|---:|---:|---:|
| Zero change | 0.0324 | 0.1536 | 0.000 |
| Same-perturbation mean | 0.0386 | 0.1408 | 0.579 |
| Shrunken transfer | 0.0320 | 0.1489 | 0.579 |
| Additive | 0.0387 | 0.1291 | 0.670 |
| Ridge | 0.0329 | 0.1315 | **0.689** |
| Low-rank ensemble | 0.0337 | **0.1173** | 0.659 |
| Relative-error router | **0.0317** | 0.1443 | 0.606 |

The ensemble improved on same-perturbation transfer by **0.0049 RMSE** on average (paired bootstrap 95% interval for ensemble minus transfer mean, **−0.0072 to −0.0025**). Shrunken transfer, which scales the same-perturbation mean toward zero using a tuning-only weight, had the lowest overall RMSE among the base predictors. The ensemble had the lowest error on the 50 strongest observed responses per pair.

Calibrated risk ranked error with Spearman **ρ = 0.786**, compared with **0.774** for disagreement alone and **0.194** for baseline distance. The fixed calibration threshold retained **65 of 93** test pairs. Retained mean RMSE was **0.0223** and flagged mean RMSE was **0.0602**. Calibration caught **18 of 23** large-error pairs. The modest gap over disagreement alone limits the evidence for combining signals on this split.

In the largest relative failure, A549 exposed to FLLL32, the ensemble overestimated the observed positive SQSTM1 shift. The atlas links the aggregate error to the measured and predicted gene-level effects.

## Robustness and deployment

Five additional pair splits and three full cell-line holdouts test whether the primary finding survives changes in evaluation. Shrunken transfer beats the low-rank ensemble on overall RMSE in **eight of nine** runs. With all treated responses from a target line held out, the calibration score still ranks error with Spearman **ρ = 0.845–0.878**. Target vehicle profiles are available in that protocol.

Routing flagged predictions to shrunken transfer reduces RMSE relative to always using the ensemble in **eight of nine** runs and beats always using shrunken transfer in **one of nine**. The relative-error router estimates the difference between the two predictors' errors before choosing. It selected the ensemble for 39 of 93 primary test pairs and lowered mean RMSE by 0.00033 versus always using shrunken transfer (paired 95% interval −0.00096 to +0.00020). Across all nine runs, it improved RMSE in three, tied in five, and increased RMSE by 0.0173 on the held-out A549 run. Use shrunken transfer as the default for a new cell line. The routed results measure an experimental policy. The split repeats reuse observations and are descriptive. [Full results](docs/validation.csv)

## Reproduce

Python 3.12 and a CPU are sufficient.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
./scripts/reproduce-sciplex3.sh
```

The script downloads the pinned 803 MB [sci-Plex3 release](https://huggingface.co/datasets/Angione-Lab/scFATE-datasets/tree/7ab32efe87b96222954bc63d4ea4f3cdbb95f5ca/sciplex3), verifies its SHA-256, and regenerates the report, webpage, split, test predictions, and analysis tables under `runs/sciplex3/`. Exact package versions for the checked run are in [the manifest](docs/summary.json).

Run `./scripts/reproduce-validation.sh` to regenerate all nine experiments, the validation figure, and the six-page report.

For a quick end-to-end check without a download, use the clearly labeled synthetic fixture.

```sh
python -m cellshift.run --synthetic --out runs/synthetic
```

For another H5AD, use `python -m cellshift.run --inspect FILE` and `python -m cellshift.run --help`. Specify the context, perturbation, vehicle labels, and expression scale. Provide a fixed dose or confirm that the input is already restricted to one dose per intervention. Use a single time window per run.

## Evaluation

- **Split.** Withhold complete pairs. Each withheld compound remains represented in another training cell line. The fixed seed assigns 370 training, 46 tuning, 46 calibration, and 93 test pairs. The three held-out partitions use distinct compound identities.
- **Models.** Fit PCA to vehicle cells only. Compare zero change, same-perturbation transfer, shrunken transfer, additive regression, ridge regression, and an eight-member JAX ensemble that gates perturbation embeddings by the baseline state in an eight-dimensional response basis. Select ridge settings and ensemble rank using tuning pairs.
- **Reliability.** Learn error risk from disagreement, baseline distance, and transferred response magnitude on calibration pairs. Freeze the threshold before testing. Compare risk–coverage curves with each individual signal and random retention.
- **Routing.** Fit a second ridge model to the ensemble’s calibration RMSE minus shrunken-transfer RMSE. Select a nonnegative decision margin using five-fold out-of-fold calibration predictions, with an always-shrunken policy among the candidates. Compare against both fixed predictors, the absolute-risk fallback, and a hindsight oracle.
- **Limitations.** The release provides 2,000 preselected highly variable genes. Its upstream feature selection may include held-out observations. Results are conditional on that panel, this split, and these three cell lines. The benchmark estimates mean response transfer with available vehicle profiles. The cell-line holdouts use target vehicle profiles. New compounds and external replication remain open.

CellShift is an independent experiment motivated by [MVCBench](https://www.nature.com/articles/s41467-026-80303-3) and [Wei et al.'s context generalization benchmark](https://www.nature.com/articles/s41592-025-02980-0). The underlying sci-Plex experiment is from [Srivatsan et al.](https://doi.org/10.1126/science.aax6234).

## Expanded experiments

The [representation study](https://satviksaluja.github.io/CellShift/study/) compares four encoders on sci-Plex3 and the [Open Problems PBMC dataset](https://openproblems.bio/benchmarks/perturbation_prediction/). We retrain on each dataset. The original nine runs above use the original 2,000-gene panel. The new analysis uses 1,000 control-selected genes per dataset and evaluates a separate question.

The population analysis transfers 19 marginal quantile shifts from training contexts. It compares the transferred distribution with matched vehicle observations and scores both quantile and interquartile-range errors. It also reports descriptive errors by gene set using [Enrichr MSigDB Hallmark 2020](https://maayanlab.cloud/Enrichr/#libraries).

Run from the repository root. The public inputs require approximately 4.4 GB plus working space.

```sh
python scripts/prepare-study.py
python -m cellshift.op3
python -m cellshift.study scripts/study.json --out runs/full --list
python -m cellshift.study scripts/study.json --out runs/full
python -m cellshift.population runs/full/sciplex3-pca
python -m cellshift.population runs/full/op3-pca
python scripts/publish-study.py
```

Open `docs/study/index.html` for a comparison and per-run dashboards. Use a fresh output directory for a new study. Add entries with distinct `id` values and their own H5AD command-line `args` in the JSON to repeat the benchmark independently on multiple datasets. Each entry needs a single time window and at least 20 transferable intervention identities. Each dataset trains its own models. Compare RMSE within a common panel and expression scale.

- `--panel-size 1000` ranks genes by control variance. Under `--holdout-context` this option excludes the target line from panel selection and encoder fitting. Its controls are still available at inference. The supplied feature universe can reflect upstream selection. See `panel.csv` for selected genes and variance.
- `--representation` accepts PCA (`pca`), a seeded Gaussian projection (`projection`), a shallow tanh reconstruction network (`autoencoder`), or zero states (`constant`) to ablate context information. Each run writes `states.csv`. The autoencoder maps control means into its hidden layer.
- `--distributions` evaluates a translated control distribution for each model, using 19 marginal quantiles per gene from the 5th to the 95th percentile. The dashboard averages pair–batch errors equally. Translation preserves spread. The interquartile error quantifies unmodeled heterogeneity. Observations are unpaired. These diagnostics do not identify individual causal responses or drug resistance.
- `--gene-sets FILE` accepts a CSV with columns `gene_set,gene` and one membership per row. The report lists matched panel coverage, ensemble error and signed bias for each overlapping set. These are descriptive diagnostics.
- `--permutations 999` shuffles ensemble predictions within each test context, retaining the observations. The one-sided diagnostic uses a plus-one correction. Its interpretation assumes exchangeability within context.
- `--require-gpu` requires an active JAX GPU backend. Install a compatible accelerator-enabled JAX environment on the cluster first. The JAX optimizer uses the selected device. Data processing and scikit-learn use CPU. The manifest records device and analysis time including input processing, excluding rendering.

For Slurm, activate the environment in the submission shell. The supplied script uses one task per experiment. Adjust the array range using `--list` when changing the configuration. Request GPU resources through your cluster's scheduler and include `--require-gpu` in the dataset arguments when appropriate.

```sh
sbatch scripts/study.slurm scripts/study.json runs/cluster
# After all tasks succeed
python -m cellshift.study scripts/study.json --out runs/cluster --collect
```
