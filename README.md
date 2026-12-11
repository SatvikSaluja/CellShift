# CellShift

CellShift predicts a mean transcriptional response for a held-out cell context × perturbation pair and estimates the risk of a large prediction error before observing the response.

## Reproduce the demonstration

Python 3.11 or later and a CPU are sufficient.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m cellshift.run --synthetic --out runs/synthetic
```

Open `runs/synthetic/site/index.html` for the interactive failure atlas and `runs/synthetic/CellShift-report.pdf` for the five-page report. The demonstration uses a deterministic synthetic interaction model. Its metrics describe the fixture.

## Run measured expression data

The proposed first external benchmark is the curated [sci-Plex3 H5AD release](https://zenodo.org/records/14607156), based on [Srivatsan et al.](https://doi.org/10.1126/science.aax6234). The downloader checks the Zenodo archive checksum before installing the H5AD.

```sh
python -m cellshift.run --download data/sciplex3.h5ad
python -m cellshift.run --inspect data/sciplex3.h5ad
```

Use the observation keys and exact dose value shown by inspection. Check the release's preprocessing documentation to select the expression scale. Vehicle labels repeat with multiple `--control` options when needed. Specify `--layer` to use a named matrix layer.

```sh
python -m cellshift.run --input data/sciplex3.h5ad \
    --context CONTEXT_COLUMN --treatment TREATMENT_COLUMN --control VEHICLE_LABEL \
    --scale processed --dose-column DOSE_COLUMN --dose DOSE_VALUE \
    --out runs/sciplex3
```

Use `--scale counts` for raw counts, or `--single-dose-confirmed` for input already restricted to a single dose per intervention. Supply a single matching experiment or time window per run. The primary benchmark treats the supplied context label as the unit of control matching.

## Evaluation protocol

- Hold out complete pairs. Each intervention contributes at most one held-out pair and remains represented in another training context. The seed fixes pair assignment. Tuning, calibration, and test contain distinct held-out intervention identities.
- Encode target and source baselines using PCA fitted to vehicle cells. Use observed-minus-vehicle means as response vectors.
- Compare zero change, same-perturbation mean transfer, additive regression, tuned ridge, and a JAX low-rank gated ensemble. Select ridge settings and rank by tuning RMSE.
- Fit a risk model on calibration pairs using ensemble disagreement, nearest same-perturbation source distance, and transferred response magnitude. Fix the abstention threshold on calibration pairs.
- Evaluate macro pair RMSE and MAE, top-response error and sign accuracy, context-specific error, risk–coverage, and paired bootstrap intervals. Use observed responses for evaluation-time gene ranking only.

Each run emits fixed split membership, test predictions, benchmark metrics, a failure atlas, gene-level errors, example program loadings, figures, dependency versions, a PDF report, and a static interactive site. The manifest records the input SHA-256 for H5AD runs. The site works locally and can be served by any static host.

CellShift is an independent experiment motivated by [MVCBench](https://www.nature.com/articles/s41467-026-80303-3) and [Benchmarking algorithms for generalizable single-cell perturbation response prediction](https://www.nature.com/articles/s41592-025-02980-0). Biological conclusions require a measured-data run. The benchmark covers within-dataset pair transfer with available vehicle profiles.
