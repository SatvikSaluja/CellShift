# CellShift interview preparation

Preparation guide, not an application statement. Use only claims you can substantiate.

## What is the research question?

Can a perturbation response transfer to an unseen cellular context, and can a score computed before observing the response anticipate a large error? Distinguish a held-out context–compound combination from an entirely held-out donor.

## Give a 60-second project explanation.

CellShift benchmarks mean gene-expression changes using matched untreated cells. It compares simple predictors with a context-conditioned low-rank ensemble, then trains an error score on separate calibration pairs. Across two datasets the autoencoder improvement reversed, while PCA-based error ranking was strongest among the four tested representations. A separate three-donor holdout study tests a stronger shift. The contribution is the controlled comparison and failure analysis; the learned model does not consistently beat the baselines.

## What did you personally contribute?

Prepare a factual account of your own decisions, implementation, reviews and interpretation. Do not memorize an unsupported ownership claim. Be ready to open the split code, explain a real design choice you made, show a change you reviewed, and reproduce a figure. Project artifacts alone do not establish which work was personally performed.

## What is held out?

In the combination study, one eligible context per compound is assigned to tuning, calibration or testing. Training retains another context for that compound. In donor folds, every treated pair from the target donor is excluded from fitting, tuning and calibration. Untreated target cells remain available to construct the baseline. Source test pairs are excluded rather than recycled into training. See cellshift/models.py and cellshift/run.py.

## How do you avoid preprocessing leakage?

OP3 counts are normalized per cell over all genes before panel selection. Each donor fold selects 1,000 genes using source-donor vehicle variance. PCA and its state scale fit source controls only. Target treated cells contribute evaluation outcomes only. Original sci-Plex3 features were selected upstream, which is an acknowledged limitation. See cellshift/op3.py, data.py and analysis.py.

## Why predict changes rather than absolute expression?

Absolute expression can look accurate when baseline expression dominates. CellShift evaluates treated-minus-matched-vehicle changes, with controls matched by donor, plate and cell type in OP3. Pair RMSE is averaged equally across pairs; it is not weighted by cell counts. Top-50 metrics select genes from observed changes and are evaluation-only.

## What does the model learn?

A training-response SVD supplies gene programs. A perturbation embedding is modulated by the untreated context representation, then projected back to genes. Rank is chosen using tuning pairs. Eight members use positive Bayesian-bootstrap weights. The representation study compares PCA, random projection, an autoencoder and a constant state. See cellshift/models.py.

## Which baseline is hardest to beat?

Shrunken transfer is a serious baseline. For donor transfer, the same-cell-type compound response from source donors is an especially relevant comparator. Its shrinkage is tuned using source tuning pairs. Read donor-results.csv before quoting which predictor wins in a specific fold. Do not claim ensemble superiority from selected examples.

## How does the risk score work?

A standardized ridge regression predicts ensemble RMSE from disagreement, nearest training-context distance for the same compound, and transferred effect magnitude. It fits calibration pairs only. Both flag and large-error thresholds are calibration 75th percentiles. The risk score is not a probability or a conformal coverage guarantee. Target-donor risk performance may deteriorate under shift.

## What is the main measured finding?

In the combination study, the autoencoder reduced ensemble RMSE by 9.9% relative to PCA on sci-Plex3 but increased it by 4.7% on OP3. PCA had the strongest risk–error Spearman correlation among the four tested representations on both datasets. OP3 PCA flagged 22 of 71 test pairs; 20 were among the 23 large errors. These comparisons use one exploratory split per dataset.

## Explain the two case studies.

The rule selects the best and worst error-to-zero-change ratio among the stronger half of observed OP3 responses. Saracatinib in T cells is the lower-error example; IMD-0354 in myeloid cells is worse than zero change and flagged. Hallmark gene-set averages aid interpretation but can hide gene-level errors. Cell-level quartiles show heterogeneity, not paired-cell trajectories or confidence intervals.

## Can this identify drug-sensitive populations?

Not yet. Transcriptional changes alone do not establish viability, sensitivity or resistance. A suitable next study would pair predictions with independently measured viability or dose-response outcomes, use donor-aware evaluation and test whether predictions improve the relevant endpoint.

## Does rejecting high-risk predictions make the ensemble best?

Not consistently. The reliability audit compares the ensemble with shrunken transfer on exactly the same retained pairs. In Donor 2, the ensemble has higher RMSE by 0.00962, with a compound-cluster 95% interval of [0.00663, 0.01282]. The flags can identify difficult predictions without establishing an advantage over a simpler predictor. Whole-compound resampling keeps cell-type responses together; intervals condition on the observed donor and frozen model, and are not corrected for multiple comparisons.

## What would you improve with a research mentor?

Prioritize additional donors and independent datasets, experimental endpoint alignment, compound-grouped resampling, donor-specific calibration diagnostics, and biological review of failure cases. Test distribution models against the vehicle baseline because the implemented quantile transfer did not improve that reference. Keep GPU performance claims separate until measured.

## How do I reproduce this?

Run scripts/prepare-study.py for source data, cellshift.study with scripts/study.json for the eight combination runs, scripts/donor-study.py for all donor folds, scripts/research-package.py for cases and walkthrough data, and scripts/publish-research.py for the brief and pages. Use the README commands. Raw matrices and run directories are ignored by Git; published tables include parameters and hashes.
