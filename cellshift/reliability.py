"""Post-hoc reliability diagnostics for frozen predictions, without refitting or threshold selection."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEYS = ['context', 'perturbation']
ENSEMBLE = 'Low-rank ensemble'


def cluster_interval(values, clusters, draws=5000, seed=20261213):
    """Percentile interval for the pair-weighted mean, resampling whole compounds.

    Repeated contexts for a sampled compound stay together. Unequal cluster sizes
    retain the original pair-weighted estimand via resampled sums / counts.
    This conditions on the observed donors and does not measure training variability.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    if values.ndim != 1 or clusters.shape != values.shape or not len(values):
        raise ValueError('Provide nonempty aligned one-dimensional values and clusters')
    if not np.isfinite(values).all() or draws < 1:
        raise ValueError('Values must be finite and draws must be positive')
    names, inverse = np.unique(clusters.astype(str), return_inverse=True)
    if len(names) < 2:
        return np.nan, np.nan
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    indices = np.random.default_rng(seed).integers(0, len(names), size=(draws, len(names)))
    means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def align_metrics(atlas, metrics):
    """Require exact, unique pair support for every predictor before comparison."""
    if atlas.duplicated(KEYS).any() or metrics.duplicated(KEYS + ['model']).any():
        raise ValueError('Duplicate pair or model-pair records')
    if atlas[KEYS].isna().any().any() or metrics[KEYS + ['model']].isna().any().any():
        raise ValueError('Missing pair identifiers')
    pivot = metrics.pivot(index=KEYS, columns='model', values='rmse')
    expected = pd.MultiIndex.from_frame(atlas[KEYS])
    if set(pivot.index) != set(expected) or pivot.isna().any().any():
        raise ValueError('Every predictor must have exactly the same evaluated pairs')
    pivot = pivot.reindex(expected)
    if ENSEMBLE not in pivot or not np.isfinite(pivot.to_numpy()).all():
        raise ValueError('Missing ensemble or nonfinite errors')
    if not np.allclose(pivot[ENSEMBLE], atlas.rmse, rtol=1e-10, atol=1e-12):
        raise ValueError('Atlas and ensemble metrics disagree')
    if not np.isfinite(atlas[['risk', 'rmse']].to_numpy()).all():
        raise ValueError('Nonfinite reliability data')
    for name in ['flagged', 'large_error']:
        if atlas[name].dtype != bool:
            raise ValueError('Flags must be boolean, not strings or missing values')
    return pivot


def diagnostics(atlas, metrics, draws=5000, seed=20261213):
    """Return descriptive diagnostics, paired intervals and risk bins per context.

    Thresholds and flags are reused unchanged. Risk bins are fixed within each
    complete run, then applied to each context. They summarize test predictions,
    not validation-fitted calibration bins or evidence of calibrated probabilities.
    """
    pivot = align_metrics(atlas, metrics)
    atlas = atlas.reset_index(drop=True)
    edges = np.unique(np.quantile(atlas.risk, np.linspace(0, 1, 6)))
    interior = edges[1:-1]
    bucket = np.searchsorted(interior, atlas.risk, side='right')
    summaries, comparisons, bins = [], [], []
    groups = [('All contexts', np.ones(len(atlas), dtype=bool))]
    groups += [(str(c), (atlas.context == c).to_numpy()) for c in sorted(atlas.context.unique())]
    for context, mask in groups:
        data = atlas.loc[mask]
        flag = data.flagged.to_numpy()
        failure = data.large_error.to_numpy()
        error = data.rmse.to_numpy()
        risk = data.risk.to_numpy()
        tp, fp = int((flag & failure).sum()), int((flag & ~failure).sum())
        fn, tn = int((~flag & failure).sum()), int((~flag & ~failure).sum())
        bias = risk-error
        low, high = cluster_interval(bias, data.perturbation, draws, seed)
        summaries.append(dict(context=context, pairs=len(data), compounds=data.perturbation.nunique(),
            mean_predicted_error=risk.mean(), mean_observed_error=error.mean(),
            risk_bias=bias.mean(), bias_ci_low=low, bias_ci_high=high,
            risk_mae=np.abs(bias).mean(),
            spearman=float(spearmanr(risk, error).statistic) if np.ptp(risk)>0 and np.ptp(error)>0 else np.nan,
            negative_risk_scores=int((risk<0).sum()), true_positive=tp, false_positive=fp,
            false_negative=fn, true_negative=tn,
            precision=tp/(tp+fp) if tp+fp else np.nan,
            recall=tp/(tp+fn) if tp+fn else np.nan,
            large_error_prevalence=float(failure.mean()), coverage=float((~flag).mean()),
            retained_rmse=float(error[~flag].mean()) if (~flag).any() else np.nan,
            flagged_rmse=float(error[flag].mean()) if flag.any() else np.nan))
        for subset, selection in [('All pairs', mask), ('Retained pairs', mask & ~atlas.flagged.to_numpy())]:
            if not selection.any():
                continue
            for model in pivot.columns:
                if model == ENSEMBLE:
                    continue
                delta = pivot[ENSEMBLE].to_numpy()[selection] - pivot[model].to_numpy()[selection]
                low, high = cluster_interval(delta, atlas.loc[selection, 'perturbation'], draws, seed)
                comparisons.append(dict(context=context, subset=subset, baseline=model,
                    pairs=int(selection.sum()), compounds=atlas.loc[selection, 'perturbation'].nunique(),
                    ensemble_rmse=float(pivot[ENSEMBLE].to_numpy()[selection].mean()),
                    baseline_rmse=float(pivot[model].to_numpy()[selection].mean()),
                    delta=float(delta.mean()), ci_low=low, ci_high=high))
        for b in np.unique(bucket):
            selected = mask & (bucket == b)
            if not selected.any():
                continue
            part = atlas.loc[selected]
            bins.append(dict(context=context, bin=int(b+1), pairs=len(part),
                risk_min=float(part.risk.min()), risk_max=float(part.risk.max()),
                predicted_error=float(part.risk.mean()), observed_error=float(part.rmse.mean())))
    return pd.DataFrame(summaries), pd.DataFrame(comparisons), pd.DataFrame(bins)
