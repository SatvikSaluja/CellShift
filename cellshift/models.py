import jax
import jax.numpy as jnp
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LinearRegression, Ridge


def make_split(labels, seed):
    rng = np.random.default_rng(seed)
    groups = []
    for drug in np.unique(labels[:, 1]):
        rows = np.flatnonzero(labels[:, 1] == drug)
        if len(rows) > 1:
            groups.append(rng.choice(rows))
    if len(groups) < 20:
        raise ValueError("At least 20 interventions measured in two or more contexts are required")
    rng.shuffle(groups)
    partition = np.full(len(labels), "train", dtype="U12")
    end = len(groups) // 4
    partition[groups[:end]] = "tune"
    partition[groups[end:2 * end]] = "calibration"
    partition[groups[2 * end:]] = "test"
    if set(labels[partition == "train", 0]) != set(labels[:, 0]):
        raise ValueError("A context lacks training interventions")
    return partition


def leave_context_out(labels, target, seed):
    source = ~np.isin(labels[:, 0], target)
    candidates = ~source & np.isin(labels[:, 1], labels[source, 1])
    if not candidates.any():
        raise ValueError(f"No eligible target-context pairs for {target}")
    source_split = make_split(labels[source], seed)
    # Keep source test rows out of fitting. Only the unseen context is evaluated.
    partition = np.full(len(labels), "excluded", dtype="U12")
    partition[source] = np.where(source_split == "test", "excluded", source_split)
    partition[candidates] = "test"
    partition[candidates & ~np.isin(labels[:, 1], labels[partition == "train", 1])] = "excluded"
    return partition


def baselines(y, c, p, state, train, tune):
    position = np.arange(len(y))
    drug_onehot = p[:, None] == np.unique(p)
    context_onehot = c[:, None] == np.unique(c)
    additive = np.column_stack((context_onehot[:, 1:], drug_onehot[:, 1:]))
    # Ridge also sees baseline state by perturbation interactions.
    interaction = (state[c, :, None] * drug_onehot[:, None, :]).reshape(len(y), -1)
    main = np.column_stack((state[c], drug_onehot))
    ridge_candidates = []
    for scale in (0., .25, 1.):
        features = np.column_stack((main, scale * interaction)) if scale else main
        for alpha in (.1, 1., 10., 100.):
            fit = Ridge(alpha=alpha).fit(features[train], y[train])
            error = np.mean((fit.predict(features[tune]) - y[tune]) ** 2)
            ridge_candidates.append((error, fit, features, scale))
    _, ridge, features, scale = min(ridge_candidates, key=lambda row: row[0])
    same_drug = (p[:, None] == p[train]) & (position[:, None] != position[train])
    count = same_drug.sum(axis=1)
    mean = np.broadcast_to(y[train].mean(axis=0), y.shape).copy()
    available = count > 0
    mean[available] = (same_drug[available] @ y[train]) / count[available, None]
    # Tune the amount of shrinkage using only tuning pairs.
    scales = np.linspace(0, 1, 21)
    shrinkage = min(scales, key=lambda weight: np.sqrt(
        np.mean((weight * mean[tune] - y[tune]) ** 2, axis=1)
    ).mean())
    return {
        "Shrunken transfer": shrinkage * mean,
        "Control": np.zeros_like(y),
        "Same perturbation mean": mean,
        "Additive": LinearRegression().fit(additive[train], y[train]).predict(additive),
        "Ridge": ridge.predict(features),
    }, {"alpha": ridge.alpha, "interaction_scale": scale, "transfer_weight": float(shrinkage)}


@jax.jit
def fit_factors(initial, condition, drug, target, weights):
    def objective(params):
        embedding, gate = params
        prediction = embedding[drug] * (1 + condition @ gate)
        loss = (jnp.mean((prediction - target) ** 2, axis=1) * weights).mean()
        return loss + .025 * jnp.mean(gate ** 2) + .002 * jnp.mean(embedding ** 2)

    gradient = jax.grad(objective)
    zeros = jax.tree.map(jnp.zeros_like, initial)

    def update(i, carry):
        params, first, second = carry
        grads = gradient(params)
        first = jax.tree.map(lambda m, g: .9 * m + .1 * g, first, grads)
        second = jax.tree.map(lambda v, g: .999 * v + .001 * g ** 2, second, grads)
        params = jax.tree.map(
            lambda x, m, v: x - .025 * (m / (1 - .9 ** (i + 1))) / (jnp.sqrt(v / (1 - .999 ** (i + 1))) + 1e-7),
            params, first, second,
        )
        return params, first, second

    return jax.lax.fori_loop(0, 350, update, (initial, zeros, zeros))[0]


def ensemble(y, c, p, state, train, tune, seed, members):
    rng = np.random.default_rng(seed)
    training = y[train]
    ranks = sorted({min(rank, *training.shape) for rank in (8, 16, 32)})

    def fit(rank, seed, reweight):
        basis = TruncatedSVD(rank, random_state=seed).fit(training).components_
        latent = (training @ basis.T).astype("float32")
        scale = max(float(np.sqrt(np.mean(latent ** 2))), 1e-8)
        latent /= scale
        weights = rng.exponential(size=len(latent)).astype("float32") if reweight else np.ones(len(latent), np.float32)
        # Positive Bayesian-bootstrap weights preserve support for every drug.
        initial = (
            rng.normal(0, .02, (p.max() + 1, rank)).astype("float32"),
            rng.normal(0, .02, (state.shape[1], rank)).astype("float32"),
        )
        embedding, gate = map(np.asarray, fit_factors(initial, state[c[train]], p[train], latent, weights))
        return (embedding[p] * (1 + state[c] @ gate)) @ basis * scale, basis

    rank = min(ranks, key=lambda k: np.mean((fit(k, seed, False)[0][tune] - y[tune]) ** 2))
    fits = [fit(rank, seed + index, True) for index in range(members)]
    predictions = np.stack([result[0] for result in fits])
    return predictions.mean(axis=0), np.sqrt(predictions.var(axis=0).mean(axis=1)), rank, fits[0][1]


def distances(c, p, state, train):
    distance = np.linalg.norm(state[c, None, :] - state[c[train]][None, :, :], axis=2)
    eligible = (p[:, None] == p[train]) & (c[:, None] != c[train])
    return np.min(np.where(eligible, distance, np.inf), axis=1)


def matched_celltype_transfer(y, labels, train, tune, fallback):
    """Strong donor baseline: use the same cell type and compound in source donors."""
    celltype = np.array([name.split('::', 1)[-1] for name in labels[:, 0]])
    matches = ((celltype[:, None] == celltype[train]) &
               (labels[:, 1, None] == labels[train, 1]))
    count = matches.sum(axis=1)
    prediction = fallback.copy()
    available = count > 0
    prediction[available] = (matches[available] @ y[train]) / count[available, None]
    weight = min(np.linspace(0, 1, 21), key=lambda w:
                 np.sqrt(np.mean((w * prediction[tune] - y[tune]) ** 2, axis=1)).mean())
    return prediction, weight * prediction, float(weight), available
