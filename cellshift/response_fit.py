"""Regularized response matrix fit. Only training entries supply outcomes."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


def kernel(frame, key, col, group_scale, offset, target_scale=0):
    fields = [key, col] + (["target"] if target_scale else [])
    labels = frame[fields].drop_duplicates().sort_values(key)
    if labels[key].duplicated().any():
        raise ValueError(f"Inconsistent metadata for {key}")
    values = labels[col].to_numpy()
    k = np.eye(len(labels)) + offset + group_scale * (values[:, None] == values)
    if target_scale and labels.target.fillna("").str.strip(" ,").ne("").any():
        tokens = CountVectorizer(
            analyzer=lambda s: [x.strip().lower() for x in s.split(",") if x.strip()]
        )
        x = normalize(tokens.fit_transform(labels.target.fillna("")).astype(float))
        k += target_scale * (x @ x.T).toarray()
    return k


def fit(frame, train, settings):
    """Solve kernel ridge on observed pairs via the missing block of the inverse.

    Impute the missing entries so their dual coefficients are zero. The line
    kernel differs from identity only in the span of cancer-type indicators.
    """
    from scipy.sparse.linalg import LinearOperator, cg

    _, i = np.unique(frame.line.to_numpy(), return_inverse=True)
    _, j = np.unique(frame.drug.to_numpy(), return_inverse=True)
    tissue, path, target, alpha = settings
    left = kernel(frame, "line", "cancer", tissue, 5)
    right = kernel(frame, "drug", "pathway", path, 0.25, target)
    li, ii = np.unique(i[train], return_inverse=True)
    dj, jj = np.unique(j[train], return_inverse=True)
    y = frame.response.to_numpy()[train]
    block = np.zeros((len(li), len(dj)))
    block[ii, jj] = y - y.mean()
    missing = np.ones_like(block, dtype=bool)
    missing[ii, jj] = False
    if np.count_nonzero(~missing) != len(y):
        raise ValueError("Aggregate repeated line-drug measurements before fitting")
    line_matrix = left[np.ix_(li, li)]
    drug_matrix = right[np.ix_(dj, dj)]
    a, u = np.linalg.eigh(line_matrix)
    b, w = np.linalg.eigh(drug_matrix)
    keep = a > 1 + 1e-8
    u = u[:, keep]
    base = 1 / (b + alpha)
    common = (w * base) @ w.T
    diff = 1 / (a[keep, None] * b + alpha) - base

    def inverse(m):
        return m @ common + u @ (((u.T @ m @ w) * diff) @ w.T)

    n = missing.sum()
    if n:

        def mv(z):
            work = np.zeros_like(block)
            work[missing] = z
            return inverse(work)[missing]

        solution, info = cg(
            LinearOperator((n, n), matvec=mv, dtype=float),
            -inverse(block)[missing],
            rtol=1e-7,
            maxiter=400,
        )
        if info:
            raise RuntimeError(f"Kernel solver failed: {info}")
        block[missing] = solution
    coef = inverse(block)
    coef[missing] = 0
    prediction = left[:, li] @ coef @ right[dj, :]
    return (y.mean() + prediction[i, j]).clip(0, 1)
