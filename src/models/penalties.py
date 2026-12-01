"""Congruent penalties in a declared common risk coordinate.

If f=M'v and a linear coefficient is b, its common loading is Mb. Penalizing
||Mb||² uses M'M, not a new diagonal ridge after each rotation/standardization.
"""

from __future__ import annotations

import numpy as np


def common_penalty(transform):
    """Implement the `common_penalty` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param transform: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    m = np.asarray(transform, float)
    if m.ndim != 2 or not np.isfinite(m).all():
        raise ValueError("Finite common-coordinate factor transform required")
    metric = m.T @ m
    diagonal = np.diag(metric)
    if np.count_nonzero(metric - np.diag(diagonal)) == 0:
        if (diagonal <= 0).any():
            raise ValueError("Factor transform does not identify an independent penalty coordinate")
    else:
        try:
            np.linalg.cholesky(metric)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Factor transform does not identify an independent penalty coordinate"
            ) from exc
    return metric


def generalized_ridge(x, y, ridge, metric, *, intercept=True):
    """Implement the `generalized_ridge` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param x: Input argument used by this operation.
    :param y: Input argument used by this operation.
    :param ridge: Input argument used by this operation.
    :param metric: Input argument used by this operation.
    :param intercept: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x, y, p = np.asarray(x, float), np.asarray(y, float), np.asarray(metric, float)
    if p.shape != (x.shape[1], x.shape[1]) or not np.allclose(p, p.T):
        raise ValueError("Penalty must be a symmetric factor-coordinate matrix")
    diagonal = np.diag(p)
    is_diagonal = np.count_nonzero(p - np.diag(diagonal)) == 0
    if ridge < 0 or (is_diagonal and (diagonal <= 0).any()):
        raise ValueError("Positive definite penalty and nonnegative ridge required")
    ym, xm = (y.mean(axis=0), x.mean(axis=0)) if intercept else (0.0, np.zeros(x.shape[1]))
    # Whiten the penalty once, permitting an exact n-sized dual solve when p>n.
    if is_diagonal:
        transform = 1 / np.sqrt(diagonal)
        z = (x - xm) * transform
    else:
        chol = np.linalg.cholesky(p)
        transform = np.linalg.solve(chol.T, np.eye(len(p)))
        z = (x - xm) @ transform
    if ridge > 0 and z.shape[1] > len(z):
        coefficient = z.T @ np.linalg.solve(z @ z.T + len(z) * ridge * np.eye(len(z)), y - ym)
    else:
        coefficient = np.linalg.lstsq(
            z.T @ z + len(z) * ridge * np.eye(z.shape[1]), z.T @ (y - ym), rcond=None
        )[0]
    slopes = (
        transform.reshape((-1,) + (1,) * (coefficient.ndim - 1)) * coefficient
        if is_diagonal
        else transform @ coefficient
    )
    return slopes, ym - xm @ slopes if intercept else np.zeros(y.shape[1:])


def augmented_sdf_metric(factor_metric, conditional_mask, *, conditional):
    """Common penalty on a1, levels and registered state interactions; a0 free."""
    p = np.asarray(factor_metric, float)
    mask = np.asarray(conditional_mask, bool)
    blocks = [np.ones((1, 1))] if conditional else []
    blocks.append(p)
    if conditional and mask.any():
        blocks.append(p[np.ix_(mask, mask)])
    size = 1 + sum(len(b) for b in blocks)
    result = np.zeros((size, size))
    pos = 1
    for block in blocks:
        result[pos : pos + len(block), pos : pos + len(block)] = block
        pos += len(block)
    return result
