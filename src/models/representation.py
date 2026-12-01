"""Representation geometry, coordinate transport, and functional endpoints.

The formulas implement the manuscript's common-coordinate transfer contract. All
coefficient vectors use Fortran (column-major) order, matching
:mod:`src.models.operators`.

The module deliberately separates three objects that the scientific protocol
requires to remain distinct:

1. re-expressing the *same* fitted object in a common coordinate
   (``transport_audit``);
2. re-estimating VARs in the common coordinate (``common_refit``, performed by
   the data layer with these algebra helpers);
3. changing the economic target, e.g. local market-cap weights
   (``local_weights``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .operators import (
    NewsPath,
    finite_function_errors,
    propagation_value_gradient,
    retention_loss,
    unvec,
)


@dataclass(frozen=True)
class CoordinateMap:
    """Affine map ``x_common = T @ x_local + b``."""

    matrix: np.ndarray
    shift: np.ndarray
    target_centre: np.ndarray
    target_scale: np.ndarray
    common_centre: np.ndarray
    common_scale: np.ndarray


def coordinate_map(
    target_centre: np.ndarray,
    target_scale: np.ndarray,
    common_centre: np.ndarray,
    common_scale: np.ndarray,
) -> CoordinateMap:
    """Build ``T = D_*^{-1} D_i`` and ``b = D_*^{-1}(mu_i - mu_*)``.

    Local standardisation is ``x_i = D_i^{-1}(r - mu_i)`` and the common one is
    ``x_* = D_*^{-1}(r - mu_*)``.  Both scales must be strictly positive.
    """
    tc, ts = np.asarray(target_centre, float), np.asarray(target_scale, float)
    cc, cs = np.asarray(common_centre, float), np.asarray(common_scale, float)
    if not (tc.shape == ts.shape == cc.shape == cs.shape) or tc.ndim != 1:
        raise ValueError("Centre and scale vectors must share one dimension")
    if not np.isfinite(np.r_[tc, ts, cc, cs]).all() or (ts <= 0).any() or (cs <= 0).any():
        raise ValueError("Finite centres and strictly positive scales are required")
    matrix = np.diag(ts / cs)
    shift = (tc - cc) / cs
    return CoordinateMap(matrix, shift, tc, ts, cc, cs)


def transform_operator(
    matrix: np.ndarray, intercept: np.ndarray, mapping: CoordinateMap
) -> tuple[np.ndarray, np.ndarray]:
    """``A_* = T A T^{-1}`` and ``c_* = T c + b - A_* b``."""
    a = np.asarray(matrix, float)
    c = np.asarray(intercept, float)
    t = mapping.matrix
    transformed = t @ a @ np.linalg.inv(t)
    return transformed, t @ c + mapping.shift - transformed @ mapping.shift


def news_transform_operator(mapping: CoordinateMap) -> np.ndarray:
    """``K = (T^{-1})^T (x) T`` acting on Fortran-ordered coefficient vectors."""
    t = mapping.matrix
    return np.kron(np.linalg.inv(t).T, t)


def transform_news(news: np.ndarray, mapping: CoordinateMap) -> np.ndarray:
    """``u_* = K u`` for a single vector or a time x parameter matrix."""
    k = news_transform_operator(mapping)
    values = np.asarray(news, float)
    if values.ndim == 1:
        return k @ values
    return values @ k.T


def transform_gradient(gradient: np.ndarray, mapping: CoordinateMap) -> np.ndarray:
    """``g_* = K^{-T} g``; preserves the directional derivative."""
    k = news_transform_operator(mapping)
    values = np.asarray(gradient, float)
    if values.ndim == 1:
        return np.linalg.solve(k.T, values)
    return np.linalg.solve(k.T, values.T).T


def transform_covariance(covariance: np.ndarray, mapping: CoordinateMap) -> np.ndarray:
    """``Omega_* = K Omega_i K^T`` for the transported news metric."""
    k = news_transform_operator(mapping)
    return k @ np.asarray(covariance, float) @ k.T


def transform_weights(weights: np.ndarray, mapping: CoordinateMap) -> np.ndarray:
    """Dual weights ``w_* = T^{-T} w`` preserving the scalar function."""
    t = mapping.matrix
    values = np.asarray(weights, float)
    if values.ndim == 1:
        return np.linalg.solve(t.T, values)
    return np.linalg.solve(t.T, values.T).T


def whitened_basis_map(
    mapping: CoordinateMap, common_omega: np.ndarray, local_omega: np.ndarray
) -> np.ndarray:
    """``Q = Omega_*^{-1/2} K Omega_i^{1/2}``; orthogonal when the metric is transported."""
    k = news_transform_operator(mapping)
    inverse_root = np.linalg.inv(symmetric_sqrt(np.asarray(common_omega, float)))
    return inverse_root @ k @ symmetric_sqrt(np.asarray(local_omega, float))


def symmetric_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Symmetric positive-definite square root via eigendecomposition."""
    values = np.asarray(matrix, float)
    values = (values + values.T) / 2
    eigenvalues, vectors = np.linalg.eigh(values)
    if eigenvalues[0] <= 0:
        raise ValueError("Covariance must be positive definite")
    return (vectors * np.sqrt(eigenvalues)) @ vectors.T


def common_news_path(
    months: np.ndarray,
    matrices: np.ndarray,
    intercepts: np.ndarray,
    states: np.ndarray,
    news: np.ndarray,
    predictions: np.ndarray,
    delta: np.ndarray,
    mapping: CoordinateMap,
) -> NewsPath:
    """Re-express a fitted China/US operator path in the common coordinate.

    ``states`` must be the lagged states aligned with ``news``; callers pass the
    saved ``states[:-1]`` slice, exactly as the legacy transfer did.
    """
    t = mapping.matrix
    transformed_matrices = np.array([t @ value @ np.linalg.inv(t) for value in matrices])
    if np.linalg.norm(mapping.shift) > 1e-12:
        raise ValueError(
            "An affine shifted state cannot preserve a zero-intercept propagation function; use common_refit"
        )
    common_news = transform_news(news, mapping)
    common_predictions = transform_news(predictions, mapping)
    common_delta = transform_news(delta, mapping)
    common_states = np.asarray(states, float) @ t.T + mapping.shift
    n = transformed_matrices.shape[1]
    return NewsPath(
        pd.PeriodIndex(np.asarray(months).astype(str), freq="M"),
        common_news + common_predictions,
        common_predictions,
        common_news,
        common_delta,
        np.array([unvec(value, n) for value in common_predictions]),
        common_states,
    )


def functional_end_points(
    news_path: NewsPath,
    scale: Any,
    basis: np.ndarray,
    weights: np.ndarray,
    gradients: np.ndarray,
    months: pd.PeriodIndex | None = None,
    horizon: int = 22,
    discount: float = 1.0,
) -> dict[str, float]:
    """The two jointly reported migration end points on a declared month set.

    ``L_sens`` is the squared sensitivity mass outside the projection and
    ``L_func`` is the relative RMS error of the finite-perturbation function.
    Both denominators are checked: a degenerate denominator returns ``nan``
    rather than an artificial pass.
    """
    finite = finite_function_errors(news_path, scale, basis, weights, horizon, discount)
    sensitivities = np.asarray(gradients, float) @ scale.sqrt
    if months is not None:
        mask = news_path.index.isin(pd.PeriodIndex(months, freq="M"))
        finite = finite.loc[mask]
        sensitivities = sensitivities[mask]
    if not len(finite):
        return {"sensitivity_loss": float("nan"), "functional_relative_rms": float("nan")}
    denominator = float(np.sum(finite["full"].to_numpy() ** 2))
    functional = (
        float(np.sqrt(np.sum((finite["full"] - finite["retained"]).to_numpy() ** 2) / denominator))
        if denominator > 1e-24
        else float("nan")
    )
    return {
        "sensitivity_loss": retention_loss(sensitivities, basis),
        "functional_relative_rms": functional,
    }


def weighted_overlap(
    basis: np.ndarray, local_basis: np.ndarray, target_second_moment: np.ndarray
) -> dict[str, float]:
    """Directional target-sensitivity overlap ``A_e(B | V)``.

    It is invariant to rotations and sign changes *inside* each basis, and it
    must be reported together with the local mass.  It is not the full-space
    retention rate; that quantity is also returned.
    """
    b = np.asarray(basis, float)
    v = np.asarray(local_basis, float)
    c = np.asarray(target_second_moment, float)
    if b.ndim != 2 or v.ndim != 2 or c.shape != (b.shape[0], b.shape[0]):
        raise ValueError("Bases and target second moment have incompatible shapes")
    if b.shape[1] != v.shape[1]:
        raise ValueError("Weighted overlap requires matched dimensions")
    trace_total = float(np.trace(c))
    if trace_total <= 1e-24:
        return {
            "overlap": float("nan"),
            "local_mass": float("nan"),
            "full_retention": float("nan"),
        }
    local = v.T @ c @ v
    cross = v.T @ b
    local_mass = float(np.trace(local) / trace_total)
    overlap = (
        float(np.trace(cross.T @ local @ cross) / np.trace(local))
        if np.trace(local) > 0
        else float("nan")
    )
    full_retention = float(np.trace(b.T @ c @ b) / trace_total)
    return {
        "overlap": overlap,
        "local_mass": local_mass,
        "full_retention": full_retention,
    }


def projection_distance(basis_a: np.ndarray, basis_b: np.ndarray) -> float:
    """``||P_A - P_B||_F / sqrt(2k)`` for equal-dimensional orthonormal bases."""
    a, b = np.asarray(basis_a, float), np.asarray(basis_b, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Projection distance requires equal-dimensional bases")
    k = a.shape[1]
    cross = a.T @ b
    squared = 2 * k - 2 * float(np.sum(cross**2))
    return float(np.sqrt(max(squared, 0.0)) / np.sqrt(2 * k))


def eigen_gap(eigenvalues: np.ndarray, k: int) -> float:
    """Gap between the k-th and (k+1)-th training eigenvalues."""
    values = np.asarray(eigenvalues, float).reshape(-1)
    if not 1 <= k < len(values):
        return float("nan")
    return float(values[k - 1] - values[k])


def target_second_moment(sensitivities: np.ndarray) -> np.ndarray:
    """Uncentered target sensitivity second moment ``C_e``."""
    values = np.asarray(sensitivities, float)
    if values.ndim != 2 or not len(values):
        raise ValueError("Sensitivities must be a nonempty time x parameter matrix")
    return values.T @ values / len(values)


def source_aging_decomposition(
    old_on_china: float, recent_on_china: float, local_on_china: float
) -> dict[str, float]:
    """Check ``[L(U_O)-L(U_R)] + [L(U_R)-L(C_R)] = L(U_O)-L(C_R)``.

    The equality is algebraic and is returned explicitly so the manuscript
    cannot silently report one term on a different sample or metric.
    """
    values = np.array([old_on_china, recent_on_china, local_on_china], float)
    if not np.isfinite(values).all():
        return {
            "source_aging": float("nan"),
            "contemporaneous_source": float("nan"),
            "total": float("nan"),
            "reconciliation_error": float("nan"),
        }
    aging = old_on_china - recent_on_china
    contemporaneous = recent_on_china - local_on_china
    total = old_on_china - local_on_china
    return {
        "source_aging": float(aging),
        "contemporaneous_source": float(contemporaneous),
        "total": float(total),
        "reconciliation_error": float(abs(aging + contemporaneous - total)),
    }


def linear_and_finite_messages(
    news_path: NewsPath,
    scale: Any,
    weights: np.ndarray,
    horizon: int = 22,
    discount: float = 1.0,
) -> pd.DataFrame:
    """Full-news linear and finite function messages at realized months.

    ``linear = g_t' u_{t+1}`` and ``finite = H(A+u)-H(A)``; the curvature column
    is the exact remainder.  These are realized-month generated factors, not
    month-start return forecasts.
    """
    rows = []
    wrows = (
        np.repeat(np.asarray(weights)[None], len(news_path.index), axis=0)
        if np.asarray(weights).ndim == 1
        else np.asarray(weights)
    )
    for a0, y, u, w in zip(
        news_path.reference_matrices, news_path.states, news_path.news, wrows, strict=True
    ):
        value, gradient = propagation_value_gradient(a0, y, w, horizon, discount)
        shocked, _ = propagation_value_gradient(a0 + unvec(u, len(y)), y, w, horizon, discount)
        linear = float(gradient @ u)
        rows.append(
            {"full": shocked - value, "linear": linear, "curvature": shocked - value - linear}
        )
    return pd.DataFrame(rows, index=news_path.index)


def response_components(
    matrix: np.ndarray, state: np.ndarray, horizon: int = 22, discount: float = 1.0
) -> np.ndarray:
    """Predetermined industry response vector ``sum_h delta^h A^h Y``."""
    a = np.asarray(matrix, float)
    y = np.asarray(state, float)
    total = np.zeros_like(y)
    current = y.copy()
    for h in range(1, horizon + 1):
        current = a @ current
        total += discount**h * current
    return total


def weighted_overlap_from_sensitivities(
    basis: np.ndarray, local_basis: np.ndarray, sensitivities: np.ndarray
) -> dict[str, float]:
    """Convenience wrapper using ``C_e = S'S/T``."""
    return weighted_overlap(basis, local_basis, target_second_moment(sensitivities))
