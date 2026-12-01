"""Dimension budgets, numerical rank, and downstream identification limits.

The registered dimension-search contract requires that:

* every integer dimension from one through the branch execution limit is
  evaluated; the limit is ``min(configuration cap, p, T_g, numerical rank)``;
* the training sensitivity matrix is the *uncentered* gradient outer-product,
  so its algebraic rank bound is ``T_g`` and is never mechanically reduced by one;
* the numerical rank uses a tolerance fixed before any Validation result is seen;
* absolute dimension, ``k/N`` (industry count) and ``k/p`` (parameter space) are
  reported together;
* a first-order, fixed-weight structural bound of ``N`` is reported separately;
* downstream Fama--MacBeth count limits are computed from the *actual* asset
  menu rather than hard-coded from the manuscript example.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isqrt
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DimensionManifest:
    """Machine-readable branch dimension ledger."""

    branch: str
    n_industries: int
    n_parameters: int
    n_gradient_columns: int
    n_valid_gradient_columns: int
    rank_absolute_tolerance: float
    rank_relative_tolerance: float
    rank_threshold: float
    numerical_rank: int
    parameter_bound: int
    configuration_cap: int
    execution_limit: int
    truncated_by: str
    first_singular_value: float
    last_positive_singular_value: float

    def as_dict(self) -> dict[str, Any]:
        """Return the structured result as a serialization-ready mapping.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        return asdict(self)


def scaled_training_gradients(gradients: np.ndarray, scale: Any) -> np.ndarray:
    """Weighted sensitivity columns ``s_t = Omega_0^{1/2} g_t``."""
    values = np.asarray(gradients, dtype=float)
    if values.ndim != 2 or not len(values):
        raise ValueError("Training gradients must be a nonempty time x parameter matrix")
    if not np.isfinite(values).all():
        raise ValueError("Training gradients contain nonfinite values")
    return values @ np.asarray(scale.sqrt, dtype=float)


def gradient_spectrum(gradients: np.ndarray, scale: Any) -> np.ndarray:
    """Singular values of ``S_Train / sqrt(T_g)`` (noncentered second moment)."""
    weighted = scaled_training_gradients(gradients, scale)
    return np.linalg.svd(weighted / np.sqrt(len(weighted)), compute_uv=False)


def rank_threshold(singular: np.ndarray, abs_tol: float = 0.0, rel_tol: float = 1e-8) -> float:
    """Fixed-rules numerical-rank threshold ``max(tau_abs, tau_rel * sigma_1)``."""
    values = np.asarray(singular, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Singular values must be a finite nonempty vector")
    if abs_tol < 0 or not 0 <= rel_tol < 1:
        raise ValueError("Use nonnegative absolute and relative rank tolerances")
    return float(max(abs_tol, rel_tol * values[0]))


def dimension_manifest(
    branch: str,
    gradients: np.ndarray,
    scale: Any,
    configuration_cap: int,
    *,
    abs_tol: float = 0.0,
    rel_tol: float = 1e-8,
) -> DimensionManifest:
    """Build the branch ledger used to construct the actual integer grid.

    A branch with no finite gradient column, or with a numerically zero
    sensitivity matrix, is *not runnable*; callers must retain that status rather
    than manufacture a passing dimension from an empty null space.
    """
    if not isinstance(configuration_cap, (int, np.integer)) or configuration_cap < 1:
        raise ValueError("Configuration cap must be a positive integer")
    values = np.asarray(gradients, dtype=float)
    if values.ndim != 2:
        raise ValueError("Gradients must be a time x parameter matrix")
    finite_rows = np.isfinite(values).all(axis=1)
    valid = values[finite_rows]
    n_parameters = values.shape[1]
    n_columns = int(finite_rows.sum())
    if not n_columns:
        raise ValueError(f"{branch}: no valid training gradient can identify a dimension")
    singular = gradient_spectrum(valid, scale)
    threshold = rank_threshold(singular, abs_tol, rel_tol)
    numerical_rank = int(np.sum(singular > threshold))
    if numerical_rank == 0:
        raise ValueError(f"{branch}: training sensitivity is numerically zero; search set is empty")
    parameter_bound = min(n_parameters, n_columns, numerical_rank)
    execution_limit = int(min(int(configuration_cap), parameter_bound))
    candidates = {
        "configuration_cap": int(configuration_cap),
        "n_parameters": int(n_parameters),
        "n_gradient_columns": n_columns,
        "numerical_rank": numerical_rank,
    }
    governing = min(candidates, key=lambda key: candidates[key])
    root = isqrt(n_parameters)
    return DimensionManifest(
        branch=str(branch),
        n_industries=int(root) if root * root == n_parameters else 0,
        n_parameters=int(n_parameters),
        n_gradient_columns=int(values.shape[0]),
        n_valid_gradient_columns=n_columns,
        rank_absolute_tolerance=float(abs_tol),
        rank_relative_tolerance=float(rel_tol),
        rank_threshold=float(threshold),
        numerical_rank=numerical_rank,
        parameter_bound=int(parameter_bound),
        configuration_cap=int(configuration_cap),
        execution_limit=execution_limit,
        truncated_by=governing,
        first_singular_value=float(singular[0]),
        last_positive_singular_value=float(singular[numerical_rank - 1]),
    )


def candidate_values(spec: Any) -> list[int] | None:
    """Translate a configuration ``directions.candidates`` entry into integers.

    ``None`` means "the full integer grid implied by the configuration cap";
    an integer is that cap; a list is an explicit (possibly sparse) grid.
    """
    if spec is None or isinstance(spec, str) and spec.lower() in {"all", "full"}:
        return None
    if isinstance(spec, (int, np.integer)):
        if spec < 1:
            raise ValueError("Candidate cap must be positive")
        return list(range(1, int(spec) + 1))
    values = sorted({int(value) for value in spec})
    if not values or values[0] < 1:
        raise ValueError("Candidate grid must contain positive integers")
    return values


def configuration_cap(spec: Any, fallback: int | None = None) -> int:
    """Configuration cap implied by a candidate specification."""
    if isinstance(spec, (int, np.integer)):
        return int(spec)
    values = candidate_values(spec)
    if values is None:
        if fallback is None:
            raise ValueError("A configuration cap is required when candidates='all'")
        return int(fallback)
    return int(max(values))


def resolve_candidates(
    spec: Any,
    execution_limit: int,
    *,
    fallback_cap: int | None = None,
) -> list[int]:
    """Restrict the configured grid to the branch execution limit.

    Candidates above the actual rank bound are *not* silently evaluated; they are
    dropped and the truncation is recorded in the manifest by the caller.
    """
    if not isinstance(execution_limit, (int, np.integer)) or execution_limit < 1:
        raise ValueError("Execution limit must be a positive integer")
    values = candidate_values(spec)
    if values is None:
        cap = configuration_cap(spec, fallback_cap)
        values = list(range(1, cap + 1))
    selected = [value for value in values if 1 <= value <= int(execution_limit)]
    if not selected:
        raise ValueError(
            "No configured candidate lies inside the actual execution limit; "
            "register a new grid instead of extending the training null space"
        )
    return selected


def budget_report(k: int, n_industries: int, n_parameters: int) -> dict[str, float | int]:
    """Report absolute, industry-relative and parameter-relative budgets."""
    if k < 1 or n_industries < 1 or n_parameters < n_industries:
        raise ValueError("Invalid budget dimensions")
    return {
        "k": int(k),
        "n_industries": int(n_industries),
        "n_parameters": int(n_parameters),
        "k_over_n": float(k / n_industries),
        "k_over_p": float(k / n_parameters),
    }


def first_order_structural_rank(n_industries: int) -> int:
    """Rank of ``Range{Omega^{1/2}(I_N (x) omega)}`` under fixed weights."""
    if n_industries < 1:
        raise ValueError("Industry count must be positive")
    return int(n_industries)


def first_order_structural_space(omega_sqrt: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the first-order fixed-weight structural space.

    For column-major coefficients the H=1 gradient is
    ``g_t = Y_t (x) omega``, so the fixed-weight image has at most ``N``
    directions.  Time-varying weights invalidate this bound and must be
    registered as a separate structural definition.
    """
    scale = np.asarray(omega_sqrt, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    n = len(w)
    if scale.shape != (n * n, n * n) or not np.isfinite(scale).all():
        raise ValueError("Omega square root must match the N^2 coefficient space")
    if not np.isfinite(w).all() or np.linalg.norm(w) <= 1e-14:
        raise ValueError("A nonzero fixed weight vector defines the structural space")
    raw = scale @ np.kron(np.eye(n), w[:, None])
    basis, upper = np.linalg.qr(raw)
    diagonal = np.abs(np.diag(upper))
    keep = diagonal > max(1e-12, 1e-10 * diagonal.max(initial=0.0))
    if not keep.all():
        basis = basis[:, keep]
    return basis


def orthogonal_residual_fraction(gradients: np.ndarray, structural_basis: np.ndarray) -> float:
    """``rho_perp``: share of sensitivity outside the structural space."""
    values = np.asarray(gradients, dtype=float)
    basis = np.asarray(structural_basis, dtype=float)
    total = float(np.sum(values**2))
    if total <= 1e-24:
        return float("nan")
    residual = values - (values @ basis) @ basis.T
    return float(np.sum(residual**2) / total)


def horizon_relative_difference(gradient_1: np.ndarray, gradient_h: np.ndarray) -> float:
    """``kappa_H`` for multi-horizon gradient differences (not a variance share)."""
    a = np.asarray(gradient_1, dtype=float)
    b = np.asarray(gradient_h, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Compared horizons must share a gradient shape")
    denominator = float(np.sum(b**2))
    if denominator <= 1e-24:
        return float("nan")
    return float(np.sqrt(np.sum((b - a) ** 2) / denominator))


def pricing_identification_count(
    n_estimated_assets: int,
    n_base_factors: int,
    k: int,
    *,
    intercept: bool = True,
    residual_df: int = 1,
) -> dict[str, Any]:
    """Necessary count condition for a joint cross-sectional regression.

    ``q = 1 + K_B + k`` columns (with intercept) must be full column rank.  This
    is an algebraic boundary, not a sufficient condition for reliable inference.
    """
    if n_estimated_assets < 1 or n_base_factors < 0 or k < 0:
        raise ValueError("Negative or empty pricing dimensions")
    if residual_df < 0:
        raise ValueError("Residual degrees of freedom must be nonnegative")
    intercept_count = 1 if intercept else 0
    q = intercept_count + int(n_base_factors) + int(k)
    maximum = int(n_estimated_assets) - int(n_base_factors) - intercept_count
    allowed = int(n_estimated_assets) - int(n_base_factors) - intercept_count - int(residual_df)
    return {
        "n_estimated_assets": int(n_estimated_assets),
        "n_base_factors": int(n_base_factors),
        "k": int(k),
        "intercept": bool(intercept),
        "design_columns": int(q),
        "max_k_full_rank": int(maximum),
        "max_k_with_residual_df": int(allowed),
        "full_column_rank_feasible": bool(k <= maximum),
        "retains_cross_sectional_residual_df": bool(k <= allowed),
        "units": "count",
        "scope": "necessary algebraic count condition only; not weak-factor inference",
    }
