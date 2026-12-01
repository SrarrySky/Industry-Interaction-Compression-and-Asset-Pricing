"""Auditable conditional inference and model-dependent full-pipeline resampling.

No function in this module asserts coverage of generated regressors. HAC and
fixed-prediction blocks are conditional tools; full-pipeline coverage must be
measured under the registered synthetic worlds before interpreting real data.
"""

from __future__ import annotations

import faulthandler
import json
import os
import pickle
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from threadpoolctl import threadpool_limits

from ..core.runtime import (
    check_free_disk,
    current_process,
    output_lock,
    process_tree_rss_gib,
    replace_file_with_retry,
    validate_resources,
)


def _matrix(values: ArrayLike) -> NDArray[np.float64]:
    """Implement the `_matrix` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Expected at least three complete, finite time observations")
    return x


def hac_lag(n_observations: int) -> int:
    """Prespecified Newey--West rule; never tune this rule to a p-value."""
    if n_observations < 3:
        raise ValueError("At least three observations are required")
    return min(n_observations - 1, int(np.floor(4 * (n_observations / 100) ** (2 / 9))))


def hac_long_run_covariance(values: ArrayLike, lags: int | None = None) -> NDArray[np.float64]:
    """Bartlett HAC covariance of the observation process, not of its mean."""
    x = _matrix(values)
    n = len(x)
    lag = hac_lag(n) if lags is None else lags
    if not isinstance(lag, (int, np.integer)) or not 0 <= lag < n:
        raise ValueError("lags must be an integer in [0, T)")
    centered = x - x.mean(axis=0)
    covariance = centered.T @ centered / n
    for j in range(1, lag + 1):
        cross = centered[j:].T @ centered[:-j] / n
        covariance += (1 - j / (lag + 1)) * (cross + cross.T)
    return (covariance + covariance.T) / 2


@dataclass(frozen=True)
class MeanInference:
    """Structured record or service object for the MeanInference stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    covariance: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    p_value: NDArray[np.float64]
    n_observations: int
    lags: int
    scope: str = "conditional_on_saved_predictions_and_training"


def hac_mean(values: ArrayLike, lags: int | None = None, alpha: float = 0.05) -> MeanInference:
    """Implement the `hac_mean` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :param lags: Input argument used by this operation.
    :param alpha: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = _matrix(values)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    lag = hac_lag(len(x)) if lags is None else lags
    covariance = hac_long_run_covariance(x, lag) / len(x)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    estimate = x.mean(axis=0)
    critical = stats.norm.ppf(1 - alpha / 2)
    ratio = np.divide(estimate, se, out=np.full_like(estimate, np.nan), where=se > 0)
    return MeanInference(
        estimate,
        se,
        covariance,
        estimate - critical * se,
        estimate + critical * se,
        2 * stats.norm.sf(np.abs(ratio)),
        len(x),
        lag,
    )


def wald_test(
    estimate: ArrayLike,
    covariance: ArrayLike,
    null: ArrayLike | float = 0.0,
    rank_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Joint conditional Wald test, refusing rank-deficient identification."""
    delta = np.atleast_1d(np.asarray(estimate, float)) - np.asarray(null, float)
    cov = np.asarray(covariance, float)
    if (
        delta.ndim != 1
        or not np.isfinite(delta).all()
        or cov.shape != (len(delta), len(delta))
        or not np.isfinite(cov).all()
    ):
        raise ValueError("Covariance shape/values are invalid")
    eig = np.linalg.eigvalsh((cov + cov.T) / 2)
    threshold = max(float(eig.max()), np.finfo(float).tiny) * rank_tolerance
    rank = int(np.sum(eig > threshold))
    if rank < len(delta):
        return {
            "statistic": None,
            "p_value": None,
            "degrees_of_freedom": rank,
            "status": "weak_or_rank_deficient",
            "eigenvalues": eig.tolist(),
        }
    statistic = float(delta @ np.linalg.solve(cov, delta))
    return {
        "statistic": statistic,
        "p_value": float(stats.chi2.sf(statistic, len(delta))),
        "degrees_of_freedom": len(delta),
        "status": "conditional_asymptotic",
        "eigenvalues": eig.tolist(),
    }


def holm_adjust(p_values: ArrayLike) -> NDArray[np.float64]:
    """Step-down FWER adjustment. Missing tests remain missing and count in family."""
    p = np.asarray(p_values, float)
    if p.ndim != 1 or np.any((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)):
        raise ValueError("p-values must be a vector in [0, 1] or NaN")
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    ordered = np.where(np.isfinite(p[order]), p[order], 1)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * ordered))
    result = np.empty_like(p)
    result[order] = adjusted
    result[~np.isfinite(p)] = np.nan
    return result


def fdr_adjust(p_values: ArrayLike) -> NDArray[np.float64]:
    """Benjamini--Hochberg for separately labeled exploratory anomaly families."""
    p = np.asarray(p_values, float)
    if p.ndim != 1 or np.any((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)):
        raise ValueError("p-values must be a vector in [0, 1] or NaN")
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    ordered = np.where(np.isfinite(p[order]), p[order], 1)
    adjusted = np.minimum(
        1, np.minimum.accumulate((ordered * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    )
    result = np.empty_like(p)
    result[order] = adjusted
    result[~np.isfinite(p)] = np.nan
    return result


def alpha_hac(returns: ArrayLike, factors: ArrayLike, lags: int | None = None) -> dict[str, Any]:
    """OLS alpha with time-series HAC sandwich, conditional on supplied factors."""
    y, f = _matrix(returns), _matrix(factors)
    if len(y) != len(f):
        raise ValueError("Returns and factors must share complete months")
    design = np.column_stack([np.ones(len(y)), f])
    if len(y) <= design.shape[1] + 2 or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Insufficient observations or unidentified factor design")
    gram_inv = np.linalg.inv(design.T @ design / len(y))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    errors = []
    for i in range(y.shape[1]):
        score = design * residual[:, [i]]
        covariance = gram_inv @ hac_long_run_covariance(score, lags) @ gram_inv / len(y)
        errors.append(np.sqrt(max(covariance[0, 0], 0)))
    return {
        "alpha": coefficients[0],
        "standard_error": np.array(errors),
        "coefficients": coefficients,
        "residuals": residual,
        "n_observations": len(y),
        "scope": "conditional_on_factors_not_generated_regressor_coverage",
    }


def equivalence_tost(
    estimate: ArrayLike,
    standard_error: ArrayLike,
    tolerance: float = 0.001,
    alpha: float = 0.05,
    degrees_of_freedom: int | None = None,
) -> dict[str, Any]:
    """Monthly alpha equivalence, with explicit units and family adjustments.

    A single TOST at alpha uses a 1-2*alpha interval. Family simultaneous
    intervals are conservative Bonferroni 1-alpha intervals; five independent
    90% intervals are never labeled a simultaneous equivalence result.
    """
    value, se = np.broadcast_arrays(
        np.atleast_1d(estimate).astype(float), np.atleast_1d(standard_error).astype(float)
    )
    if value.ndim != 1 or not np.isfinite(value).all() or not np.isfinite(se).all():
        raise ValueError("Estimates and standard errors must be finite vectors")
    if np.any(se <= 0) or tolerance <= 0 or not 0 < alpha < 0.5:
        raise ValueError("Positive standard errors/tolerance and alpha in (0, .5) required")
    if degrees_of_freedom is not None and degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be positive")
    distribution = stats.norm if degrees_of_freedom is None else stats.t(degrees_of_freedom)
    p_lower = distribution.sf((value + tolerance) / se)
    p_upper = distribution.cdf((value - tolerance) / se)
    p_value = np.maximum(p_lower, p_upper)
    critical_single = distribution.ppf(1 - alpha)
    critical_family = distribution.ppf(1 - alpha / (2 * len(value)))
    lower, upper = value - critical_family * se, value + critical_family * se
    return {
        "estimate": value,
        "tolerance_monthly_decimal": tolerance,
        "p_value": p_value,
        "p_value_holm": holm_adjust(p_value),
        "single_tost_lower": value - critical_single * se,
        "single_tost_upper": value + critical_single * se,
        "simultaneous_lower": lower,
        "simultaneous_upper": upper,
        "simultaneous_confidence_level": 1 - alpha,
        "equivalent_simultaneous": (lower > -tolerance) & (upper < tolerance),
        "all_equivalent_simultaneous": bool(np.all((lower > -tolerance) & (upper < tolerance))),
        "scope": "conditional_asymptotic_requires_generated_quantity_calibration",
    }


def simultaneous_max_stat_interval(
    estimate: ArrayLike,
    standard_error: ArrayLike,
    bootstrap_estimates: ArrayLike,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Family interval from centered full-pipeline bootstrap max statistics.

    Fixed original standard errors studentize the draws. Coverage depends on
    the supplied bootstrap and must be calibrated under known-truth worlds.
    """
    value, se = np.broadcast_arrays(
        np.atleast_1d(estimate).astype(float), np.atleast_1d(standard_error).astype(float)
    )
    draws = np.asarray(bootstrap_estimates, float)
    if value.ndim != 1 or draws.ndim != 2 or draws.shape[1] != len(value) or len(draws) < 19:
        raise ValueError("Expected estimate/se vectors and >=19 bootstrap vectors")
    if (
        not np.isfinite(draws).all()
        or not np.isfinite(value).all()
        or not np.isfinite(se).all()
        or np.any(se <= 0)
    ):
        raise ValueError("Finite draws/estimates and positive standard errors required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    maximum = np.max(np.abs((draws - value[None]) / se[None]), axis=1)
    critical = float(np.quantile(maximum, 1 - alpha))
    return {
        "lower": value - critical * se,
        "upper": value + critical * se,
        "critical_max_stat": critical,
        "n_bootstrap": len(draws),
        "scope": "supplied_bootstrap_requires_world_specific_simultaneous_coverage_calibration",
    }


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Circular blocks; the length is supplied by a frozen protocol."""
    if n < 2 or not isinstance(block_length, (int, np.integer)) or not 1 <= block_length <= n:
        raise ValueError("Require 1 <= block_length <= n and n >= 2")
    starts = rng.integers(0, n, size=int(np.ceil(n / block_length)))
    return ((starts[:, None] + np.arange(block_length)) % n).reshape(-1)[:n]


def pricing_rmse(residuals: ArrayLike) -> float:
    """Eq. (33): mean each asset's time residual first, then RMS across assets."""
    x = _matrix(residuals)
    return float(np.sqrt(np.mean(x.mean(axis=0) ** 2)))


def paired_pricing_noninferiority(
    compressed_residuals: ArrayLike,
    full_residuals: ArrayLike,
    tolerance: float = 0.0005,
    *,
    block_length: int = 12,
    n_bootstrap: int = 999,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Conditional paired noninferiority of RMSE difference (compressed-full)."""
    result = paired_pricing_basic_inference(
        compressed_residuals,
        full_residuals,
        tolerance=tolerance,
        block_length=block_length,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
    )
    return {
        **result,
        "difference_monthly_decimal": result["estimate_monthly_decimal"],
        "tolerance_monthly_decimal": tolerance,
        "noninferior": bool(
            result.get("upper_one_sided") is not None and result["upper_one_sided"] < tolerance
        ),
        "scope": "conditional_on_saved_predictions_excludes_training_selection",
        "bootstrap_draws": result.get("bootstrap_draws", np.array([])),
    }


def paired_pricing_basic_inference(
    left_residuals: ArrayLike,
    right_residuals: ArrayLike,
    *,
    dates: Sequence[Any] | pd.Index | None = None,
    tolerance: float | None = None,
    block_length: int = 12,
    n_bootstrap: int = 999,
    seed: int = 42,
    alpha: float = 0.05,
    allow_noncontiguous: bool = False,
    metric: str = "pricing_loss",
    weight: ArrayLike | None = None,
    _return_mean_draws: bool = False,
) -> dict[str, Any]:
    """Date-aware paired comparison with one interval convention.

    The point estimate is ``L_left - L_right`` (positive = left model worse),
    where each loss averages residuals over time per asset and then takes the
    cross-sectional RMS.  Resampling always draws one common block index set for
    both models and recomputes the *whole* statistic.

    Intervals use the basic/centered convention

    ``CI = [d - q_{1-a/2}(z*), d - q_{a/2}(z*)]`` and
    ``U = d - q_{a}(z*)``, ``L = d - q_{1-a}(z*)`` with ``z* = d* - d``.

    When the declared months are not calendar contiguous, the ordinary block
    method is refused: the point estimate is retained and the interval is
    reported as unavailable.  A gapped sensitivity run must be labelled as such.
    """
    left, right = _matrix(left_residuals), _matrix(right_residuals)
    if left.shape != right.shape:
        raise ValueError("Both models must use the same months and assets")
    if metric not in {"pricing_loss", "euler_distance"}:
        raise ValueError("Unknown paired endpoint")
    if metric == "euler_distance":
        w = np.asarray(weight, float)
        if w.shape != (left.shape[1], left.shape[1]) or not np.isfinite(w).all():
            raise ValueError("Euler comparison requires one finite shared W0")
        if not np.allclose(w, w.T) or np.linalg.eigvalsh(w).min() < -1e-10:
            raise ValueError("W0 must be symmetric positive semidefinite")

        def loss(x):
            """Implement the `loss` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param x: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            mean = np.mean(x, axis=0)
            return float(np.sqrt(max(0.0, mean @ w @ mean)))
    else:
        loss = pricing_rmse
    if not 0 < alpha < 0.5 or n_bootstrap < 19:
        raise ValueError("alpha in (0, .5) and at least 19 resamples are required")
    estimate_decimal = loss(left) - loss(right)
    periods = None
    contiguous = None
    runs = 1
    longest_run = len(left)
    if dates is not None:
        index = pd.Index(dates)
        if len(index) != len(left):
            raise ValueError("dates must align with residual rows")
        periods = pd.PeriodIndex(pd.to_datetime(index), freq="M")
        if periods.has_duplicates:
            raise ValueError("Duplicate realized months are not a valid comparison sample")
        gaps = np.diff(periods.asi8)
        contiguous = bool(np.all(gaps == 1))
        breaks = np.r_[0, np.flatnonzero(gaps != 1) + 1, len(periods)]
        runs = int(len(breaks) - 1)
        longest_run = int(np.max(np.diff(breaks)))
    status = "available"
    if len(left) < max(2, block_length * 2):
        status = "unavailable_insufficient_contiguous_history"
    if contiguous is False and not allow_noncontiguous:
        status = "unavailable_noncontiguous_calendar"
    result: dict[str, Any] = {
        "estimate_monthly_decimal": float(estimate_decimal),
        "estimate_bps_month": float(estimate_decimal * 10_000),
        "left_loss_monthly_decimal": float(loss(left)),
        "right_loss_monthly_decimal": float(loss(right)),
        "n_months": int(len(left)),
        "n_assets": int(left.shape[1]),
        "calendar_contiguous": contiguous,
        "n_runs": runs,
        "longest_run": longest_run,
        "interval_status": status,
        "block_length": block_length,
        "n_bootstrap": n_bootstrap,
        "interval_method": "basic_centered_conditional_on_saved_predictions",
        "inference_scope": "conditional_on_saved_predictions_excludes_upstream_selection",
        "calibration_status": "uncalibrated_no_coverage_claim",
        "ci_lower": None,
        "ci_upper": None,
        "lower_one_sided": None,
        "upper_one_sided": None,
        "p_value_boundary_centered": None,
        "degenerate_zero_difference": False,
    }
    if contiguous is False and allow_noncontiguous:
        result.update(
            interval_method="gapped_sequence_basic_centered_sensitivity",
            inference_scope=(
                "sensitivity_on_observed_month_sequence_excludes_calendar_gaps_"
                "and_upstream_selection"
            ),
            calibration_status="uncalibrated_gapped_sequence_sensitivity",
        )
    if status != "available":
        return result
    rng = np.random.default_rng(seed)
    # Generate the exact same seed-addressed block indices as the former
    # scalar loop, then evaluate time means in bounded vectorized batches.
    # Pricing loss and Euler distance depend on each resample only through its
    # assetwise mean, so this removes Python-level work without changing the
    # statistic, draws, or 4,999-resample protocol.
    indices = np.vstack(
        [moving_block_indices(len(left), block_length, rng) for _ in range(n_bootstrap)]
    )
    left_means = np.empty((n_bootstrap, left.shape[1]))
    right_means = np.empty_like(left_means)
    batch_size = max(1, min(128, n_bootstrap))
    for begin in range(0, n_bootstrap, batch_size):
        end = min(begin + batch_size, n_bootstrap)
        left_means[begin:end] = left[indices[begin:end]].mean(axis=1)
        right_means[begin:end] = right[indices[begin:end]].mean(axis=1)
    if metric == "pricing_loss":
        draws = np.sqrt(np.mean(left_means**2, axis=1)) - np.sqrt(
            np.mean(right_means**2, axis=1)
        )
    else:
        draws = np.sqrt(
            np.maximum(0.0, np.einsum("bi,ij,bj->b", left_means, w, left_means))
        ) - np.sqrt(
            np.maximum(0.0, np.einsum("bi,ij,bj->b", right_means, w, right_means))
        )
    errors = draws - estimate_decimal
    result["degenerate_zero_difference"] = bool(np.array_equal(left, right))
    result.update(
        {
            "ci_lower": float(estimate_decimal - np.quantile(errors, 1 - alpha / 2)),
            "ci_upper": float(estimate_decimal - np.quantile(errors, alpha / 2)),
            "lower_one_sided": float(estimate_decimal - np.quantile(errors, 1 - alpha)),
            "upper_one_sided": float(estimate_decimal - np.quantile(errors, alpha)),
            "bootstrap_draws": draws,
        }
    )
    if tolerance is not None:
        if tolerance <= 0:
            raise ValueError("Noninferiority margin must be positive")
        result["p_value_boundary_centered"] = float(
            (1 + np.sum(errors <= estimate_decimal - tolerance)) / (n_bootstrap + 1)
        )
        result["margin_monthly_decimal"] = float(tolerance)
        result["noninferior"] = bool(
            float(estimate_decimal - np.quantile(errors, alpha)) < tolerance
        )
    if _return_mean_draws:
        result["_left_mean_draws"] = left_means
        result["_right_mean_draws"] = right_means
    return result


def monte_carlo_rate(successes: int, trials: int, alpha: float = 0.05) -> dict[str, float | int]:
    """Monte Carlo standard error and Wilson uncertainty for a rejection/coverage rate."""
    if not 0 <= successes <= trials or trials <= 0:
        raise ValueError("Require 0 <= successes <= trials and positive trials")
    p = successes / trials
    z = stats.norm.ppf(1 - alpha / 2)
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z / denominator * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2))
    return {
        "successes": successes,
        "trials": trials,
        "rate": p,
        "mcse": float(np.sqrt(p * (1 - p) / trials)),
        "wilson_lower": float(center - radius),
        "wilson_upper": float(center + radius),
    }


FULL_PIPELINE_STAGES = frozenset(
    {
        "operators",
        "news",
        "scale",
        "gradients",
        "directions",
        "dimension_selection",
        "betas",
        "risk_prices",
        "sdf",
        "complements",
        "evaluation",
    }
)


@dataclass(frozen=True)
class BootstrapProtocol:
    """Structured record or service object for the BootstrapProtocol stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    n_replicates: int = 500
    seed: int = 42
    method: str = "fitted_model_joint_innovations"
    calibration_status: str = "uncalibrated_no_coverage_claim"
    max_fail_fraction: float = 0.05
    max_memory_gib: float | None = None
    wall_time_minutes: float | None = None
    workers: int = 1
    blas_threads: int = 1
    min_free_disk_gib: float | None = None
    artifact_retention: str = "checkpoint"
    replicate_start: int = 0


def _json_safe(value: Any) -> Any:
    """Implement the `_json_safe` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_json_safe(v) for v in value]
    return value


def atomic_json(path: Path, value: Any) -> None:
    """Implement the `atomic_json` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    replace_file_with_retry(temporary, path)


def replicate_rng(seed: int, replicate_id: int, stream: int = 0) -> np.random.Generator:
    """An id-addressable SeedSequence; scheduling/resume cannot change a draw."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream, replicate_id)))


@dataclass(frozen=True)
class DailyMonthlyBundle:
    """Joint bottom-level observations, with common consecutive month labels."""

    daily_returns: NDArray[np.float64]
    daily_month: NDArray[np.int64]
    donor_gross: NDArray[np.float64]
    test_gross: NDArray[np.float64]
    baseline_factors: NDArray[np.float64]


@dataclass
class JointInnovationSampler:
    """Fitted fixed-time-position VAR / conditional monthly log-return sampler.

    This is a feasible model-dependent sensitivity, with conditional volatility
    paths held fixed. Its pooling assumption is standardized innovation local
    stationarity. It does not reproduce arbitrary latent TVP state uncertainty;
    calibration under S0--S7, block-length sensitivity, and model diagnostics
    are required. Cross-sectional and daily/monthly residual pairing is kept.
    """

    bundle: DailyMonthlyBundle
    operators: NDArray[np.float64]
    daily_intercept: NDArray[np.float64]
    standardized_daily: list[NDArray[np.float64]]
    volatility: NDArray[np.float64]
    monthly_coefficients: NDArray[np.float64]
    monthly_residuals: NDArray[np.float64]
    monthly_initial: NDArray[np.float64]
    block_length: int
    monthly_ar_clipped: int = 0

    def __call__(self, rng: np.random.Generator) -> DailyMonthlyBundle:
        """Run one addressable replicate using the stored configuration.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        original = self.bundle
        months = len(original.donor_gross)
        sources = moving_block_indices(months, self.block_length, rng)
        daily = np.empty_like(original.daily_returns)
        monthly = np.empty_like(self.monthly_residuals)
        previous_day = original.daily_returns[0].copy()
        previous_month = self.monthly_initial.copy()
        for month, source in enumerate(sources):
            positions = np.flatnonzero(original.daily_month == month)
            pool = self.standardized_daily[source]
            innovations = pool[np.arange(len(positions)) % len(pool)] * self.volatility[month]
            for position, innovation in zip(positions, innovations, strict=True):
                previous_day = (
                    (
                        self.daily_intercept[month]
                        if self.daily_intercept.ndim == 2
                        else self.daily_intercept
                    )
                    + self.operators[month] @ previous_day
                    + innovation
                )
                daily[position] = previous_day
            common = innovations.mean(axis=0)
            design = np.r_[1.0, common]
            conditional = design @ self.monthly_coefficients[:-1]
            previous_month = (
                conditional
                + self.monthly_coefficients[-1] * previous_month
                + self.monthly_residuals[source]
            )
            monthly[month] = previous_month
        n_donor, n_test = original.donor_gross.shape[1], original.test_gross.shape[1]
        return DailyMonthlyBundle(
            daily,
            original.daily_month.copy(),
            np.exp(monthly[:, :n_donor]),
            np.exp(monthly[:, n_donor : n_donor + n_test]),
            monthly[:, n_donor + n_test :],
        )

def fit_joint_innovation_sampler(
    bundle: DailyMonthlyBundle,
    *,
    daily_operators: ArrayLike | None = None,
    daily_intercepts: ArrayLike | None = None,
    ridge: float = 0.01,
    block_length: int = 6,
    monthly_ar_cap: float = 0.95,
) -> JointInnovationSampler:
    """Fit paired innovations; actual time positions / fitted TVP path stay fixed.

    Supply fitted monthly TVP operators for that branch. The default uses a
    static ridge VAR, an explicitly restricted bootstrap model. Monthly logs
    use realized common daily innovations plus asset-specific AR(1). All
    donor/test assets are simulated jointly, while estimation in the pipeline
    must continue to enforce the original donor-only training split.
    """
    daily = _matrix(bundle.daily_returns)
    donor, test = _matrix(bundle.donor_gross), _matrix(bundle.test_gross)
    factors = _matrix(bundle.baseline_factors)
    labels = np.asarray(bundle.daily_month, dtype=int)
    months, n_industries = len(donor), daily.shape[1]
    if len(test) != months or len(factors) != months or labels.shape != (len(daily),):
        raise ValueError("Joint daily/monthly bundle is misaligned")
    if set(labels.tolist()) != set(range(months)) or np.any(np.diff(labels) < 0):
        raise ValueError("daily_month must cover consecutive, ordered month ids")
    if np.any(donor <= 0) or np.any(test <= 0) or ridge <= 0:
        raise ValueError("Positive gross returns and positive ridge are required")
    if not 0 < monthly_ar_cap < 1:
        raise ValueError("A prespecified monthly AR cap in (0,1) is required")
    design = np.column_stack([np.ones(len(daily) - 1), daily[:-1]])
    penalty = np.diag(np.r_[0.0, np.repeat(ridge * len(design), n_industries)])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ daily[1:])
    intercept = coefficients[0]
    if daily_operators is None:
        operators = np.repeat(coefficients[1:].T[None], months, axis=0)
    else:
        operators = np.asarray(daily_operators, float)
        if (
            operators.shape != (months, n_industries, n_industries)
            or not np.isfinite(operators).all()
        ):
            raise ValueError("TVP operators must be finite (months, N, N)")
    if np.max(np.linalg.norm(operators, ord=2, axis=(1, 2))) >= 1:
        raise ValueError(
            "Fitted bootstrap VAR is unstable; register a stable model before simulation"
        )
    if daily_intercepts is not None:
        intercept = np.asarray(daily_intercepts, float)
        if intercept.shape != (months, n_industries) or not np.isfinite(intercept).all():
            raise ValueError("TVP intercept path must be finite and month aligned")
    residuals = np.zeros_like(daily)
    residuals[1:] = (
        daily[1:]
        - (intercept[labels[1:]] if intercept.ndim == 2 else intercept)
        - np.einsum("tij,tj->ti", operators[labels[1:]], daily[:-1])
    )
    global_scale = np.sqrt(np.mean(residuals[1:] ** 2, axis=0))
    if np.any(global_scale <= 0):
        raise ValueError("Degenerate daily innovation covariance")
    pools, volatility, common = [], [], []
    for month in range(months):
        block = residuals[labels == month]
        scale = np.maximum(np.sqrt(np.mean(block**2, axis=0)), 0.2 * global_scale)
        pools.append(block / scale)
        volatility.append(scale)
        common.append(block.mean(axis=0))
    monthly = np.column_stack([np.log(donor), np.log(test), factors])
    lagged = np.vstack([monthly[0], monthly[:-1]])
    common_design = np.column_stack([np.ones(months), np.array(common)])
    fitted = np.empty((common_design.shape[1] + 1, monthly.shape[1]))
    monthly_residuals = np.empty_like(monthly)
    ar_clipped = 0
    for asset in range(monthly.shape[1]):
        x = np.column_stack([common_design, lagged[:, asset]])
        penalty_month = np.diag(np.r_[0.0, np.repeat(ridge * months, x.shape[1] - 1)])
        coefficient = np.linalg.solve(x.T @ x + penalty_month, x.T @ monthly[:, asset])
        if abs(coefficient[-1]) > monthly_ar_cap:
            ar_clipped += 1
            coefficient[-1] = np.clip(coefficient[-1], -monthly_ar_cap, monthly_ar_cap)
            common_penalty = np.diag(
                np.r_[0.0, np.repeat(ridge * months, common_design.shape[1] - 1)]
            )
            coefficient[:-1] = np.linalg.solve(
                common_design.T @ common_design + common_penalty,
                common_design.T @ (monthly[:, asset] - coefficient[-1] * lagged[:, asset]),
            )
        fitted[:, asset] = coefficient
        monthly_residuals[:, asset] = monthly[:, asset] - x @ coefficient
    monthly_residuals -= monthly_residuals.mean(axis=0)
    moving_block_indices(months, block_length, np.random.default_rng(42))
    return JointInnovationSampler(
        bundle,
        operators,
        intercept,
        pools,
        np.array(volatility),
        fitted,
        monthly_residuals,
        monthly[0],
        block_length,
        ar_clipped,
    )


_bootstrap_worker_state = None


def _initialize_bootstrap_worker(sampler, pipeline, protocol):
    """Implement the `_initialize_bootstrap_worker` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param sampler: Input argument used by this operation.
    :param pipeline: Input argument used by this operation.
    :param protocol: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    global _bootstrap_worker_state
    faulthandler.enable(all_threads=True)
    _bootstrap_worker_state = (sampler, pipeline, protocol)


def _bootstrap_worker(replicate):
    """Implement the `_bootstrap_worker` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param replicate: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return _bootstrap_replicate(replicate, *_bootstrap_worker_state)


def _bootstrap_replicate(replicate, sampler, pipeline, protocol):
    """Implement the `_bootstrap_replicate` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param replicate: Input argument used by this operation.
    :param sampler: Input argument used by this operation.
    :param pipeline: Input argument used by this operation.
    :param protocol: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=protocol.blas_threads):
            data = sampler(replicate_rng(protocol.seed, replicate, stream=1))
            pipeline_rng = replicate_rng(protocol.seed, replicate, stream=2)
            if hasattr(pipeline, "run_replicate"):
                result = dict(pipeline.run_replicate(data, pipeline_rng, replicate))
            else:
                result = dict(pipeline(data, pipeline_rng))
        stages = frozenset(result.get("reestimated_stages", []))
        if not FULL_PIPELINE_STAGES.issubset(stages):
            raise ValueError(
                f"Incomplete bootstrap stages: {sorted(FULL_PIPELINE_STAGES - stages)}"
            )
        record = {
            "replicate": replicate,
            "status": "ok",
            "randomness": {
                "seed": protocol.seed,
                "replicate": replicate,
                "sampler_stream": 1,
                "pipeline_stream": 2,
            },
            "result": result,
        }
    except Exception as error:  # noqa: BLE001 -- retain unsuccessful statistical replicas
        record = {
            "replicate": replicate,
            "status": "failed",
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
    record["seconds"] = time.perf_counter() - started
    return record


def full_pipeline_bootstrap(
    sampler: Callable[[np.random.Generator], Any],
    pipeline: Callable[[Any, np.random.Generator], Mapping[str, Any]],
    output_dir: str | Path,
    protocol: BootstrapProtocol | None = None,
    *,
    registered_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream complete model-bootstrap replicas in a bounded process pool.

    Daily/monthly observations retain fixed chronological positions inside each
    replicate. Only independent replicas run concurrently. Sampler/pipeline must
    be picklable for workers > 1; serial calls also support local callbacks.
    Replica-addressed random streams and parent-only checkpoint writes make
    results independent of worker count and completion order. A resource stop
    is cooperative: finish current fits and resume missing replicas later.
    """
    with output_lock(output_dir):
        return _full_pipeline_bootstrap(sampler, pipeline, output_dir, protocol, registered_context)


def _full_pipeline_bootstrap(sampler, pipeline, output_dir, protocol, registered_context):
    """Implement the `_full_pipeline_bootstrap` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param sampler: Input argument used by this operation.
    :param pipeline: Input argument used by this operation.
    :param output_dir: Input argument used by this operation.
    :param protocol: Input argument used by this operation.
    :param registered_context: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    protocol = BootstrapProtocol() if protocol is None else protocol
    if protocol.n_replicates < 1 or not 0 <= protocol.max_fail_fraction <= 1:
        raise ValueError("Invalid bootstrap replicate/failure protocol")
    if protocol.method not in {"fitted_model_joint_innovations", "fixed_position_dependent_wild"}:
        raise ValueError("Full pipeline requires model innovation or fixed-position wild sampler")
    if not isinstance(sampler, JointInnovationSampler) and not registered_context:
        raise ValueError("Custom sampler requires registered_context describing its data and model")
    if protocol.artifact_retention not in {"checkpoint", "compact", "full"}:
        raise ValueError("artifact_retention must be checkpoint, compact, or full")
    if not isinstance(protocol.replicate_start, int) or protocol.replicate_start < 0:
        raise ValueError("replicate_start must be a nonnegative integer")
    resources = {
        "workers": protocol.workers,
        "blas_threads": protocol.blas_threads,
        "memory_limit_gib": protocol.max_memory_gib,
        "wall_time_minutes": protocol.wall_time_minutes,
        "min_free_disk_gib": protocol.min_free_disk_gib,
        "artifact_retention": protocol.artifact_retention,
    }
    validate_resources(resources)
    check_free_disk(output_dir, protocol.min_free_disk_gib)
    if protocol.workers > 1:
        try:
            pickle.dumps((sampler, pipeline))
        except (AttributeError, TypeError, pickle.PicklingError) as error:
            raise TypeError(
                "Parallel bootstrap requires picklable top-level samplers and pipelines"
            ) from error

    def callback_identity(callback: Any) -> dict[str, str]:
        """Implement the `callback_identity` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param callback: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        target = callback if hasattr(callback, "__qualname__") else type(callback)
        return {"name": f"{target.__module__}.{target.__qualname__}"}

    statistical_protocol = asdict(protocol)
    for runtime_key in (
        "n_replicates",
        "max_memory_gib",
        "wall_time_minutes",
        "workers",
        "blas_threads",
        "min_free_disk_gib",
        "artifact_retention",
    ):
        statistical_protocol.pop(runtime_key)
    destination = Path(output_dir)
    resume_keys = ("data", "input", "sha256", "hash", "digest", "seed")
    resume_context = {
        key: value
        for key, value in dict(registered_context or {}).items()
        if any(token in key.lower() for token in resume_keys)
    }
    manifest = {
        "protocol": statistical_protocol,
        "required_stages": sorted(FULL_PIPELINE_STAGES),
        "pipeline": callback_identity(pipeline),
        "sampler": callback_identity(sampler),
        "registered_context": resume_context,
    }
    manifest_path = destination / "bootstrap_manifest.json"
    if manifest_path.exists():
        saved_manifest = json.loads(manifest_path.read_text())
        saved_context = saved_manifest.get("registered_context", {})
        expected_context = manifest.get("registered_context", {})
        if saved_context != expected_context:
            raise ValueError("Resume data inputs changed")
        if saved_manifest.get("protocol", {}).get("seed") != protocol.seed:
            raise ValueError("Resume random seed changed")
    atomic_json(manifest_path, manifest)
    atomic_json(destination / "bootstrap_runtime.json", {"resources": resources})

    def checkpoint_complete(path):
        """Implement the `checkpoint_complete` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param path: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        if not path.is_file():
            return False
        try:
            return json.loads(path.read_text()).get("status") == "ok"
        except (OSError, ValueError, TypeError):
            return False

    if hasattr(pipeline, "finalize_replicate"):
        for replicate in range(
            protocol.replicate_start, protocol.replicate_start + protocol.n_replicates
        ):
            path = destination / f"bootstrap_{replicate:05d}.json"
            if checkpoint_complete(path):
                record = json.loads(path.read_text())
                pipeline.finalize_replicate(record)
    tasks = deque(
        replicate
        for replicate in range(
            protocol.replicate_start, protocol.replicate_start + protocol.n_replicates
        )
        if not checkpoint_complete(destination / f"bootstrap_{replicate:05d}.json")
    )
    started, process, peak_gib, stopped_reason = time.perf_counter(), current_process(), 0.0, None
    pool_restarts = 0
    consecutive_pool_restarts_without_progress = 0
    last_broken_pool_tasks: list[int] = []
    worker_exitcodes: list[dict[str, Any]] = []

    def capture_worker_exitcodes(executor):
        """Implement the `capture_worker_exitcodes` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param executor: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        processes = getattr(executor, "_processes", None) or {}
        snapshot = [
            {"pid": process.pid, "exitcode": process.exitcode}
            for process in processes.values()
        ]
        if snapshot:
            worker_exitcodes.append(
                {"pool_restart": pool_restarts + 1, "processes": snapshot}
            )

    def budget_ok():
        """Implement the `budget_ok` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        nonlocal peak_gib, stopped_reason
        peak_gib = max(peak_gib, process_tree_rss_gib(process))
        if protocol.max_memory_gib is not None and peak_gib > protocol.max_memory_gib:
            stopped_reason = "cooperative_rss_budget_reached"
        elif (
            protocol.wall_time_minutes is not None
            and time.perf_counter() - started > 60 * protocol.wall_time_minutes
        ):
            stopped_reason = "cooperative_wall_budget_reached"
        try:
            check_free_disk(destination, protocol.min_free_disk_gib)
        except OSError:
            stopped_reason = "cooperative_disk_budget_reached"
        return stopped_reason is None

    def save(record):
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param record: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        atomic_json(destination / f"bootstrap_{record['replicate']:05d}.json", record)
        if record["status"] == "ok" and hasattr(pipeline, "finalize_replicate"):
            pipeline.finalize_replicate(record)

    if protocol.workers == 1:
        for replicate in tasks:
            if not budget_ok():
                break
            save(_bootstrap_replicate(replicate, sampler, pipeline, protocol))
    elif budget_ok():
        # Native numerical libraries can terminate a worker without returning
        # a Python exception. Requeue every affected deterministic address and
        # rebuild the pool instead of submitting work to a broken executor.
        max_consecutive_pool_restarts_without_progress = 8
        spawn_context = get_context("spawn")
        while tasks and budget_ok():
            pool_broken = False
            records_saved_this_pool = 0
            with ProcessPoolExecutor(
                max_workers=protocol.workers,
                mp_context=spawn_context,
                max_tasks_per_child=4,
                initializer=_initialize_bootstrap_worker,
                initargs=(sampler, pipeline, protocol),
            ) as executor:
                active = {}
                while tasks and len(active) < protocol.workers:
                    replicate = tasks.popleft()
                    active[executor.submit(_bootstrap_worker, replicate)] = replicate
                while active and not pool_broken:
                    completed, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)
                    budget_ok()
                    for future in completed:
                        replicate = active.pop(future)
                        try:
                            record = future.result()
                        except BrokenProcessPool:
                            capture_worker_exitcodes(executor)
                            retry = [replicate, *active.values()]
                            last_broken_pool_tasks = retry
                            for pending_future in active:
                                pending_future.cancel()
                            active.clear()
                            tasks.extendleft(reversed(retry))
                            pool_broken = True
                            break
                        except Exception as error:  # noqa: BLE001 -- preserve failed fit
                            record = {
                                "replicate": replicate,
                                "status": "failed_worker",
                                "error": repr(error),
                                "traceback": traceback.format_exc(),
                            }
                        save(record)
                        records_saved_this_pool += 1
                        if tasks and budget_ok():
                            next_replicate = tasks.popleft()
                            try:
                                active[
                                    executor.submit(_bootstrap_worker, next_replicate)
                                ] = next_replicate
                            except BrokenProcessPool:
                                capture_worker_exitcodes(executor)
                                tasks.appendleft(next_replicate)
                                last_broken_pool_tasks = [next_replicate, *active.values()]
                                tasks.extendleft(reversed(active.values()))
                                for pending_future in active:
                                    pending_future.cancel()
                                active.clear()
                                pool_broken = True
                                break
            if pool_broken:
                pool_restarts += 1
                if records_saved_this_pool:
                    consecutive_pool_restarts_without_progress = 0
                else:
                    consecutive_pool_restarts_without_progress += 1
                if (
                    consecutive_pool_restarts_without_progress
                    > max_consecutive_pool_restarts_without_progress
                ):
                    stopped_reason = "worker_pool_restart_limit_reached"
                    break
    budget_ok()
    first = protocol.replicate_start
    last = first + protocol.n_replicates
    records = []
    for path in sorted(destination.glob("bootstrap_*.json")):
        suffix = path.stem.removeprefix("bootstrap_")
        if suffix.isdigit() and first <= int(suffix) < last:
            records.append(json.loads(path.read_text()))
    failed = sum(record["status"] != "ok" for record in records)
    successful = len(records) - failed
    remaining = protocol.n_replicates - successful
    summary = {
        "n_replicates": len(records),
        "n_requested": protocol.n_replicates,
        "n_remaining": remaining,
        "n_failed": failed,
        "status": stopped_reason
        if stopped_reason is not None
        else "failure_gate_failed"
        if failed / max(1, len(records)) > protocol.max_fail_fraction
        else "incomplete_retryable"
        if remaining
        else "completed_requires_simulation_calibration",
        "scope": protocol.method,
        "calibration_status": protocol.calibration_status,
        "checkpoint_peak_rss_gib": peak_gib,
        "checkpoint_peak_parent_plus_worker_rss_gib": peak_gib,
        "seconds_this_invocation": time.perf_counter() - started,
        "worker_pool_restarts": pool_restarts,
        "consecutive_pool_restarts_without_progress": (
            consecutive_pool_restarts_without_progress
        ),
        "last_broken_pool_tasks": last_broken_pool_tasks,
        "worker_exitcodes": worker_exitcodes,
    }
    atomic_json(destination / "bootstrap_summary.json", summary)
    return summary


def paired_joint_mean_inference(
    left_residuals,
    right_residuals,
    *,
    dates=None,
    tolerance=None,
    block_length=12,
    n_bootstrap=4999,
    seed=42,
    alpha=0.05,
    metric="pricing_loss",
    weight=None,
    allow_noncontiguous=False,
):
    """Conservative norm-difference bounds from simultaneous mean confidence balls.

    Bootstraps the smooth joint mean, then bounds its two norms by the triangle
    inequality. This avoids differentiating a norm at zero. As with the ordinary
    block method, validity still requires dependence and coverage calibration;
    no finite-sample distribution-free guarantee is claimed.
    """
    result = paired_pricing_basic_inference(
        left_residuals,
        right_residuals,
        dates=dates,
        tolerance=tolerance,
        block_length=block_length,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        metric=metric,
        weight=weight,
        allow_noncontiguous=allow_noncontiguous,
        _return_mean_draws=True,
    )
    result["interval_method"] = (
        "gapped_sequence_joint_mean_norm_bounds_Bonferroni_sensitivity"
        if result.get("calendar_contiguous") is False and allow_noncontiguous
        else "joint_mean_norm_bounds_Bonferroni"
    )
    if result["interval_status"] != "available":
        return result
    left, right = _matrix(left_residuals), _matrix(right_residuals)
    if np.array_equal(left, right):
        result["p_value_boundary_centered"] = None
        return result
    if metric == "pricing_loss":
        root = np.eye(left.shape[1]) / np.sqrt(left.shape[1])
    else:
        eig, vec = np.linalg.eigh(np.asarray(weight, float))
        root = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
    means = [left.mean(0), right.mean(0)]
    mean_draws = [result.pop("_left_mean_draws"), result.pop("_right_mean_draws")]
    radii = np.column_stack(
        [np.linalg.norm((draws - mean) @ root, axis=1) for draws, mean in zip(mean_draws, means)]
    )
    radius = np.quantile(radii, 1 - alpha / 2, axis=0)
    norms = np.array([np.linalg.norm(v @ root) for v in means])
    lower = max(0, norms[0] - radius[0]) - (norms[1] + radius[1])
    upper = norms[0] + radius[0] - max(0, norms[1] - radius[1])
    result.update(
        ci_lower=float(lower),
        ci_upper=float(upper),
        lower_one_sided=float(lower),
        upper_one_sided=float(upper),
        p_value_boundary_centered=None,
        joint_mean_radii=radius,
        mean_ball_draws=radii,
        noninferior=bool(tolerance is not None and upper < tolerance),
    )
    return result


def simultaneous_alpha_blocks(
    returns,
    benchmark,
    *,
    dates,
    tolerance=0.001,
    block_length=12,
    n_bootstrap=4999,
    seed=42,
    minimum_months=24,
    allow_noncontiguous=False,
):
    """Conditional simultaneous alpha bounds for the full frozen finite menu.

    Resampling is paired across every direction and the common benchmark.
    Budget feasibility and generated-portfolio calibration are separate gates.
    """
    y, f = np.asarray(returns, float), np.asarray(benchmark, float)
    if y.ndim != 2 or f.ndim != 2 or not np.isfinite(y).all() or not np.isfinite(f).all():
        raise ValueError("Two finite time-by-variable alpha panels required")
    index = pd.PeriodIndex(dates, freq="M")
    if len(y) != len(f) or len(index) != len(y) or index.has_duplicates:
        raise ValueError("Alpha paths and their unique calendar must align")
    result = dict(
        status="unavailable_calendar_or_history",
        inference_scope="conditional_on_saved_mimicking_returns",
        calibration_status="uncalibrated",
        formal_equivalence=False,
        tolerance_monthly_decimal=tolerance,
    )
    contiguous = bool(np.all(np.diff(index.asi8) == 1))
    if len(y) < max(minimum_months, 2 * block_length) or (
        not contiguous and not allow_noncontiguous
    ):
        return result
    if not contiguous and allow_noncontiguous:
        result.update(
            inference_scope="sensitivity_on_observed_mimicking_return_sequence",
            calibration_status="uncalibrated_gapped_sequence_sensitivity",
        )
    design = np.column_stack([np.ones(len(f)), f])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        result["status"] = "unavailable_rank_deficient_benchmark"
        return result
    estimate = np.linalg.lstsq(design, y, rcond=None)[0][0]
    rng = np.random.default_rng(seed)
    # Preserve the exact registered RNG call order, then solve the independent
    # OLS systems in bounded batches.  The statistic and every resampled row are
    # unchanged; only Python-level repetition is removed.
    indices = np.vstack(
        [moving_block_indices(len(y), block_length, rng) for _ in range(n_bootstrap)]
    )
    draws = np.empty((n_bootstrap, y.shape[1]))
    bytes_per_draw = len(y) * (design.shape[1] + y.shape[1]) * np.dtype(float).itemsize
    batch_size = max(1, min(128, n_bootstrap, (64 * 2**20) // max(1, bytes_per_draw)))
    rcond = max(design.shape) * np.finfo(float).eps
    for first in range(0, n_bootstrap, batch_size):
        last = min(first + batch_size, n_bootstrap)
        x_batch = design[indices[first:last]]
        left, singular, right = np.linalg.svd(x_batch, full_matrices=False)
        threshold = singular[:, :1] * rcond
        if np.any(np.sum(singular > threshold, axis=1) < design.shape[1]):
            result["status"] = "unavailable_rank_deficient_replication"
            return result
        y_batch = y[indices[first:last]]
        transformed = left.swapaxes(-2, -1) @ y_batch
        coefficients = right.swapaxes(-2, -1) @ (transformed / singular[..., None])
        draws[first:last] = coefficients[:, 0]
    scale = draws.std(0, ddof=1)
    active = scale > 1e-14
    errors = draws - estimate
    max_stat = (
        np.max(np.abs(errors[:, active] / scale[active]), axis=1)
        if active.any()
        else np.zeros(n_bootstrap)
    )
    critical = float(np.quantile(max_stat, 0.95))
    lower, upper = estimate - critical * scale, estimate + critical * scale
    result.update(
        status="available_conditional_uncalibrated",
        estimate=estimate.tolist(),
        simultaneous_lower=lower.tolist(),
        simultaneous_upper=upper.tolist(),
        conditional_all_within_margin=bool(
            np.all(lower > -tolerance) and np.all(upper < tolerance)
        ),
        method=(
            "gapped_sequence_block_studentized_max_absolute_alpha_error_95pct_sensitivity"
            if not contiguous and allow_noncontiguous
            else "paired_time_block_studentized_max_absolute_alpha_error_95pct"
        ),
        draws=draws,
        critical=critical,
        n_months=len(y),
        n_directions=y.shape[1],
    )
    return result
