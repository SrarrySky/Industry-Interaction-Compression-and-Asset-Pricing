"""Sequential donor-only beta pricing and risk-free-anchored SDF evaluation.

Returns and factors use decimal monthly returns, labelled by *realized* month.
"state" is labelled by the origin month: q_t becomes an instrument for month
 t+1 inside this module. No fitted parameter uses the evaluation month's data.
Linear SDFs are empirical projections and can be negative; they are not CRRA
state prices. Generated-factor uncertainty must be handled outside this module
by rerunning the whole construction in the calibrated bootstrap.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PricingConfig:
    """Structured record or service object for the PricingConfig stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    beta_window: int = 60
    beta_min_obs: int = 48
    sdf_window: int = 120
    sdf_min_obs: int = 96
    beta_ridge: float = 0.001
    price_ridge: float = 0.001
    sdf_ridge: float = 0.001
    weight_shrinkage: float = 0.10
    conditional: bool = False
    price_intercept: bool = False
    fmb_intercept: bool = True
    complete_case_evaluation: bool = True
    evaluation_conditional: bool | None = None
    factor_penalty: list[list[float]] | None = None
    tune_price: bool = False
    tune_sdf: bool = False
    tuning_holdout: int = 24
    tuning_grid: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1)

    def __post_init__(self) -> None:
        """Validate the declared configuration before numerical work begins.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        for window, minimum in (
            (self.beta_window, self.beta_min_obs),
            (self.sdf_window, self.sdf_min_obs),
        ):
            if minimum < 3 or window < minimum:
                raise ValueError("Each window must be >= its minimum observations >= 3")
        if min(self.beta_ridge, self.price_ridge, self.sdf_ridge) < 0:
            raise ValueError("Ridge penalties must be nonnegative")
        if not 0 <= self.weight_shrinkage <= 1:
            raise ValueError("weight_shrinkage must lie in [0, 1]")
        if self.tuning_holdout < 12 or not self.tuning_grid or min(self.tuning_grid) <= 0:
            raise ValueError("Tuning requires >=12 past holdout months and positive penalties")


@dataclass(frozen=True)
class PricingSharedCache:
    """Read-only model-invariant inputs reused within one pipeline replica."""

    donor: pd.DataFrame
    test: pd.DataFrame
    riskfree: pd.Series
    lag_state: pd.Series | None
    index: pd.DatetimeIndex
    start: pd.Timestamp
    end: pd.Timestamp
    output_index: pd.DatetimeIndex
    instruments: pd.DataFrame
    test_payoffs: pd.DataFrame
    history_payoffs: pd.DataFrame
    evaluation_weight: pd.DataFrame
    evaluation_weight_status: str
    evaluation_conditional: bool
    sdf_min_obs: int
    weight_shrinkage: float


@dataclass
class PricingResult:
    """Structured record or service object for the PricingResult stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    predictions: pd.DataFrame
    pricing_errors: pd.DataFrame
    euler_moments: pd.DataFrame
    fmb_lambdas: pd.DataFrame
    donor_lambdas: pd.DataFrame
    sdf_values: pd.Series
    sdf_parameters: pd.DataFrame
    diagnostics: pd.DataFrame
    factor_means: pd.DataFrame
    beta_history: pd.DataFrame
    evaluation_weight: pd.DataFrame
    distance_components: pd.DataFrame
    summary: dict[str, Any]
    config: PricingConfig
    realized_returns: pd.DataFrame | None = None
    riskfree: pd.Series | None = None
    history_eligibility: pd.DataFrame | None = None
    donor_beta_history: pd.DataFrame | None = None

    def save(self, directory: str | Path) -> None:
        """Save each realized-period object, not only a fitted headline statistic."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in (
            "predictions",
            "realized_returns",
            "riskfree",
            "pricing_errors",
            "euler_moments",
            "fmb_lambdas",
            "donor_lambdas",
            "sdf_values",
            "sdf_parameters",
            "diagnostics",
            "factor_means",
            "beta_history",
            "evaluation_weight",
            "distance_components",
            "history_eligibility",
            "donor_beta_history",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            labels = list(value.index.names) if value.index.nlevels > 1 else "month"
            suffix = ".csv.gz" if name in {"beta_history", "donor_beta_history"} else ".csv"
            value.to_csv(directory / f"{name}{suffix}", index_label=labels)
        saved_config = asdict(self.config)
        penalty = saved_config.get("factor_penalty")
        if penalty is not None:
            matrix = np.asarray(penalty)
            saved_config["factor_penalty"] = {
                "storage": "regenerated_from_model_coordinate_contract",
                "shape": list(matrix.shape),
                "diagonal": bool(np.count_nonzero(matrix - np.diag(np.diag(matrix))) == 0),
            }
        payload = {"config": saved_config, "summary": self.summary}
        (directory / "pricing_summary.json").write_text(
            json.dumps(_json_finite(payload), indent=2, allow_nan=False), encoding="utf-8"
        )


def _json_finite(value: Any) -> Any:
    """Implement the `_json_finite` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if isinstance(value, dict):
        return {str(k): _json_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _design_diagnostics(
    design: np.ndarray,
    ridge: float,
    *,
    intercept: bool,
    prefix: str,
    penalty_metric: np.ndarray | None = None,
) -> dict[str, float | int | bool | None]:
    """Rank, column nullity, spectra and ridge effective degrees of freedom.

    The thin SVD only returns ``min(n, p)`` values; a finite condition number
    from that spectrum is therefore never interpreted as full column rank.  The
    diagnostic matrix is the *actual* fitted design, not a centred beta matrix.
    """
    values = np.asarray(design, dtype=float)
    if values.ndim != 2:
        values = values.reshape(len(values), -1)
    finite = np.isfinite(values).all(axis=1)
    x = values[finite]
    raw_x = x.copy()
    if intercept and len(x):
        x = np.column_stack([np.ones(len(x)), x])
    n, p = x.shape if x.size else (0, values.shape[1] + int(intercept))
    result: dict[str, float | int | bool | None] = {
        f"{prefix}_n_rows": int(n),
        f"{prefix}_n_columns": int(p),
        f"{prefix}_rank": 0,
        f"{prefix}_column_nullity": int(p),
        f"{prefix}_min_positive_singular": None,
        f"{prefix}_full_column_rank": False,
        f"{prefix}_condition_positive_spectrum": None,
        f"{prefix}_condition_full_column": None,
        f"{prefix}_effective_df": None,
    }
    if n == 0 or p == 0:
        return result
    singular = np.linalg.svd(x, compute_uv=False)
    threshold = max(n, p) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > threshold))
    result[f"{prefix}_rank"] = rank
    result[f"{prefix}_column_nullity"] = int(p - rank)
    if rank:
        smallest = float(singular[rank - 1])
        result[f"{prefix}_min_positive_singular"] = smallest
        result[f"{prefix}_condition_positive_spectrum"] = (
            float(singular[0] / smallest) if smallest > 0 else None
        )
        result[f"{prefix}_full_column_rank"] = bool(rank == p)
        if rank == p:
            result[f"{prefix}_condition_full_column"] = float(singular[0] / singular[-1])
    if ridge > 0:
        centered = raw_x - raw_x.mean(axis=0) if intercept else raw_x
        if penalty_metric is None:
            scale = np.maximum(np.sqrt(np.mean(centered**2, axis=0)), 1e-12)
            standardized = centered / scale
        else:
            p_metric = np.asarray(penalty_metric)
            diagonal = np.diag(p_metric)
            if np.count_nonzero(p_metric - np.diag(diagonal)) == 0:
                standardized = centered / np.sqrt(diagonal)
            else:
                standardized = np.linalg.solve(np.linalg.cholesky(p_metric), centered.T).T
        z_singular = np.linalg.svd(standardized, compute_uv=False)
        effective = float(np.sum(z_singular**2 / (z_singular**2 + n * ridge)))
        result[f"{prefix}_effective_df"] = effective + (1.0 if intercept else 0.0)
    elif rank:
        result[f"{prefix}_effective_df"] = float(rank)
    return result


def _moment_map_diagnostics(
    weight: np.ndarray, moments: np.ndarray, prefix: str = "sdf_moment"
) -> dict[str, float | int | bool | None]:
    """Rank of the actual weighted donor moment map, not the raw donation count."""
    values = np.asarray(moments, dtype=float)
    w = np.asarray(weight, dtype=float)
    n_rows, n_columns = values.shape
    eigenvalues, vectors = np.linalg.eigh((w + w.T) / 2)
    root = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    weighted = root @ values
    singular = np.linalg.svd(weighted, compute_uv=False)
    threshold = max(weighted.shape) * np.finfo(float).eps * singular[0] if len(singular) else 0.0
    rank = int(np.sum(singular > threshold)) if len(singular) else 0
    return {
        f"{prefix}_n_rows": int(n_rows),
        f"{prefix}_n_columns": int(n_columns),
        f"{prefix}_rank": rank,
        f"{prefix}_column_nullity": int(n_columns - rank),
        f"{prefix}_min_positive_singular": (float(singular[rank - 1]) if rank else None),
        f"{prefix}_full_column_rank": bool(rank == n_columns),
        f"{prefix}_condition_positive_spectrum": (
            float(singular[0] / singular[rank - 1]) if rank and singular[rank - 1] > 0 else None
        ),
    }


def _constraint_residual(
    moments: np.ndarray,
    weight: np.ndarray,
    constraints: np.ndarray,
    solution: np.ndarray,
    ridge: float,
    penalty_metric: np.ndarray | None = None,
) -> tuple[float, float]:
    """Constraint-null-space stationarity residual and the fitting objective.

    Only matrix-vector products are used, so a 2,401-coordinate design never
    materialises a ``p x p`` Hessian.
    """
    values = np.asarray(moments, float)
    w = np.asarray(weight, float)
    c = np.asarray(constraints, float)
    theta = np.asarray(solution, float)
    penalty = np.ones(len(theta))
    penalty[0] = 0.0
    penalized = penalty * theta if penalty_metric is None else penalty_metric @ theta
    hessian_action = values.T @ (w @ (values @ theta)) + ridge * penalized
    gradient = 2 * hessian_action
    objective = float(theta @ hessian_action)
    if len(c):
        gram = c @ c.T
        projected = c.T @ np.linalg.lstsq(gram, c @ gradient, rcond=1e-12)[0]
        residual = gradient - projected
    else:
        residual = gradient
    scale = max(float(np.linalg.norm(gradient)), 1e-18)
    return float(np.linalg.norm(residual) / scale), objective


def _tail_statistics(values: pd.Series) -> dict[str, float | None]:
    """Implement the `_tail_statistics` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = values.dropna().to_numpy(float)
    if not len(x):
        return {
            "mean": None,
            "std": None,
            "negative_share": None,
            "q05": None,
            "q50": None,
            "q95": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "negative_share": float(np.mean(x < 0)),
        "q05": float(np.quantile(x, 0.05)),
        "q50": float(np.quantile(x, 0.5)),
        "q95": float(np.quantile(x, 0.95)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
    }


def monthly_frame(value: pd.DataFrame | pd.Series, name: str) -> pd.DataFrame | pd.Series:
    """Canonicalize month labels; reject duplicates rather than average silently."""
    result = value.copy()
    if not isinstance(result.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        raise TypeError(f"{name} must have a DatetimeIndex or monthly PeriodIndex")
    if isinstance(result.index, pd.PeriodIndex):
        periods = result.index.asfreq("M")
    else:
        if result.index.tz is not None:
            raise ValueError(f"{name}: use timezone-naive monthly labels")
        periods = result.index.to_period("M")
    result.index = periods.to_timestamp("M")
    if result.index.has_duplicates:
        raise ValueError(f"{name} contains more than one observation per month")
    if isinstance(result, pd.DataFrame) and result.columns.has_duplicates:
        raise ValueError(f"{name} has duplicate asset/factor names")
    result = result.sort_index().astype(float)
    if np.isinf(result.to_numpy()).any():
        raise ValueError(f"{name} contains infinite observations")
    return result


def pricing_loss(errors: pd.DataFrame | np.ndarray, require_complete: bool = True) -> float:
    """Eq. (33): cross-sectional RMS of *time-averaged* residuals, bps/month."""
    x = np.asarray(errors, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("errors must be a time x asset matrix")
    if require_complete:
        x = x[np.isfinite(x).all(axis=1)]
    if len(x) == 0 or not np.isfinite(x).any(axis=0).all():
        return float("nan")
    means = np.nanmean(x, axis=0)
    return float(10_000 * np.sqrt(np.mean(means**2)))


def realized_forecast_rmse(errors: pd.DataFrame | np.ndarray) -> float:
    """Auxiliary realized-return RMSE; includes realized return noise."""
    x = np.asarray(errors, dtype=float)
    valid = x[np.isfinite(x)]
    return float(10_000 * np.sqrt(np.mean(valid**2))) if len(valid) else float("nan")


def shrink_second_moment(
    x: np.ndarray, shrinkage: float = 0.10, centered: bool = False, eigen_floor: float = 1e-8
) -> np.ndarray:
    """Past-only diagonal-shrunk covariance or noncentered payoff second moment.

    Standardizing before regularization makes the floor relative to each payoff
    scale. Noncentered moments, not excess-return covariance, define Euler/HJ
    evaluation weights. This regularized statistic is an Euler/HJ *type* distance.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Moment inputs must be a finite nonempty 2D matrix")
    if not 0 <= shrinkage <= 1 or eigen_floor <= 0:
        raise ValueError("Invalid moment regularization")
    if centered:
        x = x - x.mean(axis=0)
    second = x.T @ x / len(x)
    scale = np.sqrt(np.maximum(np.diag(second), 1e-14))
    corr = second / np.outer(scale, scale)
    corr = (1 - shrinkage) * corr + shrinkage * np.eye(x.shape[1])
    corr += eigen_floor * np.eye(x.shape[1])
    return corr * np.outer(scale, scale)


def euler_weight(payoffs: np.ndarray, shrinkage: float = 0.10) -> np.ndarray:
    """Implement the `euler_weight` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param payoffs: Input argument used by this operation.
    :param shrinkage: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    second = shrink_second_moment(payoffs, shrinkage, centered=False)
    # This is a symmetric positive-definite second moment.  Asking pinv to use
    # its Hermitian path avoids scale-dependent left/right round-off (visible
    # for E7), and the final average makes the saved common W0 exactly
    # symmetric for downstream Euler-distance validation.
    weight = np.linalg.pinv(second, rcond=1e-12, hermitian=True)
    return (weight + weight.T) / 2


def _ridge_regression(
    x: np.ndarray, y: np.ndarray, ridge: float, intercept: bool = True
) -> tuple[np.ndarray, float]:
    """Scale-aware least squares; penalty excludes the optional intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Incompatible regression dimensions")
    slope, alpha = _ridge_regression_columns(x, y[:, None], ridge, intercept)
    return slope[:, 0], float(alpha[0])


def _ridge_regression_columns(
    x: np.ndarray, y: np.ndarray, ridge: float, intercept: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Solve several responses sharing exactly the same historical design."""
    x_mean = x.mean(axis=0) if intercept else np.zeros(x.shape[1])
    y_mean = y.mean(axis=0) if intercept else np.zeros(y.shape[1])
    scale = np.sqrt(np.mean((x - x_mean) ** 2, axis=0))
    scale = np.maximum(scale, 1e-12)
    z = (x - x_mean) / scale
    if ridge > 0 and z.shape[1] > len(z):
        dual = np.linalg.solve(z @ z.T / len(z) + ridge * np.eye(len(z)), y - y_mean)
        slope = (z.T @ dual / len(z)) / scale[:, None]
    else:
        gram = z.T @ z / len(z) + ridge * np.eye(z.shape[1])
        rhs = z.T @ (y - y_mean) / len(z)
        coefficient = (
            np.linalg.solve(gram, rhs) if ridge > 0 else np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]
        )
        slope = coefficient / scale[:, None]
    alpha = y_mean - x_mean @ slope if intercept else np.zeros(y.shape[1])
    return slope, alpha


def estimate_betas(
    returns: pd.DataFrame,
    factors: pd.DataFrame,
    min_obs: int = 48,
    ridge: float = 0.001,
    penalty: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Fit independently per asset using valid historical observations only."""
    factors = factors.reindex(returns.index)
    f = factors.to_numpy(float)
    good_f = np.isfinite(f).all(axis=1)
    beta = np.full((returns.shape[1], factors.shape[1]), np.nan)
    alpha = np.full(returns.shape[1], np.nan)
    counts = np.zeros(returns.shape[1], dtype=int)
    responses = returns.to_numpy(float)
    groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    for j in range(returns.shape[1]):
        valid = good_f & np.isfinite(responses[:, j])
        counts[j] = int(valid.sum())
        if counts[j] < max(min_obs, 3 if ridge > 0 else factors.shape[1] + 2):
            continue
        key = valid.tobytes()
        if key not in groups:
            groups[key] = (valid, [])
        groups[key][1].append(j)
    for valid, assets in groups.values():
        historical_factors = f[valid]
        if (np.std(historical_factors, axis=0) < 1e-12).any():
            continue
        if penalty is None:
            slopes, intercepts = _ridge_regression_columns(
                historical_factors, responses[np.ix_(valid, assets)], ridge, True
            )
        else:
            from .penalties import generalized_ridge

            slopes, intercepts = generalized_ridge(
                historical_factors, responses[np.ix_(valid, assets)], ridge, penalty, intercept=True
            )
        beta[assets] = slopes.T
        alpha[assets] = intercepts
    return (
        pd.DataFrame(beta, index=returns.columns, columns=factors.columns),
        pd.Series(alpha, index=returns.columns, name="alpha"),
        pd.Series(counts, index=returns.columns, name="n_obs"),
    )


def _sdf_design(
    factors: pd.DataFrame, lag_state: pd.Series | None, traditional_columns: Sequence[str] | None
) -> pd.DataFrame:
    """Implement the `_sdf_design` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param factors: Input argument used by this operation.
    :param lag_state: Input argument used by this operation.
    :param traditional_columns: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    columns: dict[str, Any] = {"a0": np.ones(len(factors))}
    if lag_state is not None:
        columns["a1:q"] = lag_state
    for name in factors.columns:
        columns[f"b:{name}"] = -factors[name]
    if lag_state is not None:
        traditional = set(traditional_columns or [])
        for name in factors.columns:
            if name not in traditional:
                columns[f"b1:q:{name}"] = -lag_state * factors[name]
    return pd.DataFrame(columns, index=factors.index)


def _instruments(index: pd.Index, lag_state: pd.Series | None) -> pd.DataFrame:
    """Implement the `_instruments` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param index: Input argument used by this operation.
    :param lag_state: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    z = pd.DataFrame({"1": 1.0}, index=index)
    if lag_state is not None:
        z["q"] = lag_state.reindex(index)
    return z


def _payoffs(returns: pd.DataFrame, rf: pd.Series, z: pd.DataFrame) -> pd.DataFrame:
    # Instrument-major ordering remains identical across models and train/test.
    """Implement the `_payoffs` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param returns: Input argument used by this operation.
    :param rf: Input argument used by this operation.
    :param z: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    columns: dict[str, pd.Series] = {}
    for instrument in z.columns:
        columns[f"rf:{instrument}"] = z[instrument] * (1 + rf)
        for asset in returns.columns:
            columns[f"{asset}:{instrument}"] = z[instrument] * returns[asset]
    return pd.DataFrame(columns, index=returns.index)


def build_pricing_shared_cache(
    donor_excess,
    test_excess,
    representative_factors,
    rf,
    state=None,
    evaluation_start=None,
    evaluation_end=None,
    config: PricingConfig | None = None,
) -> PricingSharedCache:
    """Canonicalize model-invariant pricing inputs once per pipeline replica."""
    cfg = config or PricingConfig()
    donor = monthly_frame(donor_excess, "donor_excess")
    test = monthly_frame(test_excess, "test_excess")
    factors = monthly_frame(representative_factors, "representative_factors")
    riskfree = monthly_frame(rf, "rf")
    first = min(x.index.min() for x in (donor, test, factors, riskfree))
    last = max(x.index.max() for x in (donor, test, factors, riskfree))
    index = pd.period_range(first.to_period("M"), last.to_period("M"), freq="M").to_timestamp("M")
    donor, test, riskfree = [x.reindex(index) for x in (donor, test, riskfree)]
    evaluation_conditional = (
        cfg.conditional if cfg.evaluation_conditional is None else cfg.evaluation_conditional
    )
    lag_state = None
    if cfg.conditional or evaluation_conditional:
        if state is None:
            raise ValueError("Conditional SDF requires an origin-month state series")
        lag_state = monthly_frame(state, "state").reindex(index).shift(1)
    elif state is not None:
        raise ValueError("state supplied but conditional=False; choose the intended specification")
    start = (
        pd.Timestamp(evaluation_start).to_period("M").to_timestamp("M")
        if evaluation_start is not None
        else index[min(cfg.sdf_window, len(index) - 1)]
    )
    end = (
        pd.Timestamp(evaluation_end).to_period("M").to_timestamp("M")
        if evaluation_end is not None
        else index[-1]
    )
    output_index = index[(index >= start) & (index <= end)]
    if not len(output_index):
        raise ValueError("No calendar months fall inside the evaluation range")
    evaluation_state = lag_state if evaluation_conditional else None
    instruments = _instruments(index, evaluation_state)
    test_payoffs = _payoffs(test, riskfree, instruments)
    history = test_payoffs.loc[test_payoffs.index < start].dropna()
    if len(history) >= cfg.sdf_min_obs:
        weight = pd.DataFrame(
            euler_weight(history.to_numpy(float), cfg.weight_shrinkage),
            index=test_payoffs.columns,
            columns=test_payoffs.columns,
        )
        status = "available"
    else:
        weight = pd.DataFrame(np.nan, index=test_payoffs.columns, columns=test_payoffs.columns)
        status = "insufficient_pre_evaluation_payoffs" if len(history) else "no_pre_evaluation_history"
    return PricingSharedCache(
        donor,
        test,
        riskfree,
        lag_state,
        index,
        start,
        end,
        output_index,
        instruments,
        test_payoffs,
        history,
        weight,
        status,
        evaluation_conditional,
        cfg.sdf_min_obs,
        cfg.weight_shrinkage,
    )


def fit_linear_sdf(
    donor_returns: pd.DataFrame,
    factors: pd.DataFrame,
    rf: pd.Series,
    lag_state: pd.Series | None = None,
    traditional_columns: Sequence[str] | None = None,
    ridge: float = 0.001,
    weight_shrinkage: float = 0.10,
    min_obs: int = 96,
    factor_penalty: np.ndarray | None = None,
) -> tuple[pd.Series, dict[str, float]]:
    """Fit donor-only GMM with exact risk-free moment equalities.

    "lag_state" here is already aligned to realized months. Public pipeline
    "evaluate_pricing" shifts the origin state once. Constraints enforce
    mean[Z*(m*Rf-1)] = 0 exactly on the historical estimation window, excluding
    the degenerate zero SDF. Test returns never enter this function.
    """
    design = _sdf_design(factors, lag_state, traditional_columns)
    z = _instruments(factors.index, lag_state)
    pay = _payoffs(donor_returns.reindex(factors.index), rf.reindex(factors.index), z)
    valid = np.isfinite(design).all(axis=1) & np.isfinite(pay).all(axis=1)
    if int(valid.sum()) < max(min_obs, 3 if ridge > 0 else design.shape[1] + 2):
        raise ValueError("Insufficient complete donor months for SDF estimation")
    h = design.loc[valid].to_numpy(float)
    p = pay.loc[valid].to_numpy(float)
    zz = z.loc[valid].to_numpy(float)
    scale = np.sqrt(np.mean(h * h, axis=0))
    scale = np.maximum(scale, 1e-12)
    hh = h / scale
    a = p.T @ hh / len(hh)
    anchor = np.array([name.startswith("rf:") for name in pay.columns])
    constraints = a[anchor]
    target = zz.mean(axis=0)
    donor_a = a[~anchor]
    weight = euler_weight(p[:, ~anchor], weight_shrinkage)
    if factor_penalty is not None:
        from .penalties import augmented_sdf_metric

        mask = [name not in set(traditional_columns or []) for name in factors.columns]
        metric = augmented_sdf_metric(factor_penalty, mask, conditional=lag_state is not None)
        # Constraints and objective above use theta_scaled = diag(scale) theta.
        scaled_metric = metric / np.outer(scale, scale)
        if ridge > 0 and np.allclose(scaled_metric, np.diag(np.diag(scaled_metric))):
            penalty_scale = np.sqrt(np.maximum(np.diag(scaled_metric), 1e-30))
            penalty_scale[0] = 1.0
            solution = (
                _constrained_ridge_moments(
                    donor_a / penalty_scale, weight, constraints / penalty_scale, target, ridge
                )
                / penalty_scale
            )
        else:
            hessian = donor_a.T @ weight @ donor_a + ridge * scaled_metric
            kkt = np.block(
                [[hessian, constraints.T], [constraints, np.zeros((len(target), len(target)))]]
            )
            solution = np.linalg.lstsq(kkt, np.r_[np.zeros(h.shape[1]), target], rcond=1e-12)[0][
                : h.shape[1]
            ]
    elif ridge > 0:
        solution = _constrained_ridge_moments(donor_a, weight, constraints, target, ridge)
    else:
        # Retain the original minimum-norm estimator for unregularized models.
        objective = donor_a.T @ weight @ donor_a
        kkt = np.block(
            [[objective, constraints.T], [constraints, np.zeros((len(target), len(target)))]]
        )
        rhs = np.r_[np.zeros(h.shape[1]), target]
        solution = np.linalg.lstsq(kkt, rhs, rcond=1e-12)[0][: h.shape[1]]
    theta = solution / scale
    anchor_residual = constraints @ solution - target
    if np.max(np.abs(anchor_residual)) > 1e-7:
        raise ValueError("Risk-free normalization cannot be satisfied numerically")
    fitted = h @ theta
    diagnostics = {
        "sdf_train_n": int(valid.sum()),
        "sdf_train_negative_share": float(np.mean(fitted < 0)),
        "sdf_train_mean": float(fitted.mean()),
        "sdf_anchor_max_abs": float(np.max(np.abs(anchor_residual))),
        "sdf_design_condition": float(np.linalg.cond(hh)),
        "sdf_donor_euler_norm": float(np.linalg.norm(donor_a @ solution)),
        "sdf_parameters": int(hh.shape[1]),
        "sdf_constraint_count": int(constraints.shape[0]),
        "sdf_constraint_rank": int(
            np.linalg.matrix_rank(
                constraints,
                tol=max(constraints.shape)
                * np.finfo(float).eps
                * (np.linalg.norm(constraints, 2) if constraints.size else 0.0),
            )
        )
        if constraints.size
        else 0,
        "sdf_ridge": float(ridge),
    }
    diagnostics.update(
        {
            "sdf_train_scale:" + name: float(value)
            for name, value in zip(design.columns, scale, strict=True)
        }
    )
    diagnostics.update(_design_diagnostics(hh, ridge, intercept=False, prefix="sdf_design"))
    # A constrained GMM design has no single unconstrained ridge degrees-of-freedom;
    # report rank, parameter count and penalty instead of a spurious exact number.
    diagnostics["sdf_design_effective_df"] = None
    diagnostics.update(_moment_map_diagnostics(weight, donor_a))
    eig_w, vec_w = np.linalg.eigh(weight)
    weighted_donor = (vec_w * np.sqrt(np.maximum(eig_w, 0))) @ vec_w.T @ donor_a
    augmented = np.vstack([weighted_donor, constraints])
    diagnostics.update(
        _moment_map_diagnostics(np.eye(len(augmented)), augmented, prefix="sdf_augmented")
    )
    diagnostics["sdf_coefficient_norm"] = float(np.linalg.norm(theta))
    diagnostics["sdf_penalty_coordinate_norm"] = float(np.linalg.norm(solution[1:]))
    residual, objective = _constraint_residual(
        donor_a,
        weight,
        constraints,
        solution,
        ridge,
        scaled_metric if factor_penalty is not None else None,
    )
    diagnostics["sdf_kkt_residual"] = residual
    diagnostics["sdf_objective"] = objective
    diagnostics["sdf_rf_residual_max"] = float(np.max(np.abs(anchor_residual)))
    return pd.Series(theta, index=design.columns, name="theta"), diagnostics


def _constrained_ridge_moments(
    moments: np.ndarray,
    weight: np.ndarray,
    constraints: np.ndarray,
    target: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Exact slope-ridge GMM in donor-moment space with an unpenalized a0.

    If weighted moments are [d, B], the slope Hessian is H=B'B+ridge I.
    Woodbury applies H^{-1} using only the donor-sized matrix Q=B B'+ridge I.
    Eliminating slopes leaves a Schur KKT for a0 and RF multipliers; no factor
    compression, truncation, or alteration of the RF equalities is performed.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(weight)
    root = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * eigenvectors.T
    weighted = root @ moments
    d, b = weighted[:, 0], weighted[:, 1:]
    c0, c = constraints[:, 0], constraints[:, 1:]
    q = b @ b.T + ridge * np.eye(len(b))
    bc = b @ c.T
    solved = np.linalg.solve(q, np.column_stack([d, bc]))
    hinv_g = b.T @ solved[:, 0]
    hinv_ct = (c.T - b.T @ solved[:, 1:]) / ridge
    intercept_curvature = ridge * float(d @ solved[:, 0])
    cross = c0 - c @ hinv_g
    schur = np.block(
        [
            [np.array([[intercept_curvature]]), cross[None, :]],
            [cross[:, None], -c @ hinv_ct],
        ]
    )
    reduced = np.linalg.lstsq(schur, np.r_[0.0, target], rcond=1e-12)[0]
    slopes = -hinv_g * reduced[0] - hinv_ct @ reduced[1:]
    return np.r_[reduced[0], slopes]


def _beta_diagnostics(beta: pd.DataFrame, factors: pd.DataFrame) -> dict[str, float]:
    """Implement the `_beta_diagnostics` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param beta: Input argument used by this operation.
    :param factors: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    finite = np.isfinite(beta).all(axis=1)
    x = beta.loc[finite].to_numpy(float)
    centered = x - x.mean(axis=0) if len(x) else x
    singular = np.linalg.svd(centered, compute_uv=False) if len(x) else np.array([])
    result = {
        "beta_valid_assets": int(len(x)),
        "beta_min_singular": float(singular[-1]) if len(singular) else float("nan"),
        "beta_condition": float(np.linalg.cond(centered)) if len(x) else float("nan"),
    }
    # One precision solve, rather than p separate p-dimensional regressions.
    # The small disclosed correlation ridge keeps the diagnostic defined for
    # full news spaces with p>T; it is a descriptive regularized quantity.
    valid_factor = np.isfinite(factors).all(axis=1)
    conditional_variance = np.full(factors.shape[1], np.nan)
    if valid_factor.sum() >= 3:
        values = factors.loc[valid_factor].to_numpy(float)
        values -= values.mean(axis=0)
        factor_scale = np.sqrt(np.maximum(np.mean(values**2, axis=0), 1e-24))
        standardized = values / factor_scale
        diagnostic_ridge = 1e-8
        if factors.shape[1] > len(values):
            # diag[(Z'Z/T + r I)^-1] = (1 - diag[Z' Q^-1 Z]/T)/r,
            # Q=ZZ'/T+r I. The exact diagnostic needs T^2 rather than p^2 storage.
            q = standardized @ standardized.T / len(values)
            q += diagnostic_ridge * np.eye(len(values))
            solved = np.linalg.solve(q, standardized)
            precision_diagonal = (
                1 - np.sum(standardized * solved, axis=0) / len(values)
            ) / diagnostic_ridge
        else:
            correlation = standardized.T @ standardized / len(values)
            precision_diagonal = np.diag(
                np.linalg.inv(correlation + diagnostic_ridge * np.eye(factors.shape[1]))
            )
        conditional_variance = (
            np.maximum(1 / precision_diagonal - diagnostic_ridge, 0) * factor_scale**2
        )
    for j, factor in enumerate(beta.columns):
        result[f"beta_dispersion:{factor}"] = float(np.std(x[:, j])) if len(x) else float("nan")
        result[f"factor_conditional_variance:{factor}"] = float(conditional_variance[j])
    result["factor_conditional_variance_correlation_ridge"] = 1e-8
    return result


def evaluate_pricing(
    donor_excess: pd.DataFrame,
    test_excess: pd.DataFrame,
    factors: pd.DataFrame,
    rf: pd.Series,
    state: pd.Series | None = None,
    evaluation_start: str | pd.Timestamp | None = None,
    evaluation_end: str | pd.Timestamp | None = None,
    traditional_columns: Sequence[str] | None = None,
    config: PricingConfig | None = None,
    shared_cache: PricingSharedCache | None = None,
    retain_parameter_histories: bool = True,
) -> PricingResult:
    """Sequential estimation with an independent donor estimation endpoint.

    Per realized month s, windows end at s-1. Test histories estimate betas and
    the fixed pre-evaluation payoff metric only; donor histories fit predicted
    risk prices and SDF coefficients. Fama--MacBeth lambdas are explicitly
    ex-post evaluation statistics and never populate predicted risk prices.

    "state[t]" must be known at month-end t (e.g. training-standardized log
    donor volatility). It is shifted internally; never pre-shift it. Missing
    calendar months are inserted as NaNs so a lag is a calendar-month lag.
    """
    cfg = config or PricingConfig()
    f = monthly_frame(factors, "factors")
    if shared_cache is None:
        donor = monthly_frame(donor_excess, "donor_excess")
        test = monthly_frame(test_excess, "test_excess")
        riskfree = monthly_frame(rf, "rf")
    else:
        donor = shared_cache.donor
        test = shared_cache.test
        riskfree = shared_cache.riskfree
    if not f.shape[1] or not donor.shape[1] or not test.shape[1]:
        raise ValueError("Require at least one factor, donor asset and test asset")
    if any(str(x).startswith("rf:") for x in test.columns):
        raise ValueError("Asset names beginning rf: are reserved")
    if traditional_columns is not None and not set(traditional_columns).issubset(f.columns):
        raise ValueError("Unknown traditional factor columns")
    evaluation_conditional = (
        cfg.conditional if cfg.evaluation_conditional is None else cfg.evaluation_conditional
    )
    if shared_cache is None:
        first = min(x.index.min() for x in (donor, test, f, riskfree))
        last = max(x.index.max() for x in (donor, test, f, riskfree))
        idx = pd.period_range(
            first.to_period("M"), last.to_period("M"), freq="M"
        ).to_timestamp("M")
        donor, test, f, riskfree = [x.reindex(idx) for x in (donor, test, f, riskfree)]
        lag_state: pd.Series | None = None
        if cfg.conditional or evaluation_conditional:
            if state is None:
                raise ValueError("Conditional SDF requires an origin-month state series")
            lag_state = monthly_frame(state, "state").reindex(idx).shift(1)
        elif state is not None:
            raise ValueError(
                "state supplied but conditional=False; choose the intended specification"
            )
        start = (
            pd.Timestamp(evaluation_start).to_period("M").to_timestamp("M")
            if evaluation_start is not None
            else idx[min(cfg.sdf_window, len(idx) - 1)]
        )
        end = (
            pd.Timestamp(evaluation_end).to_period("M").to_timestamp("M")
            if evaluation_end is not None
            else idx[-1]
        )
        outidx = idx[(idx >= start) & (idx <= end)]
        if not len(outidx):
            raise ValueError("No calendar months fall inside the evaluation range")
        eval_state = lag_state if evaluation_conditional else None
        z = _instruments(idx, eval_state)
        payoff_test = _payoffs(test, riskfree, z)
    else:
        if (
            shared_cache.evaluation_conditional != evaluation_conditional
            or shared_cache.sdf_min_obs != cfg.sdf_min_obs
            or shared_cache.weight_shrinkage != cfg.weight_shrinkage
        ):
            raise ValueError("Pricing shared cache does not match the evaluation protocol")
        requested_start = (
            pd.Timestamp(evaluation_start).to_period("M").to_timestamp("M")
            if evaluation_start is not None
            else shared_cache.start
        )
        requested_end = (
            pd.Timestamp(evaluation_end).to_period("M").to_timestamp("M")
            if evaluation_end is not None
            else shared_cache.end
        )
        if requested_start != shared_cache.start or requested_end != shared_cache.end:
            raise ValueError("Pricing shared cache has a different evaluation window")
        idx = shared_cache.index
        if f.index.min() < idx.min() or f.index.max() > idx.max():
            raise ValueError("Factor calendar extends beyond the pricing shared cache")
        donor = shared_cache.donor
        test = shared_cache.test
        riskfree = shared_cache.riskfree
        f = f.reindex(idx)
        lag_state = shared_cache.lag_state
        start = shared_cache.start
        end = shared_cache.end
        outidx = shared_cache.output_index
        z = shared_cache.instruments
        payoff_test = shared_cache.test_payoffs
        if (cfg.conditional or evaluation_conditional) and state is None:
            raise ValueError("Conditional SDF requires an origin-month state series")
        if not (cfg.conditional or evaluation_conditional) and state is not None:
            raise ValueError(
                "state supplied but conditional=False; choose the intended specification"
            )
    if (riskfree.dropna() <= -1).any():
        raise ValueError("Risk-free gross return must be positive")
    fit_state = lag_state if cfg.conditional else None
    design = _sdf_design(f, fit_state, traditional_columns)
    predictions = pd.DataFrame(np.nan, index=outidx, columns=test.columns)
    fmb_columns = (["lambda0"] if cfg.fmb_intercept else []) + list(f.columns)
    price_columns = (["lambda0"] if cfg.price_intercept else []) + list(f.columns)
    fmb = pd.DataFrame(np.nan, index=outidx, columns=fmb_columns)
    donor_price = pd.DataFrame(np.nan, index=outidx, columns=price_columns)
    sdf = pd.Series(np.nan, index=outidx, name="sdf")
    theta_history = pd.DataFrame(np.nan, index=outidx, columns=design.columns)
    means = pd.DataFrame(np.nan, index=outidx, columns=f.columns)
    diagnostics: list[dict[str, Any]] = []
    betas_long: list[dict[str, Any]] = []
    donor_betas_long: list[dict[str, Any]] = []
    factor_metric = np.asarray(cfg.factor_penalty) if cfg.factor_penalty is not None else None
    price_metric = None
    if factor_metric is not None:
        if (
            factor_metric.shape != (f.shape[1], f.shape[1])
            or not np.isfinite(factor_metric).all()
            or not np.allclose(factor_metric, factor_metric.T)
        ):
            raise ValueError("Factor penalty must match the finite symmetric factor coordinate")
        diagonal = np.diag(factor_metric)
        if (diagonal <= 0).any():
            raise ValueError("Factor penalty must be positive definite")
        price_metric = (
            np.diag(1 / diagonal)
            if np.count_nonzero(factor_metric - np.diag(diagonal)) == 0
            else np.linalg.inv(factor_metric)
        )
    for month in outidx:
        from dataclasses import replace

        active = cfg
        tuning_records = {}
        if cfg.tune_price or cfg.tune_sdf:
            from ..experiments.sensitivity import tune_donor_procedure

            active = replace(cfg, tune_price=False, tune_sdf=False)
            for objective, enabled in (("pricing", cfg.tune_price), ("sdf", cfg.tune_sdf)):
                if enabled:
                    active, tuning_records[objective] = tune_donor_procedure(
                        donor,
                        f,
                        riskfree,
                        origin=month,
                        state=state,
                        config=active,
                        grid=cfg.tuning_grid,
                        holdout=cfg.tuning_holdout,
                        objective=objective,
                        traditional_columns=traditional_columns,
                    )
        pos = idx.get_loc(month)
        beta_slice = slice(max(0, pos - active.beta_window), pos)
        sdf_slice = slice(max(0, pos - active.sdf_window), pos)
        fh = f.iloc[beta_slice]
        test_beta, _, test_count = estimate_betas(
            test.iloc[beta_slice], fh, active.beta_min_obs, active.beta_ridge, active.factor_penalty
        )
        donor_beta, _, donor_count = estimate_betas(
            donor.iloc[beta_slice],
            fh,
            active.beta_min_obs,
            active.beta_ridge,
            active.factor_penalty,
        )
        row: dict[str, Any] = {
            "month": month,
            "origin_month": idx[pos - 1] if pos else pd.NaT,
            "beta_min_asset_n": int(test_count.min()),
            "n_assets_required": int(test.shape[1]),
            "beta_test_ok": False,
            "beta_donor_ok": False,
            "donor_price_ok": False,
            "sdf_history_ok": False,
            "sdf_design_ok": False,
            "pricing_ok": False,
            "euler_ok": False,
            "fmb_status": "not_attempted",
            "sdf_fit_status": "insufficient_history",
            "beta_fit_start": idx[max(0, pos - active.beta_window)],
            "sdf_fit_start": idx[max(0, pos - active.sdf_window)],
            "fit_end": idx[pos - 1] if pos else pd.NaT,
            "known_at_max": idx[pos - 1] if pos else pd.NaT,
            "n_factor_months": int(np.isfinite(fh).all(axis=1).sum()),
            "price_ridge": active.price_ridge,
            "beta_ridge": active.beta_ridge,
            "sdf_ridge": active.sdf_ridge,
            "past_donor_tuning": json.dumps(tuning_records, sort_keys=True),
        }
        row.update(_beta_diagnostics(test_beta, fh))
        row.update({"beta_factor_scale:" + str(c): float(fh[c].std(ddof=0)) for c in fh})
        row.update(
            _design_diagnostics(
                fh.to_numpy(float),
                active.beta_ridge,
                intercept=True,
                prefix="beta_factor_design",
                penalty_metric=factor_metric,
            )
        )
        row.update(
            _design_diagnostics(
                donor_beta.to_numpy(float),
                active.beta_ridge,
                intercept=True,
                prefix="donor_beta_design",
            )
        )
        row["beta_test_assets_valid"] = int(np.isfinite(test_beta).all(axis=1).sum())
        row["beta_donor_assets_valid"] = int(np.isfinite(donor_beta).all(axis=1).sum())
        row["test_beta_coefficient_norm"] = float(np.linalg.norm(test_beta.dropna().to_numpy()))
        row["donor_beta_coefficient_norm"] = float(np.linalg.norm(donor_beta.dropna().to_numpy()))
        row["beta_test_ok"] = bool(
            test_count.min() >= active.beta_min_obs and np.isfinite(test_beta).all(axis=1).all()
        )
        row["beta_donor_ok"] = bool(
            np.isfinite(donor_beta).all(axis=1).sum()
            >= (3 if active.price_ridge > 0 else f.shape[1] + int(active.price_intercept))
        )
        if retain_parameter_histories:
            for asset in test_beta.index:
                values = {"month": month, "asset": asset, "n_obs": int(test_count[asset])}
                values.update(
                    {str(name): float(value) for name, value in test_beta.loc[asset].items()}
                )
                betas_long.append(values)
            for asset in donor_beta.index:
                values = {"month": month, "asset": asset, "n_obs": int(donor_count[asset])}
                values.update(
                    {str(name): float(value) for name, value in donor_beta.loc[asset].items()}
                )
                donor_betas_long.append(values)
        dh = donor.iloc[sdf_slice]
        donor_mean = dh.mean(axis=0)
        donor_n = dh.count(axis=0)
        valid_donor = (
            np.isfinite(donor_beta).all(axis=1)
            & np.isfinite(donor_mean)
            & (donor_n >= active.sdf_min_obs)
        )
        if valid_donor.sum() >= (
            3 if active.price_ridge > 0 else f.shape[1] + int(active.price_intercept)
        ):
            if active.factor_penalty is None:
                risk_price, price_alpha = _ridge_regression(
                    donor_beta.loc[valid_donor].to_numpy(float),
                    donor_mean.loc[valid_donor].to_numpy(float),
                    active.price_ridge,
                    active.price_intercept,
                )
            else:
                from .penalties import generalized_ridge

                # Factor risk prices transform dually to linear return loadings.
                risk_price, price_alpha = generalized_ridge(
                    donor_beta.loc[valid_donor].to_numpy(float),
                    donor_mean.loc[valid_donor].to_numpy(float),
                    active.price_ridge,
                    price_metric,
                    intercept=active.price_intercept,
                )
            donor_price.loc[month, f.columns] = risk_price
            if active.price_intercept:
                donor_price.loc[month, "lambda0"] = price_alpha
            predictions.loc[month] = test_beta.to_numpy(float) @ risk_price + price_alpha
            row["donor_price_ok"] = bool(np.isfinite(predictions.loc[month]).all())
        else:
            row["donor_price_ok"] = False
        row["donor_price_assets"] = int(valid_donor.sum())
        row["donor_price_coefficient_norm"] = float(np.linalg.norm(donor_price.loc[month]))
        finite_predictions = predictions.loc[month].to_numpy()
        finite_predictions = finite_predictions[np.isfinite(finite_predictions)]
        row["prediction_scale"] = (
            float(np.std(finite_predictions)) if len(finite_predictions) else None
        )
        row["n_assets_valid_prediction"] = int(np.isfinite(predictions.loc[month]).sum())
        row["n_assets_valid_return"] = int(np.isfinite(test.loc[month]).sum())
        fmb_design = test_beta.to_numpy(float)
        row.update(
            _design_diagnostics(
                fmb_design, 0.0, intercept=active.fmb_intercept, prefix="fmb_design"
            )
        )
        row.update(_design_diagnostics(fmb_design, 0.0, intercept=False, prefix="test_exposure"))
        row.update(
            _design_diagnostics(
                donor_beta.loc[valid_donor].to_numpy(float),
                active.price_ridge,
                intercept=active.price_intercept,
                prefix="donor_price_design",
                penalty_metric=price_metric,
            )
        )
        means.loc[month] = f.iloc[sdf_slice].mean(axis=0)
        realized = test.loc[month]
        valid_fmb = np.isfinite(test_beta).all(axis=1) & np.isfinite(realized)
        if valid_fmb.sum() > f.shape[1] + int(active.fmb_intercept):
            fb = test_beta.loc[valid_fmb].to_numpy(float)
            if np.linalg.matrix_rank(
                np.column_stack([np.ones(len(fb)), fb]) if active.fmb_intercept else fb
            ) == f.shape[1] + int(active.fmb_intercept):
                realized_lambda, realized_alpha = _ridge_regression(
                    fb, realized.loc[valid_fmb].to_numpy(float), 0.0, active.fmb_intercept
                )
                fmb.loc[month, f.columns] = realized_lambda
                if active.fmb_intercept:
                    fmb.loc[month, "lambda0"] = realized_alpha
                row["fmb_status"] = "estimated"
            else:
                row["fmb_status"] = "rank_deficient"
        else:
            row["fmb_status"] = "insufficient_assets"
        row["fmb_coefficient_norm"] = (
            float(np.linalg.norm(fmb.loc[month])) if fmb.loc[month].notna().all() else None
        )
        try:
            theta, sdf_diag = fit_linear_sdf(
                dh,
                f.iloc[sdf_slice],
                riskfree.iloc[sdf_slice],
                None if fit_state is None else fit_state.iloc[sdf_slice],
                traditional_columns,
                active.sdf_ridge,
                active.weight_shrinkage,
                active.sdf_min_obs,
                active.factor_penalty,
            )
            theta_history.loc[month] = theta
            row.update(sdf_diag)
            row["sdf_fit_status"] = "fitted"
            row["sdf_history_ok"] = True
            if np.isfinite(design.loc[month]).all():
                sdf.loc[month] = float(design.loc[month] @ theta)
                row["sdf_design_ok"] = bool(np.isfinite(sdf.loc[month]))
        except ValueError as exc:
            row["sdf_fit_status"] = str(exc)
            row["sdf_history_ok"] = False
            row["sdf_design_ok"] = False
        diagnostics.append(row)
    errors = test.loc[outidx] - predictions
    if cfg.complete_case_evaluation:
        errors.loc[~np.isfinite(errors).all(axis=1), :] = np.nan
    moments = payoff_test.loc[outidx].multiply(sdf, axis=0)
    for instrument in z.columns:
        moments[f"rf:{instrument}"] -= z.loc[outidx, instrument]
    if cfg.complete_case_evaluation:
        moments.loc[~np.isfinite(moments).all(axis=1), :] = np.nan
    # Fixed W0 uses ONLY pre-evaluation payoffs; never re-estimate on Test.
    if shared_cache is None:
        history_pay = payoff_test.loc[payoff_test.index < start].dropna()
        if len(history_pay) >= cfg.sdf_min_obs:
            weight = pd.DataFrame(
                euler_weight(history_pay.to_numpy(float), cfg.weight_shrinkage),
                index=payoff_test.columns,
                columns=payoff_test.columns,
            )
            w0_status = "available"
        else:
            weight = pd.DataFrame(np.nan, index=payoff_test.columns, columns=payoff_test.columns)
            w0_status = (
                "insufficient_pre_evaluation_payoffs"
                if len(history_pay)
                else "no_pre_evaluation_history"
            )
    else:
        history_pay = shared_cache.history_payoffs
        weight = shared_cache.evaluation_weight
        w0_status = shared_cache.evaluation_weight_status
    if w0_status == "available":
        average_moment = moments.dropna(how="any").mean(axis=0).to_numpy(float)
        distance = (
            float(np.sqrt(max(0.0, average_moment @ weight.to_numpy() @ average_moment)))
            if np.isfinite(average_moment).all() and len(average_moment)
            else float("nan")
        )
    else:
        average_moment = np.array([])
        distance = float("nan")
    distance_components = pd.DataFrame(
        columns=["eigenvalue", "squared_projection", "contribution", "share"]
    )
    if len(average_moment) and np.isfinite(weight.to_numpy()).all():
        eigenvalues, vectors = np.linalg.eigh((weight.to_numpy() + weight.to_numpy().T) / 2)
        projection = vectors.T @ average_moment
        contribution = eigenvalues * projection**2
        total = float(contribution.sum())
        distance_components = pd.DataFrame(
            {
                "eigenvalue": eigenvalues,
                "squared_projection": projection**2,
                "contribution": contribution,
                "share": contribution / total if total > 1e-24 else np.nan,
            },
            index=pd.RangeIndex(len(eigenvalues), name="direction"),
        ).sort_values("contribution", ascending=False)
    diag = pd.DataFrame(diagnostics).set_index("month")
    diag["w0_available"] = bool(w0_status == "available")
    diag["pricing_ok"] = np.isfinite(errors).all(axis=1)
    diag["euler_ok"] = np.isfinite(moments).all(axis=1)
    history_index = pd.MultiIndex.from_arrays([[], []], names=["month", "asset"])
    beta_history = (
        pd.DataFrame(betas_long).set_index(["month", "asset"])
        if betas_long
        else pd.DataFrame(index=history_index, columns=["n_obs", *f.columns], dtype=float)
    )
    tail = _tail_statistics(sdf)
    endpoint_counts = {
        "pricing_prediction": int(np.isfinite(errors).all(axis=1).sum()),
        "euler_moment": int(np.isfinite(moments).all(axis=1).sum()),
        "euler_distance": int(
            np.isfinite(moments).all(axis=1).sum() if w0_status == "available" else 0
        ),
        "fmb_lambda": int(fmb.notna().all(axis=1).sum()),
        "donor_price": int(donor_price.notna().all(axis=1).sum()),
        "sdf_parameter": int(theta_history.notna().all(axis=1).sum()),
    }
    summary = {
        "pricing_loss_bps_month": pricing_loss(errors, cfg.complete_case_evaluation),
        "realized_forecast_rmse_bps_month": realized_forecast_rmse(errors),
        "euler_hj_type_distance": distance,
        "pricing_n_common_months": int(np.isfinite(errors).all(axis=1).sum()),
        "euler_n_common_months": int(np.isfinite(moments).all(axis=1).sum()),
        "distance_n_common_months": int(
            np.isfinite(moments).all(axis=1).sum() if w0_status == "available" else 0
        ),
        "pricing_n_evaluated_months": int(len(outidx)),
        "pricing_asset_counts": errors.count().to_dict(),
        "pricing_n_common_assets": int(np.isfinite(errors).all(axis=0).sum()),
        "euler_n_common_assets": int(np.isfinite(moments).all(axis=0).sum()),
        "endpoint_month_counts": endpoint_counts,
        "evaluation_weight_n_past_months": int(len(history_pay)),
        "evaluation_weight_cutoff": (
            str(history_pay.index.max().date()) if len(history_pay) else None
        ),
        "evaluation_weight_status": w0_status,
        "evaluation_weight_shrinkage": float(cfg.weight_shrinkage),
        "beta_complete_months": int((diag["beta_test_ok"] == True).sum()),  # noqa: E712
        "beta_donor_complete_months": int((diag["beta_donor_ok"] == True).sum()),  # noqa: E712
        "donor_price_available_months": int((diag["donor_price_ok"] == True).sum()),  # noqa: E712
        "sdf_history_available_months": int((diag["sdf_history_ok"] == True).sum()),  # noqa: E712
        "sdf_design_available_months": int((diag["sdf_design_ok"] == True).sum()),  # noqa: E712
        "fmb_estimated_months": int((diag["fmb_status"] == "estimated").sum()),
        "sdf_tail": tail,
        "sdf_negative_share": tail["negative_share"],
        "riskfree_euler_mean": {
            col: float(moments[col].mean()) for col in moments if col.startswith("rf:")
        },
        "state_timing": "origin-month state shifted one calendar month internally",
        "sdf_type": "risk-free-anchored linear projection; negative realizations allowed",
        "evaluation_metric": "fixed past-only shrunk NONCENTERED instrumented-payoff second moment",
        "riskfree_proxy": "realized public monthly RF; not guaranteed month-start locked return",
        "inference": "FMB lambdas are ex-post; uncertainty needs calibrated full-pipeline bootstrap",
        "inference_scope": "conditional_on_saved_predictions_excludes_upstream_selection",
    }
    result = PricingResult(
        predictions,
        errors,
        moments,
        fmb,
        donor_price,
        sdf,
        theta_history,
        diag,
        means,
        beta_history,
        weight,
        distance_components,
        summary,
        cfg,
        test.loc[outidx].copy(),
        riskfree.loc[outidx].copy(),
    )
    result.donor_beta_history = (
        pd.DataFrame(donor_betas_long).set_index(["month", "asset"])
        if donor_betas_long
        else pd.DataFrame(index=history_index, columns=["n_obs", *f.columns], dtype=float)
    )
    result.history_eligibility = historical_eligibility(
        donor, test, f, riskfree, design, fit_state, payoff_test, cfg, start, end
    )
    return result


def historical_eligibility(
    donor, test, factors, rf, design, fit_state, payoff_test, cfg, start, end
):
    """Necessary history gates on the full calendar, separate from solved fits.

    Count eligibility does not establish rank or RF feasibility. Those and
    actual realized success remain in diagnostics. No future observation enters
    a month-specific historical gate.
    """
    factor_ok = np.isfinite(factors).all(axis=1)

    def past_count(mask, window):
        """Implement the `past_count` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param mask: Input argument used by this operation.
        :param window: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return mask.astype(int).rolling(window, min_periods=1).sum().shift(1).fillna(0)

    test_counts = past_count(np.isfinite(test).mul(factor_ok, axis=0), cfg.beta_window)
    donor_counts = past_count(np.isfinite(donor).mul(factor_ok, axis=0), cfg.beta_window)
    donor_mean_counts = past_count(np.isfinite(donor), cfg.sdf_window)
    donor_valid = (donor_counts >= cfg.beta_min_obs) & (donor_mean_counts >= cfg.sdf_min_obs)
    pay_fit = _payoffs(donor, rf, _instruments(factors.index, fit_state))
    joint = np.isfinite(design).all(axis=1) & np.isfinite(pay_fit).all(axis=1)
    joint_n = past_count(joint, cfg.sdf_window)
    payoff_ok = np.isfinite(payoff_test).all(axis=1)
    w0_n = payoff_ok.astype(int).cumsum().shift(1).fillna(0)
    minimum_donor = 3 if cfg.price_ridge > 0 else factors.shape[1] + int(cfg.price_intercept)
    sdf_threshold = max(cfg.sdf_min_obs, 3 if cfg.sdf_ridge > 0 else design.shape[1] + 2)
    table = pd.DataFrame(
        {
            "origin_month": factors.index.to_period("M") - 1,
            "test_beta_min_n": test_counts.min(axis=1).astype(int),
            "donor_beta_min_n": donor_counts.min(axis=1).astype(int),
            "n_valid_donor_assets": donor_valid.sum(axis=1).astype(int),
            "n_sdf_joint": joint_n.astype(int),
            "W0_n_past": w0_n.astype(int),
            "pricing_history_eligible": (test_counts.min(axis=1) >= cfg.beta_min_obs)
            & (donor_valid.sum(axis=1) >= minimum_donor),
            "sdf_history_eligible": joint_n >= sdf_threshold,
            "W0_history_eligible": w0_n >= cfg.sdf_min_obs,
            "evaluation_candidate": (factors.index >= start) & (factors.index <= end),
            "scope": "necessary_count_gates_only; actual_fit_success_in_diagnostics",
        },
        index=factors.index,
    )
    return table.loc[:end]


def hac_mean(values: pd.DataFrame, lags: int = 6) -> tuple[pd.Series, pd.DataFrame]:
    """Newey--West covariance of the time-series mean, conditional on factors.

    This auxiliary covariance excludes generated-beta/factor estimation errors;
    it must not be labelled full-pipeline or weak-factor-robust inference.
    """
    x = values.dropna().to_numpy(float)
    if lags < 0 or len(x) <= lags + 2:
        raise ValueError("Insufficient common months for requested HAC lag")
    mean = x.mean(axis=0)
    u = x - mean
    longrun = u.T @ u / len(u)
    for lag in range(1, lags + 1):
        gamma = u[lag:].T @ u[:-lag] / len(u)
        longrun += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    covmean = longrun / len(u)
    return (
        pd.Series(mean, index=values.columns),
        pd.DataFrame(covmean, index=values.columns, columns=values.columns),
    )
