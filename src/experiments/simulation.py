"""Eight registered A/B synthetic worlds, exact positive-SDF payoff pricing.

Industry observations are a measurement TVP-VAR. Monthly donor/test payoffs
share true coefficient innovations and are priced by a bounded positive SDF.
These linked A/B layers are *not* a recursive cash-flow equilibrium (layer C).
The distinction is carried in every result manifest.
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from ..core.runtime import (
    check_free_disk,
    current_process,
    output_lock,
    process_tree_rss_gib,
    validate_resources,
)
from .inference import atomic_json, replicate_rng

SCENARIOS = {
    "S0": "static true operator; SV, bounded heavy tails, overlapping estimator windows",
    "S1": "low-dimensional operator changes; stable priced dense sensitivity space",
    "S2": "high-dimensional operator changes; stable low-dimensional ideal functional",
    "S3": "rotating sensitivity across disjoint states; frozen-space transfer counterexample",
    "S4": "compressible functional; zero risk price for its coefficient-news channel",
    "S5": "operator news exactly spanned by observed existing factors; no incremental channel",
    "S6": "TVP, SV, weak news, correlated measurement noise, bounded heavy tails",
    "S7": "same static matrix spectra; different noncommuting chronological propagation",
}


@dataclass(frozen=True)
class SimulationConfig:
    """Structured record or service object for the SimulationConfig stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    scenario: str = "S1"
    n_industries: int = 8
    n_assets: int = 200
    n_months: int = 180
    days_per_month: int = 21
    true_rank: int = 3
    signal_strength: float = 0.04
    operator_persistence: float = 0.7
    risk_price: float = 0.05
    price_multiplier: float = 1.0
    daily_volatility: float = 0.012
    risk_free_log_monthly: float = 0.002
    tail_probability: float = 0.04
    tail_scale: float = 4.0
    measurement_noise: float = 0.0
    sensitivity_modulation: float = 0.8
    seed: int = 42

    def validate(self) -> None:
        """Implement the `validate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
        if self.n_industries < 2 or self.n_assets < 4 or self.n_assets % 2:
            raise ValueError("At least 2 industries and an even number >=4 of assets required")
        if self.n_months < 12 or self.days_per_month < 2:
            raise ValueError("At least 12 months and 2 days/month required")
        if not 1 <= self.true_rank <= self.n_industries**2 // 2:
            raise ValueError("true_rank must be in [1,p/2]")
        if not 0 <= self.operator_persistence < 1:
            raise ValueError("Operator persistence must be in [0,1)")
        if not 0 < self.signal_strength <= 0.18 * (1 - self.operator_persistence):
            raise ValueError("Signal would violate registered analytic operator stability bound")
        if self.daily_volatility <= 0 or self.measurement_noise < 0:
            raise ValueError("Daily volatility must be positive and measurement noise nonnegative")
        if not 0 <= self.tail_probability < 1 or self.tail_scale < 1:
            raise ValueError("Invalid bounded heavy-tail distribution")
        if not 0 <= self.sensitivity_modulation < 1:
            raise ValueError("Sensitivity modulation must lie in [0,1)")


@dataclass
class SimulationWorld:
    """Structured record or service object for the SimulationWorld stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    config: SimulationConfig
    daily_returns: NDArray[np.float64]
    daily_month: NDArray[np.int64]
    monthly_donor: NDArray[np.float64]
    monthly_test: NDArray[np.float64]
    monthly_donor_excess: NDArray[np.float64]
    monthly_test_excess: NDArray[np.float64]
    true_operators: NDArray[np.float64]
    true_news: NDArray[np.float64]
    true_gradients: NDArray[np.float64]
    truth_basis: NDArray[np.float64]
    baseline_factors: NDArray[np.float64]
    true_sdf: NDArray[np.float64]
    true_risk_free_gross: NDArray[np.float64]
    true_risk_premium: NDArray[np.float64]
    metadata: dict[str, Any]
    economic_function_values: NDArray[np.float64]
    pricing_loadings: NDArray[np.float64]

    @property
    def donor_gross(self) -> NDArray[np.float64]:
        """Implement the `donor_gross` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        return self.monthly_donor

    @property
    def test_gross(self) -> NDArray[np.float64]:
        """Implement the `test_gross` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        return self.monthly_test


def bounded_shocks(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    tail_probability: float = 0.04,
    tail_scale: float = 4.0,
) -> NDArray[np.float64]:
    """Symmetric two-amplitude shocks: mean 0, variance 1, all exponential moments."""
    normalizer = np.sqrt(1 - tail_probability + tail_probability * tail_scale**2)
    amplitude = np.where(rng.random(shape) < tail_probability, tail_scale, 1) / normalizer
    return amplitude * np.where(rng.random(shape) < 0.5, -1, 1)


def bounded_log_mgf(
    coefficient: NDArray[np.float64] | float,
    tail_probability: float = 0.04,
    tail_scale: float = 4.0,
) -> NDArray[np.float64]:
    """Exact log E exp(t X), using logaddexp for numerical stability."""
    value = np.asarray(coefficient, float)
    scale = np.sqrt(1 - tail_probability + tail_probability * tail_scale**2)
    ordinary = np.logaddexp(value / scale, -value / scale) - np.log(2)
    if tail_probability == 0:
        return ordinary
    extreme = np.logaddexp(value * tail_scale / scale, -value * tail_scale / scale) - np.log(2)
    return np.logaddexp(np.log1p(-tail_probability) + ordinary, np.log(tail_probability) + extreme)


def positive_sdf_payoffs(
    common_shocks: NDArray[np.float64],
    idiosyncratic_shocks: NDArray[np.float64],
    return_loadings: NDArray[np.float64],
    consumption_loadings: NDArray[np.float64],
    idiosyncratic_scale: NDArray[np.float64],
    *,
    risk_free_log: float = 0.002,
    tail_probability: float = 0.04,
    tail_scale: float = 4.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Independent conditional draws under exactly normalized positive pricing.

    Parameters are known before these realizations. This public layer-A helper
    supports independent Euler validation, rather than normalizing returns on
    the same sample used to evaluate moments.
    """
    common = np.asarray(common_shocks, float)
    idio = np.asarray(idiosyncratic_shocks, float)
    loading = np.asarray(return_loadings, float)
    consumption = np.asarray(consumption_loadings, float)
    scales = np.asarray(idiosyncratic_scale, float)
    if common.ndim != 2 or loading.ndim != 2 or idio.shape != (len(common), len(loading)):
        raise ValueError("Expected common (T,q), loadings (n,q), idiosyncratic (T,n)")
    if (
        consumption.shape != (common.shape[1],)
        or loading.shape[1] != common.shape[1]
        or scales.shape != (len(loading),)
    ):
        raise ValueError("Pricing coefficient dimensions disagree")

    def log_mgf(x):
        """Implement the `log_mgf` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param x: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return bounded_log_mgf(x, tail_probability, tail_scale)

    normalization = log_mgf(-consumption).sum()
    mu = (
        risk_free_log + normalization - log_mgf(loading - consumption).sum(axis=1) - log_mgf(scales)
    )
    returns = np.exp(mu[None] + common @ loading.T + idio * scales[None])
    sdf = np.exp(-risk_free_log - common @ consumption - normalization)
    return returns, sdf


def _orthogonal(rng: np.random.Generator, p: int) -> NDArray[np.float64]:
    """Implement the `_orthogonal` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param rng: Input argument used by this operation.
    :param p: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    basis, upper = np.linalg.qr(rng.normal(size=(p, p)))
    return basis * np.where(np.diag(upper) < 0, -1, 1)


def ordered_propagation(
    matrices: NDArray[np.float64], state: NDArray[np.float64], weights: NDArray[np.float64]
) -> float:
    """Sum w' A_h ... A_1 y with chronological noncommuting products."""
    current = state.copy()
    value = 0.0
    for matrix in matrices:
        current = matrix @ current
        value += float(weights @ current)
    return value


def noncommuting_pair(n: int = 8) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthogonally similar matrices: same eigenvalues, distinct ordering effects."""
    first = np.diag(np.linspace(0.1, 0.75, n))
    angle = np.pi / 4
    rotation = np.eye(n)
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    # Rotate extreme eigenvalues rather than two nearly identical eigenvalues.
    first[1, 1], first[-1, -1] = first[-1, -1], first[1, 1]
    second = rotation @ first @ rotation.T
    return first, second


def simulate_world(
    config: SimulationConfig, rng: np.random.Generator | None = None
) -> SimulationWorld:
    """Generate one seed-addressable world without touching disk/global RNG state."""
    config.validate()
    rng = np.random.default_rng(config.seed) if rng is None else rng
    m, n, k, assets = config.n_months, config.n_industries, config.true_rank, config.n_assets
    p = n * n
    full_basis = _orthogonal(rng, p)
    basis = full_basis[:, :k]
    low_operator_rank = config.scenario in {"S1", "S4", "S5"}
    shock_dimension = k if low_operator_rank else p
    news_map = (
        (basis if low_operator_rank else np.eye(p))
        * config.signal_strength
        / np.sqrt(shock_dimension)
    )
    if config.scenario == "S0":
        news_map *= 0
    if config.scenario == "S6":
        news_map *= 0.15
    shocks = bounded_shocks(rng, (m, shock_dimension), config.tail_probability, config.tail_scale)
    news = shocks @ news_map.T
    states = np.empty((m, p))
    previous = np.zeros(p)
    for month in range(m):
        previous = config.operator_persistence * previous + news[month]
        states[month] = previous
    base = np.eye(n) * 0.18
    operators = np.array([base + row.reshape(n, n, order="F") for row in states])
    if np.max(np.linalg.norm(operators, ord=2, axis=(1, 2))) >= 0.95:
        raise ValueError(
            "Realized TVP operator exceeded stability gate; no hidden projection applied"
        )
    gradients, function_values = np.empty((m, p)), np.empty(m)
    month_bases: list[NDArray[np.float64]] = []
    for month in range(m):
        if config.scenario == "S3":
            # Train (first 45%) stays in the initial state; future states visit
            # disjoint groups, including all available groups across long paths.
            group_count = p // k
            group = (
                0
                if month < int(0.45 * m)
                else 1
                + ((month - int(0.45 * m)) // max(1, m // (2 * group_count))) % (group_count - 1)
            )
            current_basis = full_basis[:, group * k : (group + 1) * k]
        else:
            current_basis = basis
        predictable_state = (
            np.zeros(p) if month == 0 else config.operator_persistence * states[month - 1]
        )
        reference_coordinates = current_basis.T @ predictable_state
        known_weights = 1 + config.sensitivity_modulation * np.sin(
            2 * np.pi * month / (np.arange(k) * 6 + 13)
        )
        gradients[month] = (
            current_basis @ (known_weights * np.cos(reference_coordinates)) / np.sqrt(k)
        )
        function_values[month] = (
            known_weights * np.sin(current_basis.T @ states[month])
        ).sum() / np.sqrt(k)
        month_bases.append(current_basis)
    if config.scenario == "S7":
        first, second = noncommuting_pair(n)
        operators = np.array([first if (month // 2) % 2 == 0 else second for month in range(m)])
        # Deterministic scheduled switches are predictable and are not news.
        news[:] = 0
    daily_month = np.repeat(np.arange(m), config.days_per_month)
    daily = np.empty((len(daily_month), n))
    latent_volatility = 0.0
    previous_daily = np.zeros(n)
    monthly_volatility = np.ones(m)
    for month in range(m):
        if config.scenario in {"S0", "S6"}:
            latent_volatility = np.clip(
                0.95 * latent_volatility + rng.normal(scale=0.15), -0.9, 0.9
            )
            monthly_volatility[month] = np.exp(latent_volatility)
        for day in range(config.days_per_month):
            innovation = bounded_shocks(rng, (n,), config.tail_probability, config.tail_scale)
            previous_daily = (
                operators[month] @ previous_daily
                + config.daily_volatility * monthly_volatility[month] * innovation
            )
            observed = previous_daily.copy()
            noise_scale = config.measurement_noise + (
                0.6 * config.daily_volatility if config.scenario == "S6" else 0
            )
            if noise_scale:
                measurement = bounded_shocks(rng, (n,), config.tail_probability, config.tail_scale)
                observed += noise_scale * (0.6 * measurement + 0.4 * measurement.mean())
            daily[month * config.days_per_month + day] = observed
    n_baseline = k if config.scenario == "S5" else min(3, k)
    baseline = bounded_shocks(rng, (m, n_baseline), config.tail_probability, config.tail_scale)
    # Asset sensitivities are dense linear combinations: no sparse-factor claim.
    economic_exposures = rng.normal(scale=0.035, size=(assets, k))
    baseline_exposures = rng.normal(scale=0.035, size=(assets, n_baseline))
    common_weak_loadings = rng.normal(
        scale=0.002 / np.sqrt(shock_dimension), size=(assets, shock_dimension)
    )
    idio_scale = rng.uniform(0.035, 0.07, assets)
    gross, sdf, premium = np.empty((m, assets)), np.empty(m), np.empty((m, assets))
    price_loadings = np.empty((m, assets, k))
    zero_price = config.scenario in {"S0", "S4", "S7"}
    for month in range(m):
        projected = news_map.T @ month_bases[month]
        norms = np.linalg.norm(projected, axis=0)
        economic_shock_basis = np.divide(
            projected, norms[None], out=np.zeros_like(projected), where=norms[None] > 0
        )
        log_loading = economic_exposures @ economic_shock_basis.T + common_weak_loadings
        sdf_news = news_map.T @ gradients[month]
        sdf_news_norm = np.linalg.norm(sdf_news)
        if sdf_news_norm > 0 and not zero_price:
            sdf_news = config.risk_price * config.price_multiplier * sdf_news / sdf_news_norm
        else:
            sdf_news *= 0
        if config.scenario == "S5":
            # Exactly the same realized news coordinates are already observable.
            baseline[month] = shocks[month, :n_baseline]
            common_loading = log_loading + baseline_exposures @ np.eye(shock_dimension)[:n_baseline]
            common_sdf = sdf_news.copy()
            common_sdf[:n_baseline] += 0.02
            common_shock = shocks[month]
        else:
            common_loading = np.column_stack([log_loading, baseline_exposures])
            common_sdf = np.r_[sdf_news, np.repeat(0.02, n_baseline)]
            common_shock = np.r_[shocks[month], baseline[month]]

        def log_mgf(x):
            """Implement the `log_mgf` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param x: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            return bounded_log_mgf(x, config.tail_probability, config.tail_scale)

        sdf_normalization = log_mgf(-common_sdf).sum()
        # Independent exact conditional integration; never sample-normalize R.
        mu = (
            config.risk_free_log_monthly
            + sdf_normalization
            - log_mgf(common_loading - common_sdf[None]).sum(axis=1)
            - log_mgf(idio_scale)
        )
        idiosyncratic = bounded_shocks(rng, (assets,), config.tail_probability, config.tail_scale)
        gross[month] = np.exp(mu + common_loading @ common_shock + idio_scale * idiosyncratic)
        sdf[month] = np.exp(
            -config.risk_free_log_monthly - common_sdf @ common_shock - sdf_normalization
        )
        premium[month] = np.exp(
            mu + log_mgf(common_loading).sum(axis=1) + log_mgf(idio_scale)
        ) - np.exp(config.risk_free_log_monthly)
        price_loadings[month] = economic_exposures
    rf = np.repeat(np.exp(config.risk_free_log_monthly), m)
    split = assets // 2
    metadata: dict[str, Any] = {
        "scenario": config.scenario,
        "description": SCENARIOS[config.scenario],
        "scope": "linked_positive_SDF_payoff_layer_A_and_TVP_VAR_measurement_layer_B",
        "not_implemented": "recursive_cashflow_equilibrium_layer_C_and_return_projection_oracle",
        "functional": "ideal_H_t(a)=sum_j w_j(t)*sin(v_j(t).T@(a-base))/sqrt(k); w_j(t)=1+modulation*sin(2*pi*t/(13+6*j))",
        "functional_warning": "S2 ideal restriction is designed; not proof propagation sensitivity is low rank",
        "operator_vectorization": "column_major_F",
        "operator_month_convention": "A[t] generates days in month t; u[t]=state[t]-rho*state[t-1]",
        "economic_time_convention": "g[t] evaluated at predictable rho*state[t-1]; payoff month t uses u[t]; current functional basis schedule is predictable",
        "tail_distribution": "bounded_symmetric_two_amplitude_variance_one",
        "conditional_E_m": float(np.exp(-config.risk_free_log_monthly)),
        "conditional_E_mR": 1.0,
        "pricing_normalization": "exact_conditional_log_mgf_not_same_sample",
        "donor_test_ids_disjoint": True,
        "max_operator_norm": float(np.max(np.linalg.norm(operators, ord=2, axis=(1, 2)))),
        "baseline_spans_news": config.scenario == "S5",
        "sensitivity_rotates": config.scenario == "S3",
        "measurement_noise_is_distinct_from_true_state_news": True,
    }
    if config.scenario == "S7":
        first, second = noncommuting_pair(n)
        state, weights = np.arange(1, n + 1, dtype=float), np.ones(n) / n
        path_a, path_b = np.array([first, second]), np.array([second, first])
        frozen = np.repeat(((first + second) / 2)[None], 2, axis=0)
        metadata.update(
            {
                "commutator_frobenius": float(np.linalg.norm(first @ second - second @ first)),
                "spectrum_max_error": float(
                    np.max(
                        np.abs(
                            np.sort(np.linalg.eigvalsh(first)) - np.sort(np.linalg.eigvalsh(second))
                        )
                    )
                ),
                "ordered_AB_value": ordered_propagation(path_a, state, weights),
                "ordered_BA_value": ordered_propagation(path_b, state, weights),
                "same_frozen_value": ordered_propagation(frozen, state, weights),
                "ordering_is_diagnostic_not_a_priced_innovation": True,
            }
        )
    return SimulationWorld(
        config,
        daily,
        daily_month,
        gross[:, :split],
        gross[:, split:],
        gross[:, :split] - rf[:, None],
        gross[:, split:] - rf[:, None],
        operators,
        news,
        gradients,
        basis,
        baseline,
        sdf,
        rf,
        premium,
        metadata,
        function_values,
        price_loadings,
    )


def oracle_metrics(world: SimulationWorld) -> dict[str, Any]:
    """Truth-side diagnostics, explicitly separate from fitted-estimator recovery."""
    training_stop = int(0.45 * world.config.n_months)
    basis = world.truth_basis
    gradients = world.true_gradients
    projection = gradients @ basis @ basis.T
    total = float(np.sum(gradients**2))
    test = gradients[training_stop:]
    retained = float(np.sum((test @ basis) ** 2) / np.sum(test**2))
    coefficient_covariance = np.cov(world.true_news.T)
    coefficient_eigenvalues = np.linalg.eigvalsh(coefficient_covariance)[::-1]
    gradients_eigenvalues = np.linalg.eigvalsh(gradients.T @ gradients / len(gradients))[::-1]
    valid_gradients = gradients[:training_stop][np.isfinite(gradients[:training_stop]).all(axis=1)]
    singular = np.linalg.svd(valid_gradients / np.sqrt(len(valid_gradients)), compute_uv=False)
    threshold = max(0.0, float(singular[0]) * 1e-8) if len(singular) else np.nan
    numerical_rank = int(np.sum(singular > threshold)) if len(singular) else 0
    configuration_cap = int(world.config.n_industries**2)
    execution_limit = int(
        min(configuration_cap, gradients.shape[1], len(valid_gradients), numerical_rank)
    )
    dimension_manifest = {
        "branch": world.config.scenario,
        "n_industries": int(world.config.n_industries),
        "n_parameters": int(gradients.shape[1]),
        "n_gradient_columns": int(training_stop),
        "n_valid_gradient_columns": int(len(valid_gradients)),
        "rank_threshold": threshold,
        "numerical_rank": numerical_rank,
        "configuration_cap": configuration_cap,
        "execution_limit": execution_limit,
        "truncated_by": (
            "configuration_cap"
            if execution_limit == configuration_cap
            else "n_gradient_columns_or_numerical_rank"
            if execution_limit < configuration_cap
            else "none"
        ),
        "singular_values": singular.tolist(),
        "executed_candidates": list(range(1, execution_limit + 1)),
        "integer_grid_complete": True,
    }
    return {
        "scope": "oracle_diagnostics_not_estimated_pipeline_or_inference",
        "true_sensitivity_retained": 1 - float(np.sum((gradients - projection) ** 2)) / total,
        "true_fixed_basis_future_retained": retained,
        "true_coefficient_news_variance": float(np.trace(coefficient_covariance)),
        "true_coefficient_eigenvalues": coefficient_eigenvalues,
        "true_sensitivity_eigenvalues": gradients_eigenvalues,
        "empirical_euler_max_abs": float(
            np.max(
                np.abs(
                    (
                        world.true_sdf[:, None]
                        * np.column_stack([world.monthly_donor, world.monthly_test])
                    ).mean(axis=0)
                    - 1
                )
            )
        ),
        "empirical_euler_note": "finite sample moment deviation; analytic conditional population error is zero",
        "analytic_euler_error": 0.0,
        "world_metadata": world.metadata,
        "dimension_manifest": dimension_manifest,
    }


def _write_dimension_manifests(destination: Path) -> None:
    """Collect per-scenario, per-replicate dimension ledgers from checkpoints."""
    rows: list[dict[str, Any]] = []
    for path in sorted(destination.glob("*/replicate_*.json")):
        record = json.loads(path.read_text())
        manifest = record.get("result", {}).get("dimension_manifest")
        if not isinstance(manifest, dict):
            continue
        row = {
            "scenario": record.get("scenario"),
            "replicate": record.get("replicate"),
            **{key: value for key, value in manifest.items() if key != "singular_values"},
            "singular_values": json.dumps(manifest.get("singular_values", [])),
            "executed_candidates": json.dumps(manifest.get("executed_candidates", [])),
        }
        rows.append(row)
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / "dimension_grid_manifest.csv", index=False)
    summary = (
        frame.groupby("scenario", as_index=False)
        .agg(
            replicates=("replicate", "count"),
            min_n_valid_gradient_columns=("n_valid_gradient_columns", "min"),
            max_n_valid_gradient_columns=("n_valid_gradient_columns", "max"),
            min_numerical_rank=("numerical_rank", "min"),
            max_numerical_rank=("numerical_rank", "max"),
            min_execution_limit=("execution_limit", "min"),
            max_execution_limit=("execution_limit", "max"),
        )
    )
    summary.to_csv(destination / "dimension_grid_summary.csv", index=False)


@dataclass(frozen=True)
class MonteCarloPlan:
    """Structured record or service object for the MonteCarloPlan stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    scenarios: tuple[str, ...] = tuple(SCENARIOS)
    n_replicates: int = 2
    seed: int = 42
    workers: int = 1
    blas_threads: int = 1
    max_memory_gib: float | None = None
    max_failure_fraction: float = 0.05
    wall_time_minutes: float | None = None
    min_free_disk_gib: float | None = None
    artifact_retention: str = "checkpoint"
    replicate_start: int = 0


def _one_replicate(
    config: SimulationConfig,
    scenario: str,
    replicate: int,
    plan: MonteCarloPlan,
    pipeline: Callable[[SimulationWorld], Mapping[str, Any]],
) -> dict[str, Any]:
    """Implement the `_one_replicate` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :param scenario: Input argument used by this operation.
    :param replicate: Input argument used by this operation.
    :param plan: Input argument used by this operation.
    :param pipeline: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    started = time.perf_counter()
    scenario_id = list(SCENARIOS).index(scenario)
    rng = replicate_rng(plan.seed, replicate, stream=10 + scenario_id)
    try:
        with threadpool_limits(limits=plan.blas_threads):
            # Downstream adapters also use config.seed for nuisance factors.
            # Give them the same replicate address as the independently drawn world.
            adapter_seed = int(
                replicate_rng(plan.seed, replicate, stream=100 + scenario_id).integers(0, 2**32)
            )
            world = simulate_world(replace(config, scenario=scenario, seed=adapter_seed), rng)
            if hasattr(pipeline, "run_replicate"):
                results = dict(pipeline.run_replicate(world, scenario, replicate))
            else:
                results = dict(pipeline(world))
        return {
            "scenario": scenario,
            "replicate": replicate,
            "status": "ok",
            "randomness": {
                "seed": plan.seed,
                "replicate": replicate,
                "dgp_stream": 10 + scenario_id,
                "adapter_stream": 100 + scenario_id,
                "adapter_seed": adapter_seed,
                "configuration": asdict(world.config),
            },
            "result": results,
            "seconds": time.perf_counter() - started,
        }
    except Exception as error:  # noqa: BLE001 -- preserve every failed statistical replicate
        return {
            "scenario": scenario,
            "replicate": replicate,
            "status": "failed",
            "error": repr(error),
            "traceback": traceback.format_exc(),
            "seconds": time.perf_counter() - started,
        }


def approximate_replica_memory_gib(config: SimulationConfig) -> float:
    """Conservative A/B arrays + generated covariance/workspace estimate.

    An estimator callback can use more memory. Actual RSS profiling is required
    for authorizing the full run; do not treat this array estimate as measured.
    """
    p = config.n_industries**2
    m = config.n_months
    doubles = (
        12 * p**2
        + 10 * m * p
        + 6 * m * config.n_assets
        + 4 * m * config.days_per_month * config.n_industries
    )
    return max(0.05, doubles * 8 / 2**30)


def run_monte_carlo(
    config: SimulationConfig,
    plan: MonteCarloPlan,
    output_dir: str | Path,
    pipeline: Callable[[SimulationWorld], Mapping[str, Any]] = oracle_metrics,
) -> dict[str, Any]:
    """Run independent seed-addressable worlds with exclusive output ownership."""
    with output_lock(output_dir):
        return _run_monte_carlo(config, plan, output_dir, pipeline)


def _run_monte_carlo(
    config: SimulationConfig,
    plan: MonteCarloPlan,
    output_dir: str | Path,
    pipeline: Callable[[SimulationWorld], Mapping[str, Any]] = oracle_metrics,
) -> dict[str, Any]:
    """Bounded-worker streaming jobs; atomic checkpoints include every failure.

    Independent SeedSequences make sequential, parallel and resumed runs equal.
    Only at most workers tasks are in flight; completed worlds are discarded.
    The registered 8x1000 campaign is never the default. Nested bootstrap is not
    silently performed inside this driver. Callback identity is recorded.
    """
    config.validate()
    if plan.n_replicates < 1 or plan.workers < 1 or plan.blas_threads < 1:
        raise ValueError("Positive replicate/worker/BLAS budgets required")
    if any(scenario not in SCENARIOS for scenario in plan.scenarios) or len(
        set(plan.scenarios)
    ) != len(plan.scenarios):
        raise ValueError("Scenarios must be unique registered labels")
    if plan.artifact_retention not in {"checkpoint", "compact", "full"}:
        raise ValueError("artifact_retention must be checkpoint, compact, or full")
    if not isinstance(plan.replicate_start, int) or plan.replicate_start < 0:
        raise ValueError("replicate_start must be a nonnegative integer")
    if not plan.scenarios or not 0 <= plan.max_failure_fraction <= 1:
        raise ValueError("Nonempty scenarios and a failure fraction in [0,1] required")
    validate_resources(
        {
            "workers": plan.workers,
            "blas_threads": plan.blas_threads,
            "memory_limit_gib": plan.max_memory_gib,
            "wall_time_minutes": plan.wall_time_minutes,
            "min_free_disk_gib": plan.min_free_disk_gib,
        }
    )
    check_free_disk(output_dir, plan.min_free_disk_gib)
    memory_estimate = approximate_replica_memory_gib(config)
    if plan.max_memory_gib is not None and memory_estimate * plan.workers > plan.max_memory_gib:
        raise ValueError("Estimated concurrent replica memory exceeds registered budget")
    destination = Path(output_dir)
    callback = pipeline if inspect.isfunction(pipeline) else type(pipeline)
    manifest = {
        "configuration": asdict(config),
        "plan": asdict(plan),
        "pipeline": f"{callback.__module__}.{callback.__qualname__}",
        "scope": "A_B_linked_not_equilibrium_C",
        "estimated_replica_gib": memory_estimate,
    }
    # Runtime concurrency may change on resume without altering statistical protocol.
    statistical_manifest = json.loads(json.dumps(manifest))
    for key in (
        "workers",
        "blas_threads",
        "max_memory_gib",
        "wall_time_minutes",
        "min_free_disk_gib",
        "artifact_retention",
    ):
        statistical_manifest["plan"].pop(key)
    manifest_path = destination / "mc_manifest.json"
    if manifest_path.exists():
        checkpoint_manifest = json.loads(manifest_path.read_text())
        saved_seeds = (
            checkpoint_manifest.get("configuration", {}).get("seed"),
            checkpoint_manifest.get("plan", {}).get("seed"),
        )
        expected_seeds = (config.seed, plan.seed)
        if saved_seeds != expected_seeds:
            raise ValueError("Resume random seed changed")
    atomic_json(manifest_path, statistical_manifest)
    atomic_json(destination / "mc_runtime.json", manifest)

    def checkpoint_complete(path: Path) -> bool:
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
        for scenario in plan.scenarios:
            for replicate in range(plan.replicate_start, plan.replicate_start + plan.n_replicates):
                path = destination / scenario / f"replicate_{replicate:05d}.json"
                if checkpoint_complete(path):
                    record = json.loads(path.read_text())
                    pipeline.finalize_replicate(record)
    tasks = deque(
        (scenario, replicate)
        for scenario in plan.scenarios
        for replicate in range(plan.replicate_start, plan.replicate_start + plan.n_replicates)
        if not checkpoint_complete(
            destination / scenario / f"replicate_{replicate:05d}.json"
        )
    )
    started = time.perf_counter()
    process = current_process()
    measured_peak_gib = 0.0
    stopped_reason = None
    pool_restarts = 0
    consecutive_pool_restarts_without_progress = 0
    last_broken_pool_tasks: list[tuple[str, int]] = []

    def budget_ok() -> bool:
        """Implement the `budget_ok` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        nonlocal measured_peak_gib, stopped_reason
        measured_peak_gib = max(measured_peak_gib, process_tree_rss_gib(process))
        if plan.max_memory_gib is not None and measured_peak_gib > plan.max_memory_gib:
            stopped_reason = "cooperative_rss_budget_reached"
        elif (
            plan.wall_time_minutes is not None
            and time.perf_counter() - started > 60 * plan.wall_time_minutes
        ):
            stopped_reason = "cooperative_wall_budget_reached"
        try:
            check_free_disk(destination, plan.min_free_disk_gib)
        except OSError:
            stopped_reason = "cooperative_disk_budget_reached"
        return stopped_reason is None

    def save(record: dict[str, Any]) -> None:
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param record: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        atomic_json(
            destination / record["scenario"] / f"replicate_{record['replicate']:05d}.json", record
        )
        if record["status"] == "ok" and hasattr(pipeline, "finalize_replicate"):
            pipeline.finalize_replicate(record)

    if plan.workers == 1:
        for scenario, replicate in tasks:
            if not budget_ok():
                break
            save(_one_replicate(config, scenario, replicate, plan, pipeline))
    elif budget_ok():
        # A formal campaign runs thousands of independently addressed jobs.
        # Occasional native-library worker exits must not abort the campaign;
        # every in-flight address is requeued before a fresh spawn pool starts.
        # Stop only after repeated pool failures with no durable progress, not
        # after a cumulative number of recoverable failures over the campaign.
        max_consecutive_pool_restarts_without_progress = 8
        spawn_context = get_context("spawn")
        while tasks and budget_ok():
            pool_broken = False
            records_saved_this_pool = 0
            with ProcessPoolExecutor(
                max_workers=plan.workers,
                mp_context=spawn_context,
                max_tasks_per_child=4,
            ) as executor:
                active = {}
                while tasks and len(active) < plan.workers:
                    task = tasks.popleft()
                    active[executor.submit(_one_replicate, config, *task, plan, pipeline)] = task
                while active and not pool_broken:
                    completed, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)
                    budget_ok()
                    for future in completed:
                        scenario, replicate = active.pop(future)
                        try:
                            record = future.result()
                        except BrokenProcessPool:
                            retry = [(scenario, replicate), *active.values()]
                            last_broken_pool_tasks = retry
                            for pending_future in active:
                                pending_future.cancel()
                            active.clear()
                            tasks.extendleft(reversed(retry))
                            pool_broken = True
                            break
                        except Exception as error:  # noqa: BLE001 -- preserve worker failure
                            record = {
                                "scenario": scenario,
                                "replicate": replicate,
                                "status": "failed_worker",
                                "error": repr(error),
                                "traceback": traceback.format_exc(),
                            }
                        save(record)
                        records_saved_this_pool += 1
                        if tasks and budget_ok():
                            task = tasks.popleft()
                            try:
                                active[
                                    executor.submit(
                                        _one_replicate, config, *task, plan, pipeline
                                    )
                                ] = task
                            except BrokenProcessPool:
                                tasks.appendleft(task)
                                last_broken_pool_tasks = [task, *active.values()]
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
    summary = summarize_monte_carlo(destination, plan=plan)
    _write_dimension_manifests(destination)
    budget_ok()
    summary["seconds_this_invocation"] = time.perf_counter() - started
    summary["checkpoint_peak_parent_plus_worker_rss_gib"] = measured_peak_gib
    summary["worker_pool_restarts"] = pool_restarts
    summary["consecutive_pool_restarts_without_progress"] = (
        consecutive_pool_restarts_without_progress
    )
    summary["last_broken_pool_tasks"] = [
        {"scenario": scenario, "replicate": replicate}
        for scenario, replicate in last_broken_pool_tasks
    ]
    summary["expected_replicates"] = len(plan.scenarios) * plan.n_replicates
    summary["replicates_per_scenario"] = plan.n_replicates
    summary["replicate_start"] = plan.replicate_start
    summary["scenarios"] = list(plan.scenarios)
    successful = summary["n_total"] - summary["n_failed"]
    summary["n_remaining"] = summary["expected_replicates"] - successful
    summary["status"] = (
        stopped_reason
        if stopped_reason is not None
        else "failure_gate_failed"
        if summary["n_failed"] / max(1, summary["n_total"]) > plan.max_failure_fraction
        else "incomplete_retryable"
        if summary["n_remaining"]
        else "completed_not_automatically_calibrated"
    )
    atomic_json(destination / "mc_summary.json", summary)
    return summary


def summarize_monte_carlo(
    output_dir: str | Path, *, plan: MonteCarloPlan | None = None
) -> dict[str, Any]:
    """Streaming scalar summaries with explicit failed-rep denominator."""
    destination = Path(output_dir)
    by_scenario: dict[str, Any] = {}
    count, failed = 0, 0
    scenarios = plan.scenarios if plan is not None else SCENARIOS
    first = plan.replicate_start if plan is not None else None
    last = first + plan.n_replicates if plan is not None else None
    for scenario in scenarios:
        scalar_samples: dict[str, list[float]] = {}
        scenario_total, scenario_failed = 0, 0
        for path in sorted((destination / scenario).glob("replicate_*.json")):
            suffix = path.stem.removeprefix("replicate_")
            if not suffix.isdigit():
                continue
            replicate = int(suffix)
            if first is not None and not first <= replicate < last:
                continue
            record = json.loads(path.read_text())
            count += 1
            scenario_total += 1
            if record["status"] != "ok":
                failed += 1
                scenario_failed += 1
                continue
            for key, value in record["result"].items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and np.isfinite(value)
                ):
                    scalar_samples.setdefault(key, []).append(float(value))
        if scenario_total:
            by_scenario[scenario] = {
                "n_total": scenario_total,
                "n_failed": scenario_failed,
                "conditional_successful_rep_metrics": {
                    key: {
                        "mean": float(np.mean(values)),
                        "mcse_mean": float(np.std(values, ddof=1) / np.sqrt(len(values)))
                        if len(values) > 1
                        else None,
                        "n_finite": len(values),
                    }
                    for key, values in scalar_samples.items()
                },
            }
    return {
        "n_total": count,
        "n_failed": failed,
        "by_scenario": by_scenario,
        "warning": "Tiny audit is not size, coverage or power calibration; failures remain in denominator",
    }


def profiling_projection(
    seconds_per_pipeline: float, *, workers: int = 1, measured_peak_rss_gib: float | None = None
) -> dict[str, Any]:
    """Explicit budget projection for 8*500 MC and separate 1000 bootstrap runs."""
    if seconds_per_pipeline <= 0 or workers < 1:
        raise ValueError("Positive measured duration and worker count required")
    return {
        "measured_seconds_per_pipeline": seconds_per_pipeline,
        "workers": workers,
        "monte_carlo_pipelines": 8000,
        "bootstrap_pipelines_separate": 1000,
        "mc_cpu_hours": 8000 * seconds_per_pipeline / 3600,
        "bootstrap_cpu_hours": 1000 * seconds_per_pipeline / 3600,
        "ideal_mc_wall_hours": 8000 * seconds_per_pipeline / (3600 * workers),
        "ideal_bootstrap_wall_hours": 1000 * seconds_per_pipeline / (3600 * workers),
        "measured_peak_rss_gib": measured_peak_rss_gib,
        "estimated_concurrent_rss_gib": None
        if measured_peak_rss_gib is None
        else workers * measured_peak_rss_gib,
        "warning": "Wall projections omit scheduling/I-O and are not measured campaign runtimes; no nested 8000x1000 run",
    }
