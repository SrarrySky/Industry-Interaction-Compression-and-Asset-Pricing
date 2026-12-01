"""Independent algebra checks and bounded full-news execution (no compression)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.core.runtime import current_process
from src.models.pricing import (
    PricingConfig,
    _beta_diagnostics,
    estimate_betas,
    euler_weight,
    evaluate_pricing,
    fit_linear_sdf,
)


def _market(factor_count: int, months: int = 124):
    """Build the controlled fixture required by `_market`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param factor_count: Input argument used by this operation.
    :param months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1957 + factor_count)
    index = pd.period_range("1990-01", periods=months, freq="M").to_timestamp("M")
    factors = pd.DataFrame(
        rng.normal(0.002, 0.03, (months, factor_count)),
        index=index,
        columns=[f"f{i}" for i in range(factor_count)],
    )
    donor = pd.DataFrame(
        rng.normal(0.004, 0.04, (months, 49)),
        index=index,
        columns=[f"d{i}" for i in range(49)],
    )
    test = pd.DataFrame(
        rng.normal(0.004, 0.04, (months, 25)),
        index=index,
        columns=[f"t{i}" for i in range(25)],
    )
    rf = pd.Series(rng.uniform(0.0005, 0.003, months), index=index)
    state = pd.Series(rng.normal(size=months), index=index)
    return donor, test, factors, rf, state


def _primal_reference(donor, factors, rf, state, ridge):
    """Original full KKT, assembled independently from the public inputs."""
    h = [np.ones(len(factors))]
    if state is not None:
        h.append(state.to_numpy())
    h.extend(-factors.to_numpy().T)
    if state is not None:
        # f0 is the traditional factor, so it has no state interaction.
        h.extend(-(factors.iloc[:, 1:].to_numpy() * state.to_numpy()[:, None]).T)
    h = np.column_stack(h)
    instruments = np.ones((len(factors), 1))
    if state is not None:
        instruments = np.column_stack([instruments, state])
    payoffs = np.column_stack(
        [np.column_stack([(1 + rf) * z, donor.to_numpy() * z[:, None]]) for z in instruments.T]
    )
    scale = np.maximum(np.sqrt(np.mean(h**2, axis=0)), 1e-12)
    a = payoffs.T @ (h / scale) / len(h)
    anchor = np.zeros(payoffs.shape[1], dtype=bool)
    anchor[:: donor.shape[1] + 1] = True
    c, d = a[anchor], a[~anchor]
    target = instruments.mean(axis=0)
    weight = euler_weight(payoffs[:, ~anchor])
    penalty = np.diag(np.r_[0.0, np.full(h.shape[1] - 1, ridge)])
    objective = d.T @ weight @ d + penalty
    kkt = np.block([[objective, c.T], [c, np.zeros((len(target), len(target)))]])
    solution = np.linalg.lstsq(kkt, np.r_[np.zeros(h.shape[1]), target], rcond=1e-12)[0]
    return solution[: h.shape[1]] / scale, scale, objective, c, target


@pytest.mark.parametrize("factor_count", [20, 144])
@pytest.mark.parametrize("conditional", [False, True])
def test_dual_sdf_matches_original_primal_coefficients_objective_and_anchors(
    factor_count, conditional
):
    """Verify the registered contract `test_dual_sdf_matches_original_primal_coefficients_objective_and_anchors` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param factor_count: Input argument used by this operation.
    :param conditional: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    donor, _, factors, rf, state = _market(factor_count)
    state = state if conditional else None
    with threadpool_limits(limits=1):
        theta, diagnostics = fit_linear_sdf(
            donor, factors, rf, state, traditional_columns=["f0"], min_obs=96
        )
        reference, scale, objective, c, target = _primal_reference(donor, factors, rf, state, 0.001)
    np.testing.assert_allclose(theta, reference, rtol=2e-8, atol=2e-9)
    solution, original = theta.to_numpy() * scale, reference * scale
    assert solution @ objective @ solution == pytest.approx(
        original @ objective @ original, rel=2e-10, abs=1e-13
    )
    np.testing.assert_allclose(c @ solution, target, rtol=0, atol=1e-10)
    assert diagnostics["sdf_anchor_max_abs"] < 1e-10


def test_redundant_conditional_anchors_and_zero_ridge_keep_original_estimator():
    """Verify the registered contract `test_redundant_conditional_anchors_and_zero_ridge_keep_original_estimator` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, factors, rf, state = _market(20)
    for ridge in (0.0, 0.001):
        for instrument in (state, state * 0 + 1):
            with threadpool_limits(limits=1):
                theta, _ = fit_linear_sdf(
                    donor, factors, rf, instrument, ["f0"], ridge=ridge, min_obs=96
                )
                reference, _, _, _, _ = _primal_reference(donor, factors, rf, instrument, ridge)
            np.testing.assert_allclose(theta, reference, rtol=2e-7, atol=2e-8)


def _scalar_beta_reference(returns, factors, min_obs, ridge):
    """Build the controlled fixture required by `_scalar_beta_reference`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param returns: Input argument used by this operation.
    :param factors: Input argument used by this operation.
    :param min_obs: Input argument used by this operation.
    :param ridge: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    beta = np.full((returns.shape[1], factors.shape[1]), np.nan)
    alpha = np.full(returns.shape[1], np.nan)
    counts = np.zeros(returns.shape[1], dtype=int)
    for j in range(returns.shape[1]):
        x, y = factors.to_numpy(), returns.iloc[:, j].to_numpy()
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        counts[j] = valid.sum()
        if counts[j] < max(min_obs, 3 if ridge else factors.shape[1] + 2):
            continue
        x, y = x[valid], y[valid]
        if (np.std(x, axis=0) < 1e-12).any():
            continue
        xm, ym = x.mean(axis=0), y.mean()
        scale = np.maximum(np.sqrt(np.mean((x - xm) ** 2, axis=0)), 1e-12)
        z = (x - xm) / scale
        if ridge and z.shape[1] > len(z):
            coefficients = (
                z.T @ np.linalg.solve(z @ z.T / len(z) + ridge * np.eye(len(z)), y - ym) / len(z)
            )
        else:
            gram = z.T @ z / len(z) + ridge * np.eye(z.shape[1])
            rhs = z.T @ (y - ym) / len(z)
            coefficients = (
                np.linalg.solve(gram, rhs) if ridge else np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]
            )
        beta[j] = coefficients / scale
        alpha[j] = ym - xm @ beta[j]
    return beta, alpha, counts


@pytest.mark.parametrize("factor_count,ridge", [(10, 0.0), (10, 0.001), (144, 0.001)])
def test_batched_betas_match_scalar_with_distinct_missing_month_groups(factor_count, ridge):
    """Verify the registered contract `test_batched_betas_match_scalar_with_distinct_missing_month_groups` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param factor_count: Input argument used by this operation.
    :param ridge: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    donor, _, factors, _, _ = _market(factor_count, months=84)
    donor.iloc[2:7, 0:12] = np.nan
    donor.iloc[12:21, 12:25] = np.nan
    donor.iloc[:70, 25] = np.nan
    factors.iloc[40:42, 0] = np.nan
    with threadpool_limits(limits=1):
        result = estimate_betas(donor, factors, min_obs=36, ridge=ridge)
        reference = _scalar_beta_reference(donor, factors, 36, ridge)
    for actual, expected in zip(result, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10, equal_nan=True)


def test_woodbury_precision_diagonal_matches_full_regularized_inverse():
    """Verify the registered contract `test_woodbury_precision_diagonal_matches_full_regularized_inverse` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    _, _, factors, _, _ = _market(144, months=40)
    beta = pd.DataFrame(np.ones((8, 144)), columns=factors.columns)
    with threadpool_limits(limits=1):
        diagnostics = _beta_diagnostics(beta, factors)
        x = factors.to_numpy() - factors.to_numpy().mean(axis=0)
        scale = np.sqrt(np.mean(x**2, axis=0))
        z = x / scale
        precision = np.linalg.inv(z.T @ z / len(z) + 1e-8 * np.eye(144))
    expected = np.maximum(1 / np.diag(precision) - 1e-8, 0) * scale**2
    actual = [diagnostics[f"factor_conditional_variance:{name}"] for name in factors]
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-18)


@pytest.mark.parametrize("conditional", [False, True])
def test_full_2401_factor_design_runs_four_origins_with_bounded_resources(conditional):
    """Use all 2,401 coordinates; profile four origins, never the full sample."""
    donor, test, factors, rf, state = _market(2401)
    process = current_process()
    baseline_rss = process.memory_info().rss
    peak_rss = [baseline_rss]
    stop = threading.Event()

    def monitor():
        """Build the controlled fixture required by `monitor`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        while not stop.wait(0.005):
            peak_rss[0] = max(peak_rss[0], process.memory_info().rss)

    sampler = threading.Thread(target=monitor, daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            result = evaluate_pricing(
                donor,
                test,
                factors,
                rf,
                state if conditional else None,
                evaluation_start=factors.index[-4],
                traditional_columns=["f0"],
                config=PricingConfig(conditional=conditional),
            )
    finally:
        stop.set()
        sampler.join()
    elapsed = time.perf_counter() - started
    incremental_mib = (peak_rss[0] - baseline_rss) / 1024**2
    print(
        f"ALLNEWS p=2401 conditional={conditional} origins=4 "
        f"elapsed={elapsed:.3f}s incremental_peak_rss={incremental_mib:.1f}MiB"
    )
    assert result.sdf_parameters.shape == (4, 4803 if conditional else 2402)
    assert (result.diagnostics.sdf_fit_status == "fitted").all()
    assert result.diagnostics.sdf_anchor_max_abs.max() < 1e-9
    assert np.isfinite(result.predictions).all().all()
    # Generous ceilings tolerate CI hardware; a p^2 KKT/precision path breaches
    # these through ~800 MiB of conditional-design matrices before factorization.
    assert incremental_mib < 256
    assert elapsed < 60
