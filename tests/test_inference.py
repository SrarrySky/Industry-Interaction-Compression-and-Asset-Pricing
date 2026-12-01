"""Regression tests for the test inference component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.experiments.bootstrap_pipeline import (
    FACTOR_COLUMNS,
    _complete_factors_for_sampler,
    _complete_monthly_returns_for_sampler,
)
from src.experiments.inference import (
    FULL_PIPELINE_STAGES,
    BootstrapProtocol,
    DailyMonthlyBundle,
    alpha_hac,
    equivalence_tost,
    fit_joint_innovation_sampler,
    full_pipeline_bootstrap,
    hac_long_run_covariance,
    hac_mean,
    holm_adjust,
    monte_carlo_rate,
    moving_block_indices,
    paired_pricing_basic_inference,
    paired_pricing_noninferiority,
    pricing_rmse,
    replicate_rng,
    simultaneous_max_stat_interval,
    wald_test,
)


def test_hac_accounts_for_serial_dependence():
    """Verify the registered contract `test_hac_accounts_for_serial_dependence` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(421)
    process = np.zeros(20000)
    innovations = rng.normal(size=len(process))
    for t in range(1, len(process)):
        process[t] = 0.65 * process[t - 1] + innovations[t]
    hac = hac_long_run_covariance(process, lags=50)[0, 0]
    population = 1 / (1 - 0.65) ** 2
    assert abs(hac / population - 1) < 0.20
    assert hac > 3 * hac_long_run_covariance(process, lags=0)[0, 0]


def test_conditional_hac_null_size_broad_monte_carlo_interval():
    # This tests a primitive under iid observations, not the generated chain.
    """Verify the registered contract `test_conditional_hac_null_size_broad_monte_carlo_interval` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(773)
    rejected = sum(hac_mean(rng.normal(size=240), lags=0).p_value[0] < 0.05 for _ in range(600))
    interval = monte_carlo_rate(rejected, 600)
    assert 0.02 < interval["rate"] < 0.09


def test_wald_refuses_rank_deficient_claim():
    """Verify the registered contract `test_wald_refuses_rank_deficient_claim` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    result = wald_test([0.01, 0.01], [[1, 1], [1, 1]])
    assert result["status"] == "weak_or_rank_deficient"
    assert result["p_value"] is None


def test_holm_preserves_missing_family_member():
    """Verify the registered contract `test_holm_preserves_missing_family_member` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    values = holm_adjust([0.01, 0.04, np.nan, 0.02])
    np.testing.assert_allclose(values[[0, 1, 3]], [0.04, 0.08, 0.06])
    assert np.isnan(values[2])


def test_equivalence_requires_precision_and_family_bound():
    """Verify the registered contract `test_equivalence_requires_precision_and_family_bound` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    precise = equivalence_tost(np.zeros(5), np.repeat(0.0001, 5))
    imprecise = equivalence_tost(np.zeros(5), np.repeat(0.001, 5))
    assert precise["all_equivalent_simultaneous"]
    assert not imprecise["all_equivalent_simultaneous"]
    assert np.all(precise["simultaneous_upper"] > precise["single_tost_upper"])


def test_alpha_hac_detects_precise_alpha_and_rejects_collinear_design():
    """Verify the registered contract `test_alpha_hac_detects_precise_alpha_and_rejects_collinear_design` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(912)
    factor = rng.normal(scale=0.03, size=(1000, 2))
    returns = 0.002 + factor @ np.array([0.8, -0.3]) + rng.normal(scale=0.004, size=1000)
    result = alpha_hac(returns, factor)
    assert abs(result["alpha"][0] - 0.002) < 0.0004
    with pytest.raises(ValueError, match="unidentified"):
        alpha_hac(returns, np.column_stack([factor[:, 0], factor[:, 0]]))


def test_paired_rmse_averages_assets_before_squaring():
    """Verify the registered contract `test_paired_rmse_averages_assets_before_squaring` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    residual = np.array([[1, -1], [-1, 1], [0, 0]], dtype=float)
    assert pricing_rmse(residual) == 0
    assert np.sqrt(np.mean(residual**2)) > 0
    result = paired_pricing_noninferiority(
        residual, residual, n_bootstrap=99, block_length=1, tolerance=0.0005
    )
    assert result["difference_monthly_decimal"] == 0
    assert np.all(result["bootstrap_draws"] == 0)
    assert result["noninferior"]
    assert "excludes_training" in result["scope"]


def test_replicate_rng_schedule_independence():
    """Verify the registered contract `test_replicate_rng_schedule_independence` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    expected = replicate_rng(2026, 23, 4).normal(size=10)
    replicate_rng(2026, 24, 4).normal(size=100)
    np.testing.assert_array_equal(expected, replicate_rng(2026, 23, 4).normal(size=10))
    assert not np.array_equal(expected, replicate_rng(2026, 23, 5).normal(size=10))


def test_vectorized_paired_bootstrap_preserves_scalar_draws():
    """Verify the registered contract `test_vectorized_paired_bootstrap_preserves_scalar_draws` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(17)
    left = rng.normal(size=(36, 7))
    right = rng.normal(size=(36, 7))
    result = paired_pricing_basic_inference(
        left,
        right,
        block_length=6,
        n_bootstrap=19,
        seed=42,
    )
    reference_rng = np.random.default_rng(42)
    reference = []
    for _ in range(19):
        index = moving_block_indices(len(left), 6, reference_rng)
        reference.append(pricing_rmse(left[index]) - pricing_rmse(right[index]))
    np.testing.assert_allclose(result["bootstrap_draws"], reference, rtol=1e-13, atol=1e-15)


def test_bootstrap_records_failed_fixed_factor_only_and_resumes(tmp_path):
    """Verify the registered contract `test_bootstrap_records_failed_fixed_factor_only_and_resumes` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    calls = []

    def sampler(rng):
        """Build the controlled fixture required by `sampler`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return rng.normal(size=5)

    def incomplete(data, rng):
        """Build the controlled fixture required by `incomplete`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param data: Input argument used by this operation.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        calls.append(1)
        return {"reestimated_stages": ["betas", "sdf"], "value": float(data.mean())}

    protocol = BootstrapProtocol(n_replicates=3)
    context = {"synthetic_model": "iid_standard_normal_v1", "config": "five_observations"}
    result = full_pipeline_bootstrap(
        sampler, incomplete, tmp_path, protocol, registered_context=context
    )
    assert result["n_failed"] == 3
    assert result["status"] == "failure_gate_failed"
    assert len(calls) == 3
    full_pipeline_bootstrap(sampler, incomplete, tmp_path, protocol, registered_context=context)
    assert len(calls) == 6
    record = json.loads((tmp_path / "bootstrap_00000.json").read_text())
    assert "Incomplete bootstrap stages" in record["error"]
    with pytest.raises(ValueError, match="random seed changed"):
        full_pipeline_bootstrap(
            # Deliberately differ from the registered default seed (42) to
            # verify that an incompatible checkpoint cannot be resumed.
            sampler,
            incomplete,
            tmp_path,
            replace(protocol, seed=43),
            registered_context=context,
        )


def test_bootstrap_target_count_changes_preserve_addressed_checkpoints(tmp_path):
    """Verify the registered contract `test_bootstrap_target_count_changes_preserve_addressed_checkpoints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    calls = []

    def sampler(rng):
        """Build the controlled fixture required by `sampler`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return rng.normal(size=3)

    def complete(data, rng):
        """Build the controlled fixture required by `complete`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param data: Input argument used by this operation.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        calls.append(1)
        return {
            "reestimated_stages": sorted(FULL_PIPELINE_STAGES),
            "mean": float(data.mean()),
        }

    context = {"synthetic_model": "target_count_resume_v1"}
    full_pipeline_bootstrap(
        sampler,
        complete,
        tmp_path,
        BootstrapProtocol(n_replicates=3),
        registered_context=context,
    )
    full_pipeline_bootstrap(
        sampler,
        complete,
        tmp_path,
        BootstrapProtocol(n_replicates=3),
        registered_context={"synthetic_model": "changed_by_human", "config": "ignored"},
    )
    assert len(calls) == 3
    reduced = full_pipeline_bootstrap(
        sampler,
        complete,
        tmp_path,
        BootstrapProtocol(n_replicates=2),
        registered_context=context,
    )
    assert len(calls) == 3
    assert reduced["n_replicates"] == 2
    expanded = full_pipeline_bootstrap(
        sampler,
        complete,
        tmp_path,
        BootstrapProtocol(n_replicates=4),
        registered_context=context,
    )
    assert len(calls) == 4
    assert expanded["n_replicates"] == 4


def test_complete_bootstrap_is_still_labeled_uncalibrated(tmp_path):
    """Verify the registered contract `test_complete_bootstrap_is_still_labeled_uncalibrated` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    result = full_pipeline_bootstrap(
        lambda rng: rng.normal(size=10),
        lambda data, rng: {"reestimated_stages": sorted(FULL_PIPELINE_STAGES), "mean": data.mean()},
        tmp_path,
        BootstrapProtocol(n_replicates=2),
        registered_context={"iid_normal_size": 10},
    )
    assert result["n_failed"] == 0
    assert result["calibration_status"] == "uncalibrated_no_coverage_claim"


def test_maxstat_uses_joint_family_rather_than_separate_percentiles():
    """Verify the registered contract `test_maxstat_uses_joint_family_rather_than_separate_percentiles` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(534)
    draws = rng.normal(size=(5000, 5))
    result = simultaneous_max_stat_interval(np.zeros(5), np.ones(5), draws)
    assert result["critical_max_stat"] > 2.3
    assert np.all(result["upper"] > 1.96)
    assert "requires_world_specific" in result["scope"]


def test_custom_sampler_requires_registered_model_context(tmp_path):
    """Verify the registered contract `test_custom_sampler_requires_registered_model_context` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with pytest.raises(ValueError, match="registered_context"):
        full_pipeline_bootstrap(
            lambda rng: rng.normal(size=10),
            lambda x, rng: {},
            tmp_path,
            BootstrapProtocol(n_replicates=1),
        )


def test_fitted_joint_sampler_preserves_pairing_and_time_positions():
    """Verify the registered contract `test_fitted_joint_sampler_preserves_pairing_and_time_positions` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(44)
    months, days = 60, 5
    daily = rng.normal(scale=0.01, size=(months * days, 3))
    common = daily.reshape(months, days, 3).mean(axis=1)[:, 0]
    donor = np.exp(0.002 + common[:, None] + rng.normal(scale=0.01, size=(months, 2)))
    # Exact paired asset relations must survive joint log-return resampling.
    bundle = DailyMonthlyBundle(
        daily, np.repeat(np.arange(months), days), donor, donor.copy(), common[:, None]
    )
    sampler = fit_joint_innovation_sampler(bundle, block_length=6)
    generated = sampler(np.random.default_rng(821))
    np.testing.assert_array_equal(generated.daily_month, bundle.daily_month)
    np.testing.assert_allclose(generated.donor_gross, generated.test_gross, atol=1e-13)
    assert np.isfinite(generated.daily_returns).all()
    assert np.all(generated.donor_gross > 0)
    assert not np.array_equal(generated.daily_returns, bundle.daily_returns)


def test_sampler_completion_preserves_observations_and_returns_mask():
    """Verify the registered contract `test_sampler_completion_preserves_observations_and_returns_mask` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(20261028)
    months = pd.period_range("2000-01", periods=24, freq="M")
    factors = pd.DataFrame(
        rng.normal(scale=0.02, size=(24, 6)), index=months, columns=FACTOR_COLUMNS
    )
    returns = pd.DataFrame(rng.normal(scale=0.03, size=(24, 2)), index=months, columns=["A", "B"])
    returns.loc[months[[1, 7, 15]], "A"] = np.nan
    returns.loc[months[[3, 12]], "B"] = np.nan
    completed, observed, audit = _complete_monthly_returns_for_sampler(returns, factors)
    assert np.isfinite(completed.to_numpy()).all()
    np.testing.assert_array_equal(observed, returns.notna().to_numpy())
    np.testing.assert_allclose(
        completed.to_numpy()[observed], returns.to_numpy()[observed], rtol=0, atol=0
    )
    assert audit["missing_cells"] == 5
    assert audit["method"] == "fixed_mask_factor_conditional_mean_log_gross"


def test_factor_sampler_completion_preserves_legal_missing_mask():
    """Verify the registered contract `test_factor_sampler_completion_preserves_legal_missing_mask` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(42)
    months = pd.period_range("2007-01", periods=48, freq="M")
    columns = ["Mkt-RF", "SMB", "HML", "MOM"]
    factors = pd.DataFrame(rng.normal(size=(48, 4)), index=months, columns=columns)
    original = factors.copy()
    factors.loc["2007-05", "SMB"] = np.nan
    completed, observed, audit = _complete_factors_for_sampler(factors, columns)
    assert np.isfinite(completed.to_numpy()).all()
    np.testing.assert_allclose(
        completed.to_numpy()[observed], factors.to_numpy()[observed], rtol=0, atol=0
    )
    assert audit["missing_by_factor"] == {"SMB": 1}
    assert original.loc["2007-05", "SMB"] != completed.loc["2007-05", "SMB"]
