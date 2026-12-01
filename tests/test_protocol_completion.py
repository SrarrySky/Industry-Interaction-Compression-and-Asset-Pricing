"""Regression tests for registered scientific and publication contracts."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.core.protocol import assert_unused_evaluation, start_run, validate_generated_calibration
from src.experiments.inference import (
    moving_block_indices,
    paired_joint_mean_inference,
    simultaneous_alpha_blocks,
)
from src.experiments.pipeline import ratio_bound
from src.experiments.transfer_matrix import paired_transfer_inference, run_transfer_matrix
from src.models.baselines import generalized_fevd, rolling_factor_scores
from src.models.equilibrium import (
    cashflow_discount_pair,
    economic_return_bundle,
    economic_scenario_audit,
    make_economy,
)
from src.models.frequency_network import frequency_fevd
from src.models.operators import (
    OperatorPath,
    Scale,
    coefficient_news,
    fixed_complement,
    learn_directions,
)
from src.models.pricing import PricingConfig, evaluate_pricing


def test_monthly_news_cannot_bridge_an_unobserved_checkpoint():
    """Verify the registered contract `test_monthly_news_cannot_bridge_an_unobserved_checkpoint` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = pd.PeriodIndex(["2000-01", "2000-02", "2000-04", "2000-05"], freq="M")
    a = np.arange(16, dtype=float).reshape(4, 2, 2) / 100
    states = np.arange(8).reshape(4, 2)
    path = OperatorPath(
        months,
        a,
        states,
        np.zeros((4, 2)),
        np.zeros(2),
        np.ones(2),
        pd.DataFrame({"method": ["rolling"] * 4}),
    )
    news = coefficient_news(path)
    assert list(news.index.astype(str)) == ["2000-02", "2000-05"]
    np.testing.assert_array_equal(news.states, states[[0, 2]])
    np.testing.assert_allclose(news.delta[1], (a[3] - a[2]).reshape(-1, order="F"))


def test_numerically_null_gradients_and_complement_are_never_learned():
    """Verify the registered contract `test_numerically_null_gradients_and_complement_are_never_learned` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(3)
    g = rng.normal(size=(80, 1)) @ np.array([[1.0, 2.0, 3.0, 4.0]])
    scale = Scale(np.eye(4), np.eye(4), np.eye(4))
    d = learn_directions(g, scale, 4)
    assert d.actual_rank == 1
    c = fixed_complement(d.basis, g, 1)
    assert c.shape == (4, 0)


def test_gapped_validation_has_no_ordinary_ratio_block_bound():
    """Verify the registered contract `test_gapped_validation_has_no_ordinary_ratio_block_bound` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    dates = pd.period_range("2000-01", periods=49, freq="M").delete(20)
    x = np.column_stack([np.ones(48), np.full(48, 10)])
    assert np.isnan(ratio_bound(x, 6, 19, np.random.default_rng(1), dates=dates))


def test_frequency_bands_add_to_finite_generalized_fevd():
    """Verify the registered contract `test_frequency_bands_add_to_finite_generalized_fevd` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    a = np.array([[0.2, 0.1], [-0.1, 0.3]])
    covariance = np.array([[1.0, 0.2], [0.2, 0.8]])
    bands = frequency_fevd(a, covariance, horizon=19, n_fft=128)
    expected = generalized_fevd(a, covariance, horizon=19)
    np.testing.assert_allclose(bands["long"] + bands["short"], expected, atol=1e-12)
    diagonal = frequency_fevd(np.eye(2) * 0.2, np.eye(2), horizon=19, n_fft=128)
    assert diagonal["full"][0, 1] == 0


def test_pca_over_rank_is_an_unavailable_branch_not_a_pipeline_exception():
    """Verify the registered contract `test_pca_over_rank_is_an_unavailable_branch_not_a_pipeline_exception` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    idx = pd.period_range("2000-01", periods=70, freq="M")
    r = np.random.default_rng(3).normal(size=(70, 1)) @ np.ones((1, 12))
    fitted = rolling_factor_scores(pd.DataFrame(r, index=idx), k=8, min_obs=24, window=36)
    assert fitted.scores.isna().all().all()
    assert fitted.diagnostics.status.eq("unavailable_requested_dimension_exceeds_past_rank").all()


def _pricing_inputs():
    """Build the controlled fixture required by `_pricing_inputs`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(56)
    index = pd.period_range("2000-01", periods=100, freq="M")
    f = pd.DataFrame(rng.normal(scale=0.03, size=(100, 2)), index=index, columns=["F", "OP"])
    donor = pd.DataFrame(
        f.to_numpy() @ rng.normal(size=(2, 8)) + rng.normal(scale=0.01, size=(100, 8)), index=index
    )
    test = pd.DataFrame(
        f.to_numpy() @ rng.normal(size=(2, 5)) + rng.normal(scale=0.01, size=(100, 5)), index=index
    )
    rf = pd.Series(0.001, index=index)
    return donor, test, f, rf


def test_history_counts_flip_at_48_and_96_without_using_current_returns():
    """Verify the registered contract `test_history_counts_flip_at_48_and_96_without_using_current_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, f, rf = _pricing_inputs()
    out = evaluate_pricing(donor, test, f, rf, evaluation_start="2008-01", evaluation_end="2008-04")
    history = out.history_eligibility
    assert not history.loc["2003-12-31", "pricing_history_eligible"]  # only 47 prior months
    assert not history.loc["2007-12-31", "sdf_history_eligible"]  # only 95 prior months
    assert history.loc["2008-01-31", "sdf_history_eligible"]
    assert len(out.donor_beta_history) == 4 * 8


def test_nested_tuning_is_invariant_to_current_and_future_test_returns():
    """Verify the registered contract `test_nested_tuning_is_invariant_to_current_and_future_test_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, f, rf = _pricing_inputs()
    cfg = PricingConfig(
        beta_window=12,
        beta_min_obs=8,
        sdf_window=24,
        sdf_min_obs=16,
        tune_price=True,
        tune_sdf=True,
        tuning_holdout=12,
        tuning_grid=(0.001, 0.01),
    )
    original = evaluate_pricing(
        donor, test, f, rf, evaluation_start="2007-01", evaluation_end="2007-02", config=cfg
    )
    changed = test.copy()
    changed.loc["2007-01":] += 0.4
    modified = evaluate_pricing(
        donor, changed, f, rf, evaluation_start="2007-01", evaluation_end="2007-02", config=cfg
    )
    np.testing.assert_allclose(original.donor_lambdas, modified.donor_lambdas)
    np.testing.assert_allclose(original.sdf_parameters, modified.sdf_parameters)
    assert original.diagnostics.past_donor_tuning.str.contains("tuned_past_donor_only").all()


def test_joint_mean_bounds_remain_available_at_zero_mean_signal():
    """Verify the registered contract `test_joint_mean_bounds_remain_available_at_zero_mean_signal` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(9)
    left = rng.normal(scale=0.01, size=(72, 4))
    right = rng.normal(scale=0.01, size=(72, 4))
    out = paired_joint_mean_inference(left, right, block_length=6, n_bootstrap=39)
    assert out["ci_lower"] <= out["estimate_monthly_decimal"] <= out["ci_upper"]
    assert out["p_value_boundary_centered"] is None
    assert out["calibration_status"].startswith("uncalibrated")


def test_complement_maxstat_uses_all_directions_and_refuses_gaps():
    """Verify the registered contract `test_complement_maxstat_uses_all_directions_and_refuses_gaps` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(11)
    y, f = rng.normal(size=(72, 5)), rng.normal(size=(72, 2))
    dates = pd.period_range("2000-01", periods=72, freq="M")
    out = simultaneous_alpha_blocks(y, f, dates=dates, block_length=6, n_bootstrap=39)
    assert np.array(out["draws"]).shape == (39, 5)
    dates = dates + np.r_[np.zeros(36, int), np.ones(36, int)]
    bad = simultaneous_alpha_blocks(y, f, dates=dates, block_length=6, n_bootstrap=39)
    assert bad["status"].startswith("unavailable")
    assert not bad["formal_equivalence"]


def test_vectorized_complement_alpha_bootstrap_matches_scalar_ols():
    """Verify the registered contract `test_vectorized_complement_alpha_bootstrap_matches_scalar_ols` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1104)
    y = rng.normal(size=(84, 6))
    factors = rng.normal(size=(84, 3))
    dates = pd.period_range("2000-01", periods=len(y), freq="M")
    result = simultaneous_alpha_blocks(
        y,
        factors,
        dates=dates,
        block_length=7,
        n_bootstrap=53,
        seed=42,
    )
    design = np.column_stack([np.ones(len(factors)), factors])
    reference_rng = np.random.default_rng(42)
    reference = []
    for _ in range(53):
        index = moving_block_indices(len(y), 7, reference_rng)
        reference.append(np.linalg.lstsq(design[index], y[index], rcond=None)[0][0])
    np.testing.assert_allclose(result["draws"], reference, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("scenario", ["E1", "E2", "E6"])
def test_economic_loading_rank_is_a_constructed_truth(scenario):
    """Verify the registered contract `test_economic_loading_rank_is_a_constructed_truth` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param scenario: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    e, d = make_economy(scenario, n_industries=4, n_claims=20, rank=2)
    a = economic_scenario_audit(e, d, scenario, rank=2)
    assert a["true_loading_rank"] <= 2
    assert a["structural_euler_audit"]["euler_max_abs_error"] < 1e-10
    if scenario == "E2":
        assert a["interaction_variation_rank"] > a["true_loading_rank"]


def test_e4_measured_return_channel_is_compressible_and_has_economic_mismatch():
    """Verify the registered contract `test_e4_measured_return_channel_is_compressible_and_has_economic_mismatch` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    e, d = make_economy("E4", n_industries=4, n_claims=20, rank=2)
    a = economic_scenario_audit(e, d, "E4", rank=2)
    assert a["observed_return_cross_section_max_difference"] < 1e-12
    assert a["mechanism_mismatch_verified"]


def test_e7_prices_come_from_independent_economic_counterfactuals():
    """Verify the registered contract `test_e7_prices_come_from_independent_economic_counterfactuals` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    e, d = make_economy("E7", n_industries=4, n_claims=20, rank=2)
    twin, td, a = cashflow_discount_pair(e, d)
    assert a["price_similarity_identity_error"] < 1e-10
    assert a["return_identity_error"] < 1e-12
    assert twin.audit(td)["euler_max_abs_error"] < 1e-10
    assert not np.array_equal(e.log_consumption, twin.log_consumption)
    assert not np.array_equal(d, td)


def test_e5_synthetic_benchmark_really_spans_true_economic_news():
    """Verify the registered contract `test_e5_synthetic_benchmark_really_spans_true_economic_news` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    bundle, truth = economic_return_bundle("E5", months=36, n_industries=2, n_claims=12, rank=1)
    np.testing.assert_allclose(
        bundle.factors_monthly["Mkt-RF"], truth["monthly_linear_economic_message"]
    )


def test_existing_analysis_directory_can_start_a_replacement_run(tmp_path):
    """Verify the registered contract `test_existing_analysis_directory_can_start_a_replacement_run` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = tmp_path / "run"
    root.mkdir()
    (root / "summary.json").write_text("{}")
    run = start_run(root, {}, {}, phase="validation")
    assert run["status"] == "running"
    assert (root / "run_manifest.json").is_file()
    ledger = tmp_path / "uses.jsonl"
    ledger.write_text('{"market":"P","month":"2015-01","action":"tune","endpoint":"consumption"}\n')
    with pytest.raises(ValueError, match="already used"):
        assert_unused_evaluation(ledger, market="P", months=["2015-01"])
    with pytest.raises(ValueError):
        validate_generated_calibration(
            {"generated_pipeline_calibration": True, "status": "passed"}, {}
        )


def test_paired_transfer_keeps_sources_and_markets_on_same_draw_addresses():
    """Verify the registered contract `test_paired_transfer_keeps_sources_and_markets_on_same_draw_addresses` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    x = pd.DataFrame(
        dict(
            month=pd.period_range("2000-01", periods=48, freq="M").astype(str),
            sensitivity_numerator=np.ones(48),
            sensitivity_denominator=np.full(48, 10.0),
            functional_numerator=np.ones(48),
            functional_denominator=np.full(48, 100.0),
        )
    )
    table, draws, indices = paired_transfer_inference(
        {"old": x, "recent": x.copy()}, repetitions=39, block_length=6
    )
    np.testing.assert_array_equal(draws["old"], draws["recent"])
    assert indices.shape == (39, 48)
    assert not table.formal_transfer_pass.any()


def test_transfer_matrix_end_to_end_from_raw_data(tmp_path):
    """Verify the registered contract `test_transfer_matrix_end_to_end_from_raw_data` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2000-01-01", "2011-12-31")

    def bundle():
        """Build the controlled fixture required by `bundle`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        x = rng.normal(scale=0.01, size=(len(dates), 2))
        for t in range(1, len(x)):
            x[t] += np.array([[0.2, 0.1], [-0.1, 0.2]]) @ x[t - 1]
        return SimpleNamespace(
            industry_daily=pd.DataFrame(x, index=dates, columns=["a", "b"]), manifest={}
        )

    cfg = dict(
        seed=42,
        splits=dict(
            train_start="2000-01",
            train_end="2005-12",
            validation_start="2006-01",
            validation_end="2007-12",
        ),
        operator=dict(
            window=60, ridge_grid=[0.01], method="rolling", news_history=24, news_shrink_to_rw=0.8
        ),
        functional=dict(horizon=2, discount=1.0),
        directions=dict(
            eta=0.5,
            kappa=1e-6,
            block_length=6,
            selection_repetitions=19,
            sensitivity_tolerance=0.1,
            functional_tolerance=0.1,
        ),
        transfer_matrix=dict(
            old_train=["2000-01", "2005-12"],
            source_validation=["2006-01", "2007-12"],
            recent_train=["2008-01", "2009-12"],
            evaluation=["2010-01", "2011-12"],
            fixed_k=1,
            resamples=19,
            block_length=6,
            pricing=False,
            random_subspaces=5,
        ),
    )
    result = run_transfer_matrix(bundle(), bundle(), cfg, tmp_path / "matrix")
    table = pd.read_csv(result)
    assert len(table) == 6
    reconciliation = pd.read_csv(result.parent / "source_aging_decomposition.csv")
    np.testing.assert_allclose(reconciliation.reconciliation_error, 0, atol=1e-12)
    assert table.groupby("target").n_months.nunique().eq(1).all()


def test_separated_industry_evaluation_never_falls_back_to_donor_returns():
    """Verify the registered contract `test_separated_industry_evaluation_never_falls_back_to_donor_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    from src.experiments.pipeline import evaluation_asset_family

    dates = pd.bdate_range("2020-01-01", periods=30)
    daily = pd.DataFrame(0.01, index=dates, columns=["donor"])
    test_only = pd.DataFrame(
        0.03, index=pd.period_range("2020-01", periods=2, freq="M"), columns=["test"]
    )
    bundle = SimpleNamespace(separation_manifest={"audited": True}, test_industry_monthly=test_only)
    assert evaluation_asset_family(bundle, "industry", daily) is test_only
    bundle.test_industry_monthly = None
    with pytest.raises(ValueError, match="test-only"):
        evaluation_asset_family(bundle, "industry", daily)


def test_explicit_exchange_calendar_survives_canonical_save_load(tmp_path):
    """Verify the registered contract `test_explicit_exchange_calendar_survives_canonical_save_load` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.datasets.data import PublicDataBundle, load_public_bundle, save_public_bundle
    from src.models.operators import adjacent_pairs

    calendar = pd.bdate_range("2020-01-06", periods=5)
    industry = pd.DataFrame(0.01, index=calendar.delete(2), columns=["a", "b"])
    industry.attrs["trading_calendar"] = calendar
    monthly = pd.DataFrame(
        0.01, index=pd.period_range("2020-01", periods=2, freq="M"), columns=["a"]
    )
    bundle = PublicDataBundle(industry, monthly, monthly, monthly, {"schema_version": 1})
    save_public_bundle(bundle, tmp_path / "data")
    loaded = load_public_bundle(tmp_path / "data")
    assert adjacent_pairs(loaded.industry_daily).tolist() == [1, 3]


def test_unsupported_calibration_calendar_is_not_a_success(tmp_path, monkeypatch):
    """Verify the registered contract `test_unsupported_calibration_calendar_is_not_a_success` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments import calibration
    from src.experiments.calibration import CalibrationPlan, calibration_cases, run_calibration

    registered = CalibrationPlan(
        lengths=(48, 44, 120, 180),
        means_bps=(0.0, 1.0, 30.0),
        deltas_bps=(0.0, 4.5, 5.0, 5.5, 10.0),
        block_lengths=(6, 12, 18),
    )
    assert len(calibration_cases(registered)) == 360

    out = run_calibration(
        tmp_path / "cal",
        CalibrationPlan(
            lengths=(12,),
            assets=2,
            repetitions=1,
            resamples=19,
            block_lengths=(6,),
            deltas_bps=(5.0,),
            means_bps=(0.0,),
        ),
        workers=1,
    )
    assert out["status"] == "not_passed"
    assert not out["generated_pipeline_calibration"]
    assert out["case_design"] == "full_cartesian_product"
    assert out["case_count"] == 2
    assert (tmp_path / "cal/power_extension_contract.json").is_file()

    def must_not_rerun(*_args, **_kwargs):
        """Build the controlled fixture required by `must_not_rerun`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param _args: Input argument used by this operation.
        :param _kwargs: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        raise AssertionError("completed calibration case was recomputed")

    monkeypatch.setattr(calibration, "_run_calibration_case", must_not_rerun)
    resumed = run_calibration(
        tmp_path / "cal",
        CalibrationPlan(
            lengths=(12,),
            assets=2,
            repetitions=1,
            resamples=19,
            block_lengths=(6,),
            deltas_bps=(5.0,),
            means_bps=(0.0,),
        ),
        workers=1,
    )
    assert resumed["case_count"] == 2


def test_missing_daily_control_input_cannot_silently_run_uncontrolled(tmp_path):
    """Verify the registered contract `test_missing_daily_control_input_cannot_silently_run_uncontrolled` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.pipeline import run_analysis

    donor, test, f, rf = _pricing_inputs()
    bundle = SimpleNamespace(
        industry_daily=pd.DataFrame(
            0.01, index=pd.bdate_range("2000-01-01", periods=60), columns=["a", "b"]
        ),
        size_bm_monthly=test,
        factors_monthly=f.assign(RF=rf),
        manifest={},
    )
    with pytest.raises(ValueError, match="actual daily factors"):
        run_analysis(
            bundle, dict(pricing={}, operator=dict(factor_control=True)), tmp_path / "controlled"
        )


def test_transfer_use_blocks_relabeling_same_us_month_as_an_unseen_p_test(tmp_path):
    """Verify the registered contract `test_transfer_use_blocks_relabeling_same_us_month_as_an_unseen_p_test` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.core.protocol import append_usage_ledger

    ledger = tmp_path / "usage.jsonl"
    append_usage_ledger(
        ledger,
        market="US",
        months=["2017-01"],
        endpoint="transfer",
        action="tune",
        run_id="x",
        purpose="historical development",
    )
    with pytest.raises(ValueError, match="already used"):
        assert_unused_evaluation(ledger, market="P", months=["2017-01"])
    with pytest.raises(ValueError, match="already used"):
        assert_unused_evaluation(ledger, market="S", months=["2017-01"])


def test_full_bootstrap_preserves_separated_industry_menu_and_local_factor_identity(
    tmp_path, monkeypatch
):
    """Verify the registered contract `test_full_bootstrap_preserves_separated_industry_menu_and_local_factor_identity` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.bootstrap_pipeline import RegisteredBootstrapPipeline
    from src.experiments.inference import DailyMonthlyBundle

    months = pd.period_range("2000-01", periods=48, freq="M")
    dates = pd.bdate_range("2000-01-01", periods=48)
    received = {}

    def capture(bundle, *args, **kwargs):
        """Build the controlled fixture required by `capture`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param bundle: Input argument used by this operation.
        :param args: Input argument used by this operation.
        :param kwargs: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        received["bundle"] = bundle
        raise RuntimeError("captured transport")

    monkeypatch.setattr("src.experiments.pipeline.run_analysis", capture)
    callback = RegisteredBootstrapPipeline(
        dates=dates,
        months=months,
        industry_columns=["a", "b"],
        donor_columns=["d1", "d2"],
        size_columns=["s1", "s2"],
        momentum_columns=["m1"],
        risk_free=pd.Series(0.001, index=months),
        config={"resources": {}},
        root=tmp_path,
        source_manifest={},
        has_explicit_donor=True,
        test_industry_columns=["i1", "i2"],
        test_industry_observed_mask=np.ones((48, 2), bool),
        separation_manifest={"split": "fixed"},
        baseline_columns=["Mkt-RF", "SMB", "HML", "MOM"],
        trading_calendar=dates,
    )
    test_gross = np.tile(np.array([1.01, 1.02, 1.03, 1.04, 1.05]), (48, 1))
    generated = DailyMonthlyBundle(
        np.zeros((48, 2)), np.arange(48), np.full((48, 2), 1.001), test_gross, np.zeros((48, 4))
    )
    with pytest.raises(RuntimeError, match="captured transport"):
        callback(generated, np.random.default_rng(1))
    bundle = received["bundle"]
    np.testing.assert_allclose(bundle.test_industry_monthly, np.tile([0.04, 0.05], (48, 1)))
    np.testing.assert_allclose(bundle.momentum_monthly, np.full((48, 1), 0.03))
    assert list(bundle.factors_monthly) == ["Mkt-RF", "SMB", "HML", "MOM", "RF"]
    assert bundle.separation_manifest == {"split": "fixed"}
    assert "trading_calendar" in bundle.industry_daily.attrs


def test_canonical_export_keeps_transfer_numbers_and_source_records(tmp_path):
    """Verify the registered contract `test_canonical_export_keeps_transfer_numbers_and_source_records` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import json

    from src.publication.canonical import export_canonical

    source = tmp_path / "source"
    source.mkdir()
    frame = pd.DataFrame(
        dict(
            target=["US"] * 3,
            source=["U_O", "U_R", "C_R"],
            k=[1] * 3,
            sensitivity_loss=[0.2, 0.1, 0.12],
            functional_relative_rms=[0.15, 0.08, 0.09],
            sensitivity_upper=[0.25, 0.15, 0.17],
            functional_upper=[0.2, 0.12, 0.14],
        )
    )
    frame.to_csv(source / "transfer_comparison.csv", index=False)
    (source / "transfer_manifest.json").write_text("{}")
    evidence = tmp_path / "calibration"
    evidence.mkdir()
    (evidence / "calibration_manifest.json").write_text('{"status":"passed"}')
    output = export_canonical(
        {"toy": source}, tmp_path / "export", evidence={"calibration": evidence}
    )
    actual = pd.read_csv(output / "transfer_comparison.csv")
    np.testing.assert_allclose(actual.sensitivity_loss, frame.sensitivity_loss)
    manifest = json.loads((output / "export_manifest.json").read_text())
    assert "transfer_comparison.csv" in manifest["sources"]["toy"]["files"]
    assert "calibration_manifest.json" in manifest["evidence_sources"]["calibration"]["files"]
    assert (output / "transfer_matrix.png").stat().st_size > 1000


def test_manuscript_install_requires_declared_nested_assets(tmp_path):
    """Verify the registered contract `test_manuscript_install_requires_declared_nested_assets` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.publication.canonical import export_canonical, install_manuscript_assets

    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "route": ["toy"],
            "comparison_id": ["op_vs_base_pricing"],
            "endpoint": ["pricing"],
            "n_months": [24],
            "n_assets": [5],
            "delta_bps_month": [1.5],
            "calibration_status": ["calibrated"],
        }
    ).to_csv(source / "paired_losses.csv", index=False)
    (source / "pricing_audit").mkdir()
    (source / "pricing_audit" / "comparison_manifest.json").write_text("{}")
    (source / "pricing_audit" / "paired_losses.csv").write_text(
        (source / "paired_losses.csv").read_text()
    )
    export = export_canonical({"toy": source}, tmp_path / "export")
    installed = install_manuscript_assets(export, tmp_path / "manuscript")
    assert (installed / "generated_results.tex").is_file()
    assert (installed / "tables" / "table4_pricing.tex").is_file()
    assert (installed / "asset_manifest.json").is_file()

    (export / "tables" / "table4_pricing.tex").unlink()
    with pytest.raises(FileNotFoundError, match="products missing"):
        install_manuscript_assets(export, tmp_path / "rejected")


def test_registered_parallel_group_executes_all_jobs(tmp_path, monkeypatch):
    """Verify the registered contract `test_registered_parallel_group_executes_all_jobs` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import scripts.run_registered as runner

    matrix = tmp_path / "parallel.yaml"
    matrix.write_text(
        yaml.safe_dump(
            {
                "jobs": [
                    {
                        "id": name,
                        "stage": "test",
                        "parallel_group": "pair",
                        "parallel_workers": 2,
                            "argv": ["unused", "--seed", str(seed)],
                    }
                    for name, seed in (("demo_a", 1), ("demo_b", 2))
                ]
            }
        )
    )
    active = 0
    peak = 0
    lock = threading.Lock()

    def probe(job, _root, _previous_status=None):
        """Build the controlled fixture required by `probe`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param job: Input argument used by this operation.
        :param _root: Input argument used by this operation.
        :param _previous_status: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return {"id": job["id"], "stage": "test", "status": "completed"}, None

    monkeypatch.setattr(runner, "_run_job", probe)
    output = tmp_path / "run"
    result = runner.main(
        ["--matrix", str(matrix), "--output", str(output), "--execute"]
    )
    assert result == 0
    assert peak == 2
    statuses = json.loads((output / "execution_status.json").read_text())
    assert {row["id"]: row["status"] for row in statuses} == {
        "demo_a": "completed",
        "demo_b": "completed",
    }




def test_economic_full_panel_preserves_per_scenario_traceback(tmp_path, monkeypatch, capsys):
    """Verify the registered contract `test_economic_full_panel_preserves_per_scenario_traceback` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :param capsys: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments import economic_full

    def fail(_task):
        """Build the controlled fixture required by `fail`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param _task: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        raise RuntimeError("scenario-specific failure")

    monkeypatch.setattr(economic_full, "_run_economic_full_task", fail)
    with pytest.raises(RuntimeError, match="E0"):
        economic_full.run_economic_full_panel(
            tmp_path / "panel", scenarios=("E0",), workers=1, quick=True
        )
    summary = json.loads((tmp_path / "panel/panel_summary.json").read_text())
    row = summary["scenarios"][0]
    assert row["error_type"] == "RuntimeError"
    assert "scenario-specific failure" in row["traceback"]
    assert "scenario-specific failure" in (tmp_path / "panel/E0_failure.log").read_text()
    assert "scenario-specific failure" in capsys.readouterr().out


def test_failed_registered_output_is_preserved_for_retry(tmp_path):
    """Verify the registered contract `test_failed_registered_output_is_preserved_for_retry` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import scripts.run_registered as runner

    output = tmp_path / "estimation" / "P49"
    output.mkdir(parents=True)
    (output / "run_manifest.json").write_text('{"status":"failed"}')
    (output / "partial.csv").write_text("x\n1\n")
    cleaned = runner._clean_failed_output(
        {"id": "P49"},
        tmp_path,
        ["python", "-m", "src", "run", "--output", str(output)],
        {"status": "failed"},
    )
    assert cleaned is False
    assert output.exists()
    assert (output / "partial.csv").is_file()
    assert not (tmp_path / "failed_attempts").exists()


def test_resumable_registered_output_keeps_checkpoints(tmp_path):
    """Verify the registered contract `test_resumable_registered_output_keeps_checkpoints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import scripts.run_registered as runner

    output = tmp_path / "bootstrap" / "P"
    output.mkdir(parents=True)
    checkpoint = output / "replicate_00001.json"
    checkpoint.write_text('{"status":"ok"}')
    cleaned = runner._clean_failed_output(
        {"id": "bootstrap_P", "resume_in_place": True},
        tmp_path,
        ["python", "-m", "src", "bootstrap", "--output", str(output)],
        {"status": "failed"},
    )
    assert cleaned is False
    assert checkpoint.is_file()


def test_registered_simulation_completion_ignores_changed_target_config(tmp_path):
    """Verify the registered contract `test_registered_simulation_completion_ignores_changed_target_config` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import scripts.run_registered as runner

    config = tmp_path / "simulation.yaml"
    config.write_text(
        "monte_carlo:\n  scenarios: [S0, S1]\n  n_replicates: 4\n", encoding="utf-8"
    )
    output = tmp_path / "simulation" / "measured_full"
    output.mkdir(parents=True)
    runner.write_json(
        output / "mc_summary.json",
        {
            "status": "completed_not_automatically_calibrated",
            "n_remaining": 0,
            "expected_replicates": 4,
        },
    )
    argv = ["simulate", "--config", str(config), "--output", str(output)]
    job = {"id": "measured_full_simulation", "stage": "simulation", "argv": argv}
    latest = {"measured_full_simulation": {"status": "completed"}}
    runner.write_json(
        output / runner.COMPLETION_MARKER,
        {"status": "completed", "job_id": job["id"], "argv": argv},
    )

    recovered = runner._recover_completed_outputs([job], tmp_path, latest)

    assert latest["measured_full_simulation"]["status"] == "completed"
    assert runner._native_output_complete(job, output) is True
    assert recovered == []


def test_registered_completion_marker_recovers_lost_parent_status(tmp_path):
    """Verify the registered contract `test_registered_completion_marker_recovers_lost_parent_status` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import scripts.run_registered as runner

    output = tmp_path / "simulation" / "economic"
    output.mkdir(parents=True)
    argv = ["economic-simulate", "--output", str(output)]
    runner.write_json(
        output / runner.COMPLETION_MARKER,
        {
            "status": "completed",
            "job_id": "economic",
            "argv": argv,
            "finished_utc": "2026-11-12T00:00:00+00:00",
        },
    )
    latest = {}
    recovered = runner._recover_completed_outputs(
        [{"id": "economic", "stage": "simulation", "argv": argv}], tmp_path, latest
    )
    assert len(recovered) == 1
    assert latest["economic"]["status"] == "completed"
    assert latest["economic"]["recovered_after_parent_interruption"] is True
