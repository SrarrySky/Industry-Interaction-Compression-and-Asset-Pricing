"""Scientific invariants: chronology, RF normalization, objective and benchmarks."""

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import (
    BASELINE_REGISTRY,
    connectedness_summary,
    generalized_fevd,
    rolling_factor_scores,
    sequential_mimicking_portfolios,
    sequential_spanning,
    shrunk_return_sdf,
)
from src.models.pricing import (
    PricingConfig,
    build_pricing_shared_cache,
    evaluate_pricing,
    fit_linear_sdf,
    monthly_frame,
    pricing_loss,
    realized_forecast_rmse,
    shrink_second_moment,
)


def market(seed=42, months=108):
    """Build the controlled fixture required by `market`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param seed: Input argument used by this operation.
    :param months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1990-01", periods=months, freq="M").to_timestamp("M")
    f = pd.DataFrame(rng.normal(0.005, 0.03, (months, 2)), index=idx, columns=["market", "news"])
    donor_beta = rng.normal(0, 1, (2, 8))
    test_beta = rng.normal(0, 1, (2, 6))
    donor = pd.DataFrame(
        f.to_numpy() @ donor_beta + rng.normal(0, 0.015, (months, 8)),
        index=idx,
        columns=[f"d{j}" for j in range(8)],
    )
    test = pd.DataFrame(
        f.to_numpy() @ test_beta + rng.normal(0, 0.015, (months, 6)),
        index=idx,
        columns=[f"t{j}" for j in range(6)],
    )
    rf = pd.Series(0.001 + rng.uniform(0, 0.001, months), index=idx)
    state = pd.Series(rng.normal(size=months), index=idx)
    return donor, test, f, rf, state


def short_config(conditional=False):
    """Build the controlled fixture required by `short_config`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param conditional: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return PricingConfig(
        beta_window=36, beta_min_obs=30, sdf_window=72, sdf_min_obs=60, conditional=conditional
    )


def test_registered_windows_and_timing():
    """Verify the registered contract `test_registered_windows_and_timing` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    cfg = PricingConfig()
    assert (cfg.beta_window, cfg.beta_min_obs, cfg.sdf_window, cfg.sdf_min_obs) == (60, 48, 120, 96)
    with pytest.raises(ValueError):
        PricingConfig(sdf_min_obs=121)


def test_saved_beta_history_preserves_both_month_and_asset_index_columns(tmp_path):
    """Verify the registered contract `test_saved_beta_history_preserves_both_month_and_asset_index_columns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, _ = market()
    result = evaluate_pricing(
        donor, test, factors, rf, evaluation_start=factors.index[-2], config=short_config()
    )
    result.save(tmp_path)
    restored = pd.read_csv(tmp_path / "beta_history.csv.gz", index_col=["month", "asset"])
    assert len(restored) == len(result.beta_history)
    assert restored.index.get_level_values("asset").isin(test.columns).all()
    np.testing.assert_allclose(restored.to_numpy(), result.beta_history.to_numpy())


def test_pricing_loss_is_average_error_then_square():
    """Verify the registered contract `test_pricing_loss_is_average_error_then_square` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    errors = np.array([[0.10, -0.02], [-0.10, 0.02]])
    assert pricing_loss(errors) == 0
    assert realized_forecast_rmse(errors) > 500
    error_bias = errors + np.array([0.001, -0.002])
    assert pricing_loss(error_bias) == pytest.approx(10_000 * np.sqrt((0.001**2 + 0.002**2) / 2))


def test_riskfree_scale_constraint_excludes_zero_sdf():
    """Verify the registered contract `test_riskfree_scale_constraint_excludes_zero_sdf` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, factors, rf, _ = market()
    theta, diagnostics = fit_linear_sdf(donor, factors, rf, min_obs=96)
    m = theta["a0"] - factors.to_numpy() @ theta[["b:market", "b:news"]].to_numpy()
    assert np.mean(m * (1 + rf)) == pytest.approx(1.0, abs=1e-9)
    assert diagnostics["sdf_anchor_max_abs"] < 1e-9
    assert np.linalg.norm(theta) > 0.1


def test_conditional_riskfree_two_instrument_constraints():
    """Verify the registered contract `test_conditional_riskfree_two_instrument_constraints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, factors, rf, state = market()
    theta, diagnostics = fit_linear_sdf(
        donor, factors, rf, state, traditional_columns=["market"], min_obs=96
    )
    assert "b1:q:market" not in theta
    assert "b1:q:news" in theta
    m = (
        theta["a0"]
        + theta["a1:q"] * state
        - theta["b:market"] * factors.market
        - theta["b:news"] * factors.news
        - theta["b1:q:news"] * state * factors.news
    )
    assert np.mean(m * (1 + rf) - 1) == pytest.approx(0, abs=1e-9)
    assert np.mean(state * (m * (1 + rf) - 1)) == pytest.approx(0, abs=1e-9)
    assert diagnostics["sdf_anchor_max_abs"] < 1e-9


def test_sdf_and_donor_prices_never_train_on_test_assets():
    """Verify the registered contract `test_sdf_and_donor_prices_never_train_on_test_assets` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, _ = market()
    cfg = short_config()
    start = factors.index[-4]
    original = evaluate_pricing(donor, test, factors, rf, evaluation_start=start, config=cfg)
    changed = test * 11 + 0.07
    result = evaluate_pricing(donor, changed, factors, rf, evaluation_start=start, config=cfg)
    pd.testing.assert_frame_equal(original.donor_lambdas, result.donor_lambdas)
    pd.testing.assert_frame_equal(original.sdf_parameters, result.sdf_parameters)
    pd.testing.assert_series_equal(original.sdf_values, result.sdf_values)
    assert not original.fmb_lambdas.equals(result.fmb_lambdas)


def test_future_return_and_factor_perturbations_do_not_change_origin_parameters():
    """Verify the registered contract `test_future_return_and_factor_perturbations_do_not_change_origin_parameters` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, _ = market()
    start = factors.index[-4]
    kwargs = dict(evaluation_start=start, config=short_config())
    original = evaluate_pricing(donor, test, factors, rf, **kwargs)
    d2, t2, f2, rf2 = donor.copy(), test.copy(), factors.copy(), rf.copy()
    d2.loc[start:] += 0.9
    t2.loc[start:] -= 0.5
    f2.loc[start:] *= 40
    rf2.loc[start:] += 0.01
    changed = evaluate_pricing(d2, t2, f2, rf2, **kwargs)
    np.testing.assert_allclose(original.predictions.loc[start], changed.predictions.loc[start])
    np.testing.assert_allclose(
        original.sdf_parameters.loc[start], changed.sdf_parameters.loc[start]
    )
    np.testing.assert_allclose(original.donor_lambdas.loc[start], changed.donor_lambdas.loc[start])
    assert original.diagnostics.loc[start, "origin_month"] < start


def test_state_is_shifted_one_calendar_month_and_missing_month_is_not_skipped():
    """Verify the registered contract `test_state_is_shifted_one_calendar_month_and_missing_month_is_not_skipped` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, state = market()
    start = factors.index[-3]
    original = evaluate_pricing(
        donor,
        test,
        factors,
        rf,
        state,
        evaluation_start=start,
        config=short_config(True),
        traditional_columns=["market"],
    )
    altered = state.copy()
    altered.loc[start:] += 1000
    changed = evaluate_pricing(
        donor,
        test,
        factors,
        rf,
        altered,
        evaluation_start=start,
        config=short_config(True),
        traditional_columns=["market"],
    )
    assert original.sdf_values.loc[start] == pytest.approx(changed.sdf_values.loc[start])
    np.testing.assert_allclose(
        original.sdf_parameters.loc[start], changed.sdf_parameters.loc[start]
    )
    # Missing origin state must prevent current-month conditional SDF evaluation.
    deleted_origin = state.drop(start - pd.offsets.MonthEnd(1))
    result = evaluate_pricing(
        donor,
        test,
        factors,
        rf,
        deleted_origin,
        evaluation_start=start,
        config=short_config(True),
        traditional_columns=["market"],
    )
    assert np.isnan(result.sdf_values.loc[start])


def test_euler_weight_uses_noncentered_payoff_second_moment():
    """Verify the registered contract `test_euler_weight_uses_noncentered_payoff_second_moment` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    x = np.array([[1.001, 0.03], [1.001, -0.01], [1.001, 0.02]])
    noncentered = shrink_second_moment(x, 0.1, centered=False)
    centered = shrink_second_moment(x, 0.1, centered=True)
    assert noncentered[0, 0] > 1
    assert centered[0, 0] < 1e-10
    assert np.linalg.eigvalsh(noncentered).min() > 0


def test_evaluation_weight_does_not_use_future_payoffs():
    """Verify the registered contract `test_evaluation_weight_does_not_use_future_payoffs` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, _ = market()
    start = factors.index[-3]
    first = evaluate_pricing(
        donor, test, factors, rf, evaluation_start=start, config=short_config()
    )
    future_test = test.copy()
    future_test.loc[start:] *= 100
    second = evaluate_pricing(
        donor, future_test, factors, rf, evaluation_start=start, config=short_config()
    )
    pd.testing.assert_frame_equal(first.evaluation_weight, second.evaluation_weight)
    assert first.summary["evaluation_weight_n_past_months"] == len(test.loc[test.index < start])


def test_replica_local_pricing_cache_is_numerically_identical():
    """Verify the registered contract `test_replica_local_pricing_cache_is_numerically_identical` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, factors, rf, state = market(months=112)
    cfg = short_config(conditional=True)
    start = factors.index[-5]
    kwargs = {
        "state": state,
        "evaluation_start": start,
        "traditional_columns": ["market"],
        "config": cfg,
    }
    uncached = evaluate_pricing(donor, test, factors, rf, **kwargs)
    cache = build_pricing_shared_cache(
        donor,
        test,
        factors,
        rf,
        state=state,
        evaluation_start=start,
        config=cfg,
    )
    cached = evaluate_pricing(donor, test, factors, rf, shared_cache=cache, **kwargs)
    for field in (
        "predictions",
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
        left, right = getattr(uncached, field), getattr(cached, field)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        elif isinstance(left, pd.Series):
            pd.testing.assert_series_equal(left, right)
        else:
            assert left is right is None
    assert uncached.summary == cached.summary
    metrics_only = evaluate_pricing(
        donor,
        test,
        factors,
        rf,
        shared_cache=cache,
        retain_parameter_histories=False,
        **kwargs,
    )
    pd.testing.assert_frame_equal(uncached.pricing_errors, metrics_only.pricing_errors)
    pd.testing.assert_frame_equal(uncached.euler_moments, metrics_only.euler_moments)
    pd.testing.assert_frame_equal(uncached.diagnostics, metrics_only.diagnostics)
    assert uncached.summary == metrics_only.summary
    assert metrics_only.beta_history.empty
    assert metrics_only.donor_beta_history.empty


def test_monthly_inputs_reject_silent_duplicate_aggregation():
    """Verify the registered contract `test_monthly_inputs_reject_silent_duplicate_aggregation` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    f = pd.DataFrame({"x": [0.1, 0.2]}, index=pd.to_datetime(["2000-01-01", "2000-01-31"]))
    with pytest.raises(ValueError, match="more than one"):
        monthly_frame(f, "f")


def test_pca_loadings_are_past_only_and_rppca_target_is_correct():
    """Verify the registered contract `test_pca_loadings_are_past_only_and_rppca_target_is_correct` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, _, _, _ = market()
    first = rolling_factor_scores(donor, 2, method="rp_pca", window=72, min_obs=60, rp_gamma=5)
    start = donor.index[-3]
    altered = donor.copy()
    altered.loc[start:] += 0.3
    second = rolling_factor_scores(altered, 2, method="rp_pca", window=72, min_obs=60, rp_gamma=5)
    pd.testing.assert_frame_equal(first.loadings.loc[start], second.loadings.loc[start])
    assert (first.diagnostics.fit_through < first.diagnostics.index).all()
    # At the initial fit there is no Procrustes rotation; compare projectors.
    month = first.diagnostics.index[0]
    history = donor.loc[donor.index < month].tail(72).to_numpy()
    target = history.T @ history / len(history) + 5 * np.outer(history.mean(0), history.mean(0))
    _, vec = np.linalg.eigh(target)
    expected = vec[:, -2:]
    actual = (
        first.loadings.loc[month]
        .reset_index()
        .pivot(index="variable", columns="factor", values="loading")
        .reindex(donor.columns)
        .to_numpy()
    )
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, atol=1e-10)


def test_generalized_fevd_shock_direction_and_zero_benchmark():
    """Verify the registered contract `test_generalized_fevd_shock_direction_and_zero_benchmark` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    zero = generalized_fevd(np.zeros((2, 2)), np.eye(2), horizon=20)
    np.testing.assert_allclose(zero, np.eye(2))
    assert connectedness_summary(zero)["total_percent"] == 0
    asymmetric = generalized_fevd(np.array([[0.0, 0.8], [0.0, 0.0]]), np.eye(2), horizon=4)
    assert asymmetric[0, 1] > 0.3
    assert asymmetric[1, 0] == 0
    np.testing.assert_allclose(asymmetric.sum(1), 1)


def test_high_dimensional_donor_shrinkage_has_nonempty_forecasts_and_anchored_sdf():
    """Verify the registered contract `test_high_dimensional_donor_shrinkage_has_nonempty_forecasts_and_anchored_sdf` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, test, _, rf, _ = market()
    result = shrunk_return_sdf(
        donor, test, rf, evaluation_start=test.index[-3], config=short_config()
    )
    assert result.predictions.notna().all(axis=1).all()
    assert result.sdf_values.notna().all()
    assert (result.diagnostics.sdf_anchor_max_abs < 1e-8).all()
    assert result.summary["pricing_n_common_months"] == 3
    assert BASELINE_REGISTRY["kns_original"]["status"] == "blocked"


def test_spanning_is_past_only_and_nontraded_intercepts_are_not_alpha():
    """Verify the registered contract `test_spanning_is_past_only_and_nontraded_intercepts_are_not_alpha` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, factors, _, _ = market()
    target = donor.iloc[:, :2]
    first, coefficients = sequential_spanning(target, factors, window=72, min_obs=60)
    altered = factors.copy()
    start = factors.index[-3]
    altered.loc[start:] *= 20
    _, changed = sequential_spanning(target, altered, window=72, min_obs=60)
    pd.testing.assert_frame_equal(
        coefficients.loc[coefficients.month == start].reset_index(drop=True),
        changed.loc[changed.month == start].reset_index(drop=True),
    )
    assert "intercept_not_alpha" in coefficients
    assert first.notna().any().all()


def test_mimicking_constraints_and_unattainable_budget_are_explicit():
    """Verify the registered contract `test_mimicking_constraints_and_unattainable_budget_are_explicit` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    donor, _, _, _, _ = market()
    news = pd.DataFrame({"retained": donor.d0 - donor.d1}, index=donor.index)
    fitted = sequential_mimicking_portfolios(
        donor, news, window=72, min_obs=60, max_gross_leverage=10, minimum_correlation=0.05
    )
    assert fitted.gross_returns.notna().any().all()
    net = fitted.weights.groupby(level=["month", "direction"]).weight.sum()
    np.testing.assert_allclose(net, 0, atol=1e-9)
    common = fitted.gross_returns.dropna().index
    assert (
        (fitted.net_returns[25].loc[common] <= fitted.gross_returns.loc[common] + 1e-12).all().all()
    )
    failed = sequential_mimicking_portfolios(
        donor, news, window=72, min_obs=60, max_gross_leverage=0.001, minimum_correlation=0.05
    )
    assert failed.gross_returns.isna().all().all()
    assert (failed.diagnostics.status == "failed_leverage_cap").all()


def test_frozen_mimicking_budget_cannot_use_post_training_returns():
    """Verify the registered contract `test_frozen_mimicking_budget_cannot_use_post_training_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    from src.models.baselines import freeze_mimicking_risk_budget

    donor, _, _, _, _ = market()
    news = pd.DataFrame({"retained": donor.d0 - donor.d1}, index=donor.index)
    cutoff = donor.index[-20]
    budget = freeze_mimicking_risk_budget(
        donor, news, cutoff, window=72, min_obs=60, max_gross_leverage=10, minimum_correlation=0.05
    )
    altered = donor.copy()
    altered.loc[altered.index > cutoff] += 10
    second = freeze_mimicking_risk_budget(
        altered,
        news,
        cutoff,
        window=72,
        min_obs=60,
        max_gross_leverage=10,
        minimum_correlation=0.05,
    )
    pd.testing.assert_series_equal(budget, second)
    result = sequential_mimicking_portfolios(
        donor,
        news,
        window=72,
        min_obs=60,
        max_gross_leverage=10,
        minimum_correlation=0.05,
        risk_budget=budget,
    )
    assert (result.diagnostics.risk_budget_type == "frozen_train").all()
