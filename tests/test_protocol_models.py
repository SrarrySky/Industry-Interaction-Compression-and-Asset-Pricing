"""Independent numerical identities, time boundaries and complete entry-point checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.datasets.fundamentals import construct_targets
from src.models.ipca import fit_ipca
from src.models.penalties import generalized_ridge
from src.models.pricing import PricingConfig, evaluate_pricing, fit_linear_sdf


def test_generalized_ridge_is_invariant_to_a_nonorthogonal_factor_coordinate_change():
    """Verify the registered contract `test_generalized_ridge_is_invariant_to_a_nonorthogonal_factor_coordinate_change` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    y = rng.normal(size=(90, 3))
    t = rng.normal(size=(4, 4)) + 3 * np.eye(4)
    b, a = generalized_ridge(x, y, 0.03, np.eye(4))
    transformed_b, transformed_a = generalized_ridge(x @ t, y, 0.03, t.T @ t)
    np.testing.assert_allclose(
        x @ b + a, x @ t @ transformed_b + transformed_a, rtol=1e-10, atol=1e-10
    )


def test_common_penalty_sdf_preserves_riskfree_anchor_and_rotation():
    """Verify the registered contract `test_common_penalty_sdf_preserves_riskfree_anchor_and_rotation` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(71)
    months = pd.period_range("2000-01", periods=120, freq="M").to_timestamp("M")
    f = pd.DataFrame(rng.normal(0, 0.02, (120, 3)), index=months, columns=["a", "b", "c"])
    donor = pd.DataFrame(rng.normal(0, 0.03, (120, 8)), index=months)
    rf = pd.Series(0.001, index=months)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    theta, diag = fit_linear_sdf(donor, f, rf, min_obs=96, factor_penalty=np.eye(3))
    rotated = f @ q
    rotated.columns = f.columns
    other, other_diag = fit_linear_sdf(donor, rotated, rf, min_obs=96, factor_penalty=np.eye(3))
    original = theta.iloc[0] - f.to_numpy() @ theta.iloc[1:].to_numpy()
    alternative = other.iloc[0] - rotated.to_numpy() @ other.iloc[1:].to_numpy()
    np.testing.assert_allclose(original, alternative, atol=1e-9)
    assert diag["sdf_anchor_max_abs"] < 1e-8
    assert other_diag["sdf_kkt_residual"] < 1e-5


def test_highdimensional_diagonal_penalty_dual_solution_satisfies_normal_equations():
    """Verify the registered contract `test_highdimensional_diagonal_penalty_dual_solution_satisfies_normal_equations` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(98)
    x = rng.normal(size=(25, 90))
    y = rng.normal(size=(25, 3))
    metric = np.diag(np.exp(rng.normal(size=90)))
    beta, intercept = generalized_ridge(x, y, 0.1, metric)
    residual = y - x @ beta - intercept
    np.testing.assert_allclose(x.T @ residual / len(x), 0.1 * metric @ beta, atol=1e-10)
    np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-12)


def test_fit_state_switch_keeps_prediction_chain_and_evaluation_tools_identical():
    """Verify the registered contract `test_fit_state_switch_keeps_prediction_chain_and_evaluation_tools_identical` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1)
    dates = pd.period_range("2000-01", periods=120, freq="M")
    f = pd.DataFrame(rng.normal(0, 0.02, (120, 2)), index=dates, columns=["a", "b"])
    donor = pd.DataFrame(rng.normal(0, 0.03, (120, 5)), index=dates)
    test = pd.DataFrame(rng.normal(0, 0.03, (120, 4)), index=dates)
    rf = pd.Series(0.001, index=dates)
    state = pd.Series(rng.normal(size=120), index=dates)
    config = PricingConfig(
        beta_window=24,
        beta_min_obs=18,
        sdf_window=48,
        sdf_min_obs=36,
        conditional=True,
        evaluation_conditional=True,
    )
    a = evaluate_pricing(donor, test, f, rf, state, evaluation_start="2008-01", config=config)
    b = evaluate_pricing(
        donor,
        test,
        f,
        rf,
        state,
        evaluation_start="2008-01",
        config=replace(config, conditional=False),
    )
    np.testing.assert_allclose(a.predictions, b.predictions)
    np.testing.assert_allclose(a.evaluation_weight, b.evaluation_weight)
    assert a.euler_moments.columns.equals(b.euler_moments.columns)


def _observations():
    """Build the controlled fixture required by `_observations`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :return: Result produced by this operation.
    """
    rows = []
    for i, period in enumerate(pd.period_range("2000Q1", periods=20, freq="Q")):
        publication = period.end_time.normalize() + pd.Timedelta(days=30)
        rows.append(
            dict(
                target="real_consumption_pc",
                period=str(period),
                frequency="Q",
                published_at=str(publication),
                asof=str(publication),
                value=np.exp(0.01 * i),
                source="official_fixture",
                vintage=str(publication.date()),
                unit="real_pc_level",
                price_basis="real",
            )
        )
    return pd.DataFrame(rows)


def test_future_vintage_cannot_change_an_earlier_consumption_forecast():
    """Verify the registered contract `test_future_vintage_cannot_change_an_earlier_consumption_forecast` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    x = _observations()
    a = construct_targets(x, min_history=4)
    revised = x.iloc[[0]].copy()
    revised["asof"] = "2010-01-01"
    revised["published_at"] = "2010-01-01"
    revised["value"] = 999.0
    b = construct_targets(pd.concat([x, revised]), min_history=4)
    np.testing.assert_allclose(a.forecast, b.forecast, equal_nan=True)
    assert a.frequency.eq("Q").all()
    observed = a[a.status == "ok"].target_value
    assert len(observed) >= 10
    np.testing.assert_allclose(observed, 0.01, atol=1e-12)


def test_ipca_recovers_noiseless_characteristic_factor_returns():
    """Verify the registered contract `test_ipca_recovers_noiseless_characteristic_factor_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(52)
    gamma = np.linalg.qr(rng.normal(size=(3, 2)))[0]
    f = rng.normal(size=(24, 2))
    rows = []
    for t, month in enumerate(pd.period_range("2000-01", periods=24, freq="M")):
        for asset in range(25):
            z = rng.normal(size=3)
            rows.append(
                dict(
                    month=str(month),
                    asset=str(asset),
                    characteristics_asof=str((month - 1).end_time),
                    **{"return": float(z @ gamma @ f[t])},
                    z0=z[0],
                    z1=z[1],
                    z2=z[2],
                )
            )
    fitted = fit_ipca(pd.DataFrame(rows), ["z0", "z1", "z2"], rank=2)
    assert fitted.converged and fitted.objective < 1e-12
    bad = pd.DataFrame(rows)
    bad.loc[0, "characteristics_asof"] = "2010-01-01"
    with pytest.raises(ValueError, match="future"):
        fit_ipca(bad, ["z0", "z1", "z2"], rank=2)


def test_bridge_uses_frozen_control_coefficients_and_ignores_late_training_release(tmp_path):
    """Verify the registered contract `test_bridge_uses_frozen_control_coefficients_and_ignores_late_training_release` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.mechanism import evaluate_bridge

    rng = np.random.default_rng(17)
    months = pd.period_range("2000-01", periods=72, freq="M")
    message, control = rng.normal(size=(2, 72))
    innovation = 0.3 + 1.7 * message - 0.9 * control
    targets = pd.DataFrame(
        dict(
            target="consumption",
            period=months.astype(str),
            frequency="M",
            innovation=innovation,
            published_at=months.to_timestamp("M").astype(str),
            asof=months.to_timestamp("M").astype(str),
            real_time=True,
        )
    )
    # This old economic period was first released after the bridge freeze.
    targets.loc[20, ["published_at", "asof"]] = "2010-01-01"
    targets.loc[20, "innovation"] = 99999.0
    messages = pd.DataFrame(
        dict(
            realized_month=months.astype(str),
            linear_full=message,
            linear_k=message,
            finite_full=message,
            finite_k=message,
        )
    )
    result = evaluate_bridge(
        targets,
        messages,
        train_end="2003-12",
        evaluation_start="2004-01",
        evaluation_end="2005-12",
        output=tmp_path / "bridge",
        frequency="M",
        controls=pd.DataFrame({"x": control}, index=months),
    )
    assert result.loss.max() < 1e-20


def test_monthly_mechanism_messages_reject_duplicate_release_month():
    """Verify the registered contract `test_monthly_mechanism_messages_reject_duplicate_release_month` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    from src.datasets.fundamentals import aggregate_messages

    x = pd.DataFrame(
        dict(
            realized_month=["2000-01", "2000-01"],
            linear_full=[1, 2],
            linear_k=[1, 2],
            finite_full=[1, 2],
            finite_k=[1, 2],
        )
    )
    with pytest.raises(ValueError, match="one row"):
        aggregate_messages(x, frequency="M")
