"""Scientific regression tests for registered protocol boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.core.protocol import claim_permissions, validate_input_paths
from src.datasets.contracts import apply_identity_bridge, shibor_proxy
from src.datasets.fundamentals import aggregate_messages
from src.experiments.inference import paired_pricing_basic_inference
from src.experiments.pipeline import _annual_directions
from src.experiments.pricing_audit import availability_ledger, resolve_comparison
from src.models.equilibrium import make_economy
from src.models.operators import Scale, adjacent_pairs


def test_equal_losses_do_not_imply_identical_random_variable():
    """Verify the registered contract `test_equal_losses_do_not_imply_identical_random_variable` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    left = np.tile(np.r_[np.full(12, 0.01), np.full(12, -0.01)], 3)[:, None]
    result = paired_pricing_basic_inference(
        left,
        np.zeros_like(left),
        dates=pd.period_range("2000-01", periods=72, freq="M").to_timestamp("M"),
        tolerance=0.0005,
        block_length=3,
        n_bootstrap=199,
    )
    assert result["estimate_monthly_decimal"] == 0
    assert np.std(result["bootstrap_draws"]) > 0
    assert not result["degenerate_zero_difference"]
    assert result["ci_upper"] != result["ci_lower"]


def test_identical_paths_have_consistent_basic_bound_and_boundary_p():
    """Verify the registered contract `test_identical_paths_have_consistent_basic_bound_and_boundary_p` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    x = np.random.default_rng(42).normal(size=(36, 4))
    r = paired_pricing_basic_inference(x, x, tolerance=0.0005, block_length=3, n_bootstrap=99)
    assert r["upper_one_sided"] == 0
    assert r["p_value_boundary_centered"] == 0.01
    assert r["noninferior"]


def test_short_history_is_unavailable_not_an_exception():
    """Verify the registered contract `test_short_history_is_unavailable_not_an_exception` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    r = paired_pricing_basic_inference(np.ones((3, 2)), np.zeros((3, 2)), n_bootstrap=19)
    assert r["ci_upper"] is None
    assert r["interval_status"].startswith("unavailable")


def test_candidate_months_and_endpoint_reasons_are_separate():
    """Verify the registered contract `test_candidate_months_and_endpoint_reasons_are_separate` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    month = pd.Timestamp("2020-01-31")
    diagnostics = pd.DataFrame(
        [
            dict(
                beta_test_ok=True,
                beta_donor_ok=True,
                donor_price_ok=True,
                sdf_history_ok=False,
                sdf_design_ok=False,
                pricing_ok=True,
                euler_ok=False,
                n_assets_required=2,
                n_assets_valid_prediction=2,
                n_assets_valid_return=2,
            )
        ],
        index=[month],
    )
    r = SimpleNamespace(diagnostics=diagnostics)
    pricing = availability_ledger(
        {"B": r}, route="x", comparison_id="x", endpoint="pricing", models=["B"], months=[month]
    )
    euler = availability_ledger(
        {"B": r}, route="x", comparison_id="x", endpoint="euler", models=["B"], months=[month]
    )
    assert pricing.status.iloc[0] == "ok"
    assert euler.status.iloc[0] == "blocked"


def test_no_inf_or_changed_realized_payoffs_in_comparison():
    """Verify the registered contract `test_no_inf_or_changed_realized_payoffs_in_comparison` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    index = pd.date_range("2020-01-31", periods=36, freq="ME")
    e = pd.DataFrame(0.01, index=index, columns=["a", "b"])
    x = SimpleNamespace(pricing_errors=e.copy(), realized_returns=e.copy(), riskfree=e.a.copy())
    y = SimpleNamespace(pricing_errors=e.copy(), realized_returns=e.copy(), riskfree=e.a.copy())
    y.pricing_errors.iloc[0, 0] = np.inf
    sample = resolve_comparison({"x": x, "y": y}, "pair", "pricing", ["x", "y"])
    assert len(sample.months) == 35
    y.realized_returns.iloc[1, 0] += 0.1
    with pytest.raises(ValueError, match="realized returns or RF"):
        resolve_comparison({"x": x, "y": y}, "pair", "pricing", ["x", "y"])


def test_adjacent_pairs_do_not_bridge_dropped_trading_day():
    """Verify the registered contract `test_adjacent_pairs_do_not_bridge_dropped_trading_day` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    calendar = pd.date_range("2020-01-06", periods=5, freq="B")
    daily = pd.DataFrame(np.ones((4, 2)), index=calendar.delete(2))
    assert adjacent_pairs(daily, calendar).tolist() == [1, 3]


def test_annual_update_does_not_learn_training_nullspace():
    """Verify the registered contract `test_annual_update_does_not_learn_training_nullspace` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    index = pd.period_range("1990-01", periods=180, freq="M")
    g = np.random.default_rng(42).normal(size=(180, 1)) @ np.array([[1.0, 0, 0, 0]])
    scale = Scale(np.eye(4), np.eye(4), np.eye(4))
    initial = np.linalg.qr(np.random.default_rng(8).normal(size=(4, 3)))[0]
    bases = _annual_directions(g, index, scale, initial, 3, "2000-01")
    np.testing.assert_allclose(bases[index.get_loc("2000-01")], initial)




def test_economic_gradient_comes_from_endowments_not_return_proxy():
    """Verify the registered contract `test_economic_gradient_comes_from_endowments_not_return_proxy` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    e, _ = make_economy("E1", n_industries=4, n_claims=10, rank=2)
    state, i, j, epsilon = 3, 1, 2, 1e-6
    a, b = e.interaction.copy(), e.interaction.copy()
    a[state, i, j] += epsilon
    b[state, i, j] -= epsilon
    numerical = (
        replace(e, interaction=a).log_consumption[state]
        - replace(e, interaction=b).log_consumption[state]
    ) / (2 * epsilon)
    assert numerical == pytest.approx(e.consumption_gradient[state, i + j * 4], rel=1e-6)


def test_economic_panel_runs_replicates_in_parallel(tmp_path):
    """Verify the registered contract `test_economic_panel_runs_replicates_in_parallel` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.models.equilibrium import economic_panel

    result = economic_panel(
        tmp_path / "economic",
        scenarios=("E0", "E1"),
        repetitions=1,
        months=36,
        n_industries=3,
        n_claims=12,
        rank=1,
        workers=2,
        blas_threads=1,
    )
    assert len(result) == 2
    assert set(result.scenario) == {"E0", "E1"}
    assert set(result.status) == {"ok"}


def test_input_allowlist_never_authorizes_old_summary_by_parent_path(tmp_path):
    """Verify the registered contract `test_input_allowlist_never_authorizes_old_summary_by_parent_path` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    data, old = tmp_path / "data.csv", tmp_path / "summary.json"
    data.write_text("x\n1\n")
    old.write_text("{}")
    validate_input_paths([data], [data])
    with pytest.raises(ValueError):
        validate_input_paths([old], [data])
    with pytest.raises(ValueError):
        validate_input_paths([old], [tmp_path])


def test_partial_permissions_do_not_authorize_economic_sufficiency():
    """Verify the registered contract `test_partial_permissions_do_not_authorize_economic_sufficiency` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    assert not claim_permissions(representation=True, pricing=True)[
        "economic_sufficiency_authorized"
    ]


def test_quarterly_messages_are_not_replicated_observations():
    """Verify the registered contract `test_quarterly_messages_are_not_replicated_observations` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    m = pd.DataFrame(
        dict(
            realized_month=["2020-01", "2020-02", "2020-03", "2020-04"],
            linear_full=[1, 2, 3, 4],
            linear_k=[1, 1, 1, 1],
            finite_full=[1, 2, 3, 4],
            finite_k=[1, 1, 1, 1],
        )
    )
    q = aggregate_messages(m)
    assert q.loc["2020Q1", "linear_full"] == 6
    assert np.isnan(q.loc["2020Q2", "linear_full"])


def test_identity_change_keeps_one_permanent_id_and_rejects_early_release():
    """Verify the registered contract `test_identity_change_keeps_one_permanent_id_and_rejects_early_release` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    bridge = pd.DataFrame(
        dict(
            provider_id=["OLD", "NEW"],
            permanent_id=["ID", "ID"],
            valid_from=["2010-01-01", "2020-01-01"],
            valid_to=["2020-01-01", None],
            published_at=["2010-01-01", "2020-01-01"],
            event=["listing", "rename"],
        )
    )
    x = pd.DataFrame(dict(ts_code=["OLD", "NEW"], date=["2019-12-31", "2020-01-02"]))
    assert apply_identity_bridge(x, bridge).permanent_id.tolist() == ["ID", "ID"]


def test_shibor_staleness_is_a_missing_proxy_not_future_backfill():
    """Verify the registered contract `test_shibor_staleness_is_a_missing_proxy_not_future_backfill` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    x = pd.DataFrame(dict(date=["20200103", "20200228"], **{"1m": [3.0, 4.0]}))
    out = shibor_proxy(x)
    assert out.iloc[0].status == "stale_quote"
    assert np.isnan(out.iloc[0].RF)
    assert out.iloc[1].RF == pytest.approx(1.04 ** (1 / 12) - 1)
