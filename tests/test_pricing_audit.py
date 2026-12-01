"""Regression tests for the test pricing audit component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.experiments.pricing_audit import (
    availability_ledger,
    paired_loss_table,
    resolve_comparison,
    write_pricing_audit,
)


def _months(n=18, start="2010-01"):
    """Build the controlled fixture required by `_months`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param n: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.period_range(start, periods=n, freq="M").to_timestamp("M")


def _frame(months, assets, seed, scale=0.02, drift=0.0):
    """Build the controlled fixture required by `_frame`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param months: Input argument used by this operation.
    :param assets: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :param scale: Input argument used by this operation.
    :param drift: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(drift, scale, size=(len(months), len(assets))),
        index=months,
        columns=assets,
    )


def _result(months, assets, seed, drift=0.0, weight_ok=True, beta_ok=True):
    """Build the controlled fixture required by `_result`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param months: Input argument used by this operation.
    :param assets: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :param drift: Input argument used by this operation.
    :param weight_ok: Input argument used by this operation.
    :param beta_ok: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    base = _frame(months, assets, seed)
    diagnostics = pd.DataFrame(
        {
            "origin_month": months - pd.offsets.MonthEnd(1),
            "n_assets_required": len(assets),
            "n_assets_valid_prediction": len(assets),
            "n_assets_valid_return": len(assets),
            "beta_test_ok": beta_ok,
            "beta_donor_ok": beta_ok,
            "donor_price_ok": beta_ok,
            "sdf_history_ok": beta_ok,
            "sdf_design_ok": beta_ok,
            "w0_available": weight_ok,
            "pricing_ok": beta_ok,
            "euler_ok": beta_ok,
            "fmb_status": "estimated",
            "sdf_fit_status": "fitted",
            "beta_factor_design_rank": 6,
            "beta_factor_design_n_rows": 60,
            "beta_factor_design_n_columns": 6,
            "beta_factor_design_column_nullity": 0,
            "sdf_design_rank": 12,
            "sdf_design_n_rows": 60,
            "sdf_design_n_columns": 12,
            "sdf_design_column_nullity": 0,
            "sdf_rf_residual_max": 1e-12,
            "sdf_kkt_residual": 1e-10,
        },
        index=months,
    )
    moment_columns = [
        "rf:1",
        *[f"{asset}:1" for asset in assets],
        *[f"{asset}:q" for asset in assets],
    ]
    moments = pd.DataFrame(
        np.zeros((len(months), len(moment_columns))),
        index=months,
        columns=moment_columns,
    )
    weights = pd.DataFrame(
        np.eye(len(moment_columns)), index=moment_columns, columns=moment_columns
    )
    if not weight_ok:
        weights.iloc[:, :] = np.nan
    return SimpleNamespace(
        pricing_errors=base,
        euler_moments=moments,
        evaluation_weight=weights,
        diagnostics=diagnostics,
        config=SimpleNamespace(beta_ridge=0.001, price_ridge=0.001, sdf_ridge=0.001),
        summary={},
    )


def _results(months, assets, weight_ok=True):
    """Build the controlled fixture required by `_results`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param months: Input argument used by this operation.
    :param assets: Input argument used by this operation.
    :param weight_ok: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    base = _result(months, assets, 1)
    op = _result(months, assets, 2, drift=0.004, weight_ok=weight_ok)
    allnews = _result(months, assets, 3, drift=-0.002, weight_ok=weight_ok)
    ff3 = _result(months, assets, 4, drift=0.001, weight_ok=weight_ok)
    return {
        "FF3": ff3,
        "B": base,
        "B_OP": op,
        "B_ALLNEWS": allnews,
    }


def test_resolve_comparison_rejects_a_different_asset_menu():
    """Verify the registered contract `test_resolve_comparison_rejects_a_different_asset_menu` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = _months()
    assets = ["a", "b", "c"]
    results = _results(months, assets)
    results["B_OP"].pricing_errors = results["B_OP"].pricing_errors[["c", "b"]]
    with pytest.raises(ValueError, match="asset menu"):
        resolve_comparison(results, "core", "pricing", ["B", "B_OP"])


def test_resolve_comparison_uses_a_declared_model_set_and_full_integer_labels():
    """Verify the registered contract `test_resolve_comparison_uses_a_declared_model_set_and_full_integer_labels` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = _months()
    assets = ["a", "b", "c"]
    results = _results(months, assets)
    sample = resolve_comparison(results, "core_pricing", "pricing", ["B", "B_OP"])
    assert len(sample.months) == len(months)
    assert list(sample.assets) == assets
    assert sample.calendar_contiguous
    assert sample.n_runs == 1
    assert json.loads(sample.sample_id)["models"] == ["B", "B_OP"]
    assert (
        resolve_comparison(results, "core_pricing", "pricing", ["B", "B_OP"]).sample_id
        == sample.sample_id
    )


def test_euler_comparison_requires_one_shared_finite_weight():
    """Verify the registered contract `test_euler_comparison_requires_one_shared_finite_weight` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = _months()
    assets = ["a", "b"]
    results = _results(months, assets, weight_ok=False)
    with pytest.raises(ValueError, match="shared W0"):
        resolve_comparison(
            results, "core_euler", "euler", ["B", "B_OP"], require_shared_weight=True
        )


def test_euler_weight_is_exactly_symmetric_psd_under_extreme_scaling():
    """Verify the registered contract `test_euler_weight_is_exactly_symmetric_psd_under_extreme_scaling` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    from src.models.pricing import euler_weight

    rng = np.random.default_rng(42)
    payoffs = rng.normal(size=(120, 12)) * np.geomspace(1e-5, 1e5, 12)
    weight = euler_weight(payoffs)
    assert np.array_equal(weight, weight.T)
    assert np.linalg.eigvalsh(weight).min() >= -1e-10


def test_paired_inference_refuses_a_gapped_calendar_and_keeps_the_point_estimate():
    """Verify the registered contract `test_paired_inference_refuses_a_gapped_calendar_and_keeps_the_point_estimate` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = pd.to_datetime(["2010-01-31", "2010-02-28", "2010-04-30", "2010-05-31"])
    assets = ["a", "b"]
    results = _results(months, assets)
    sample = resolve_comparison(results, "op_vs_base_pricing", "pricing", ["B_OP", "B"])
    pairs = paired_loss_table(
        results,
        {"op_vs_base_pricing": sample},
        route="test",
        benchmark="B",
        tolerance=0.0005,
        block_length=2,
        n_bootstrap=99,
        seed=1,
    )
    row = pairs.iloc[0]
    assert not row["calendar_contiguous"]
    assert row["interval_status"] == "unavailable_noncontiguous_calendar"
    assert row["upper_one_sided_bps_month"] is None
    assert row["delta_bps_month"] is not None


def test_empty_comparison_explicitly_withholds_formal_decision():
    """Verify the registered contract `test_empty_comparison_explicitly_withholds_formal_decision` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    results = _results(_months(), ["a", "b"])
    results["B_OP"].pricing_errors.iloc[:, :] = np.nan
    sample = resolve_comparison(results, "op_vs_base_pricing", "pricing", ["B_OP", "B"])
    assert not len(sample.months)
    pairs = paired_loss_table(
        results,
        {"op_vs_base_pricing": sample},
        route="test",
        benchmark="B",
        tolerance=0.0005,
        block_length=2,
        n_bootstrap=19,
        seed=1,
    )
    assert pairs.iloc[0].formal_decision == "unavailable_sample"
    assert pairs.iloc[0].calibration_status == "unavailable"


def test_identical_residuals_give_zero_difference_and_degenerate_interval():
    """Verify the registered contract `test_identical_residuals_give_zero_difference_and_degenerate_interval` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = _months()
    assets = ["a", "b"]
    results = _results(months, assets)
    frame = results["B"].pricing_errors
    from src.experiments.inference import paired_pricing_basic_inference

    result = paired_pricing_basic_inference(
        frame.to_numpy(float),
        frame.to_numpy(float),
        dates=months,
        block_length=3,
        n_bootstrap=19,
        seed=1,
    )
    assert result["estimate_bps_month"] == pytest.approx(0.0, abs=1e-10)
    assert result["ci_lower"] == pytest.approx(0.0)
    assert result["ci_upper"] == pytest.approx(0.0)
    assert result["degenerate_zero_difference"]


def test_availability_ledger_records_the_first_blocking_reason():
    """Verify the registered contract `test_availability_ledger_records_the_first_blocking_reason` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    months = _months(4)
    assets = ["a", "b"]
    results = _results(months, assets)
    result = results["B"]
    result.diagnostics.loc[months[0], "beta_test_ok"] = False
    result.diagnostics.loc[months[0], "sdf_history_ok"] = False
    ledger = availability_ledger(
        results,
        route="test",
        comparison_id="core",
        endpoint="pricing",
        models=["B"],
        months=months,
    )
    first = ledger.iloc[0]
    assert first["status"] == "blocked"
    assert first["first_block"] == "insufficient_beta_history"
    assert "insufficient_sdf_history" not in first["reason_codes"]


def test_write_pricing_audit_emits_the_declared_canonical_files(tmp_path):
    """Verify the registered contract `test_write_pricing_audit_emits_the_declared_canonical_files` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    months = _months(24)
    assets = ["a", "b", "c"]
    results = _results(months, assets)
    summary, pairs = write_pricing_audit(
        tmp_path,
        route="test",
        results=results,
        benchmark="B",
        evaluation_start=months[0],
        evaluation_end=months[-1],
        tolerance=0.0005,
        block_length=3,
        n_bootstrap=49,
        seed=2,
        return_pairs=True,
    )
    for name in (
        "comparison_manifest.json",
        "comparison_samples.csv",
        "availability_ledger.csv",
        "first_eligible_months.csv",
        "paired_losses.csv",
        "stability_monthly.csv",
        "euler_components.csv",
        "h3_fullnews_audit.csv",
        "representation_results.csv",
        "audit_summary.json",
    ):
        assert (tmp_path / name).is_file(), name
    assert summary["n_comparisons"] >= 3
    assert len(pairs) == summary["paired_rows"]
    h3 = pd.read_csv(tmp_path / "h3_fullnews_audit.csv")
    assert h3.iloc[0]["comparator"] == "B_ALLNEWS"
    assert h3.iloc[0]["full_H3_status"].startswith("pricing_component_only")


def test_euler_distance_does_not_inherit_the_pricing_bps_margin_and_saves_draws(tmp_path):
    """Verify the registered contract `test_euler_distance_does_not_inherit_the_pricing_bps_margin_and_saves_draws` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    months = _months(24)
    results = _results(months, ["a", "b"])
    results["B_OP"].euler_moments.iloc[:, :] = 0.02
    write_pricing_audit(
        tmp_path,
        route="test",
        results=results,
        benchmark="B",
        evaluation_start=months[0],
        evaluation_end=months[-1],
        block_length=3,
        n_bootstrap=19,
    )
    paired = pd.read_csv(tmp_path / "paired_losses.csv")
    euler = paired[paired.endpoint == "euler"].iloc[0]
    assert pd.isna(euler.margin_bps_month) and pd.isna(euler.delta_bps_month)
    assert euler.decision_status == "descriptive_distance_no_registered_margin"
    assert euler.delta > 0 and euler.unit == "euler_distance"
    draws = np.load(tmp_path / "paired_draws" / euler.draws_artifact)
    assert len(draws["bootstrap_differences"]) == 19
    assert draws["joint_mean"].ndim == 1


def test_unavailable_shared_weight_still_has_month_by_month_distance_ledger(tmp_path):
    """Verify the registered contract `test_unavailable_shared_weight_still_has_month_by_month_distance_ledger` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    months = _months(24)
    results = _results(months, ["a", "b"], weight_ok=False)
    write_pricing_audit(
        tmp_path,
        route="test",
        results=results,
        benchmark="B",
        evaluation_start=months[0],
        evaluation_end=months[-1],
        block_length=3,
        n_bootstrap=19,
    )
    ledger = pd.read_csv(tmp_path / "availability_ledger.csv")
    blocked = ledger[ledger.comparison_id == "core_euler"]
    assert len(blocked) == 2 * len(months)
    assert blocked.status.eq("blocked").all()
    assert blocked.comparison_block.str.contains("W0").all()
