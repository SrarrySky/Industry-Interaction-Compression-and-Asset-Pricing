"""Regression tests for the test reporting component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.core.runtime import output_lock
from src.experiments.simulation import MonteCarloPlan, SimulationConfig, run_monte_carlo
from src.publication.reporting import (
    TABLE_NAMES,
    export_results,
    load_results,
    summarize_simulations,
)
from src.publication.visuals import _footnote, _forest, _save, _series


def _write_json(path, data):
    """Build the controlled fixture required by `_write_json`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param data: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_mc_missing_truth_failure_denominators_and_mcse(tmp_path):
    """Verify the registered contract `test_mc_missing_truth_failure_denominators_and_mcse` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = tmp_path / "mc"
    _write_json(
        root / "mc_manifest.json",
        {
            "plan": {"scenarios": ["S1"], "n_replicates": 4},
            "pipeline": "fixture.measured",
        },
    )
    for replica, value in enumerate((0.2, 0.4)):
        _write_json(
            root / "S1" / f"replicate_{replica:05d}.json",
            {
                "scenario": "S1",
                "replicate": replica,
                "status": "ok",
                "result": {
                    "measured_propagation_subspace_error": value,
                    "risk_price_interval_coverage": None,
                    "noninferiority_power": None,
                },
            },
        )
    _write_json(
        root / "S1/replicate_00002.json",
        {
            "scenario": "S1",
            "replicate": 2,
            "status": "failed",
            "error": "fit failed",
        },
    )
    # A stale cached summary must never replace the actual checkpoint records.
    _write_json(
        root / "mc_summary.json",
        {
            "by_scenario": {"S1": {"n_total": 99, "n_failed": 0}},
        },
    )
    result = summarize_simulations(root)
    row = result["table"].set_index("scenario").loc["S1"]
    assert row["n_attempted"] == 3 and row["n_failed"] == 1
    assert row["n_successful"] == 2 and row["n_not_attempted"] == 1
    assert row["projection_error"] == pytest.approx(0.3)
    assert row["projection_error_mcse"] == pytest.approx(0.1)
    assert pd.isna(row["coverage"]) and pd.isna(row["power"])
    assert result["failures"].iloc[0]["error"] == "fit failed"


def test_binary_rates_use_saved_outcomes_and_keep_attempts_visible(tmp_path):
    """Verify the registered contract `test_binary_rates_use_saved_outcomes_and_keep_attempts_visible` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    for replica, outcome in enumerate((0, 1, None)):
        _write_json(
            tmp_path / "mc/S4" / f"replicate_{replica:05d}.json",
            {
                "scenario": "S4",
                "replicate": replica,
                "status": "ok",
                "result": {
                    "zero_channel_rejection_conditional": outcome,
                },
            },
        )
    row = summarize_simulations(tmp_path / "mc")["table"].set_index("scenario").loc["S4"]
    assert row["n_attempted"] == 3 and row["size_conditional_n"] == 2
    assert row["size_conditional"] == 0.5
    assert 0 < row["size_conditional_lower"] < 0.5 < row["size_conditional_upper"] < 1
    assert row["size_conditional_status"] == "conditional_uncalibrated"


def test_table_export_preserves_matched_metric_and_missing_values(tmp_path):
    """Verify the registered contract `test_table_export_preserves_matched_metric_and_missing_values` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = tmp_path / "run"
    _write_json(
        root / "summary.json",
        {
            "evidence_level": "synthetic_A_B",
            "phase": "validation",
            "effective_train_months": 72,
            "effective_validation_months": 30,
            "test_months_accessed": 0,
        },
    )
    _write_json(
        root / "visual_payload.json",
        {
            "metadata": {"evidence_kind": "synthetic_A_B"},
            "pricing": [
                {"model": "FF5_MOM_OP", "metric": "pricing_rmse_increment", "estimate": 0.0}
            ],
        },
    )
    pd.DataFrame(
        [
            {
                "model": "FF5_MOM_OP",
                "pricing_loss_bps_month": 999,
                "matched_pricing_loss_bps_month": 12,
                "matched_euler_distance": None,
                "matched_pricing_months": 24,
            }
        ]
    ).to_csv(root / "model_comparison.csv", index=False)
    result = export_results(results=root, output=tmp_path / "export", include_figures=False)
    assert result["tables"] == len(TABLE_NAMES)
    for name in TABLE_NAMES:
        assert (tmp_path / "export/tables" / f"{name}.tex").exists()
        pd.read_csv(tmp_path / "export/tables" / f"{name}.csv")
    pricing = pd.read_csv(tmp_path / "export/tables/table4_pricing.csv").set_index("model")
    assert pricing.loc["FF5_MOM_OP", "pricing_loss_bps_month"] == 12
    assert pricing.loc["FF5_MOM_OP", "pricing_gain_bps_month"] == 0
    assert pd.isna(pricing.loc["FF5_MOM_OP", "euler_distance"])
    assert pd.isna(pricing.loc["DNI_FAITHFUL", "pricing_loss_bps_month"])
    assert pricing.loc["DNI_FAITHFUL", "status"] == "not_executed"
    data = pd.read_csv(tmp_path / "export/tables/table1_data.csv").set_index("component")
    assert pd.isna(data.loc["Final Test", "observations"])
    assert data.loc["Final Test", "test_months_accessed"] == 0
    risk = (tmp_path / "export/tables/table5_riskprices.tex").read_text()
    assert r"\label{tab:riskprices}" in risk and r"\textemdash" in risk
    manifest = json.loads((tmp_path / "export/export_manifest.json").read_text())
    recorded = {r["path"] for r in manifest["sources"]}
    assert str(root / "summary.json") in recorded
    assert all("sha256" not in record for record in manifest["sources"] + manifest["outputs"])


def test_saved_exposure_scatter_uses_past_beta_and_observed_saved_returns(tmp_path):
    """Verify the registered contract `test_saved_exposure_scatter_uses_past_beta_and_observed_saved_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    _write_json(tmp_path / "summary.json", {"phase": "validation"})
    primary = tmp_path / "pricing/FF5_MOM_OP"
    primary.mkdir(parents=True)
    pd.DataFrame({"month": ["2004-01-31", "2004-02-29"], "asset1": [0.01, 0.03]}).to_csv(
        primary / "predictions.csv", index=False
    )
    pd.DataFrame({"month": ["2004-01-31", "2004-02-29"], "asset1": [0.02, -0.01]}).to_csv(
        primary / "pricing_errors.csv", index=False
    )
    pd.DataFrame(
        {
            "month": ["2004-01-31", "2004-02-29"],
            "asset": ["asset1", "asset1"],
            "OP1": [1.0, 3.0],
        }
    ).to_csv(primary / "beta_history.csv", index=False)
    snapshot = load_results(tmp_path)
    row = snapshot["payload"]["asset_pricing"][0]
    assert row["beta"] == 2
    assert row["mean_return_bps"] == pytest.approx(250)
    assert snapshot["payload"]["metadata"]["asset_beta_factor"] == "OP1"


def test_actual_oracle_mc_exports_without_claiming_measured_recovery(tmp_path):
    """Verify the registered contract `test_actual_oracle_mc_exports_without_claiming_measured_recovery` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = tmp_path / "mc"
    run_monte_carlo(
        SimulationConfig(n_industries=2, n_assets=6, n_months=12, true_rank=1),
        MonteCarloPlan(scenarios=("S2",), n_replicates=1),
        root,
    )
    export_results(simulation=root, output=tmp_path / "export", include_figures=False)
    metrics = pd.read_csv(tmp_path / "export/data/monte_carlo_metrics.csv")
    assert "true_sensitivity_retained" in set(metrics["metric"])
    assert "measured_propagation_subspace_error" not in set(metrics["metric"])


def test_legacy_beta_header_is_read_without_shifting_factor_values(tmp_path):
    """Verify the registered contract `test_legacy_beta_header_is_read_without_shifting_factor_values` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    _write_json(tmp_path / "summary.json", {"phase": "validation"})
    primary = tmp_path / "pricing/FF5_MOM_OP"
    primary.mkdir(parents=True)
    (primary / "beta_history.csv").write_text(
        "month,n_obs,Mkt-RF,OP1\n2004-01-31,asset1,24,0.5,2.5\n", encoding="utf-8"
    )
    for name, value in (("predictions", 0.01), ("pricing_errors", 0.02)):
        pd.DataFrame({"month": ["2004-01-31"], "asset1": [value]}).to_csv(
            primary / f"{name}.csv", index=False
        )
    row = load_results(tmp_path)["payload"]["asset_pricing"][0]
    assert row["beta"] == 2.5 and row["mean_return_bps"] == pytest.approx(300)


def test_percentile_interval_need_not_contain_the_point_and_synthetic_scope_is_visible():
    """Verify the registered contract `test_percentile_interval_need_not_contain_the_point_and_synthetic_scope_is_visible` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    fig, ax = plt.subplots()
    assert _forest(
        ax,
        pd.DataFrame([{"factor": "OP1", "estimate": 0.0, "lower": 0.1, "upper": 0.2}]),
        "estimate",
        "factor",
        "Price",
        "Test",
    )
    _footnote(fig, {"metadata": {"evidence_kind": "synthetic_A_B"}})
    assert any("NOT AN EMPIRICAL MARKET RESULT" in text.get_text() for text in fig.texts)
    plt.close(fig)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="Invalid interval"):
        _forest(
            ax,
            pd.DataFrame([{"factor": "OP1", "estimate": 0.0, "lower": 0.2, "upper": 0.1}]),
            "estimate",
            "factor",
            "Price",
            "Test",
        )
    plt.close(fig)


def test_nonfinite_points_are_missing_and_source_output_identity_is_rejected(tmp_path):
    """Verify the registered contract `test_nonfinite_points_are_missing_and_source_output_identity_is_rejected` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    fig, ax = plt.subplots()
    assert not _series(
        ax,
        pd.DataFrame({"rank": [1, 2], "share": [np.inf, np.nan]}),
        "rank",
        "share",
        [],
        "Rank",
        "Share",
        "No evidence",
    )
    assert any("RESULT PENDING" == text.get_text() for text in ax.texts)
    plt.close(fig)
    with pytest.raises(ValueError, match="at least one"):
        export_results(output=tmp_path)
    with pytest.raises(ValueError, match="differ"):
        export_results(results=tmp_path, output=tmp_path)


def test_failed_render_preserves_existing_figure_and_export_lock_excludes_writers(tmp_path):
    """Verify the registered contract `test_failed_render_preserves_existing_figure_and_export_lock_excludes_writers` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    target = tmp_path / "figure.pdf"
    target.write_bytes(b"previous-complete-figure")
    fig, _ = plt.subplots()

    def fail_save(path, **kwargs):
        """Build the controlled fixture required by `fail_save`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param path: Input argument used by this operation.
        :param kwargs: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        path.write_bytes(b"partial")
        raise OSError("renderer failed")

    fig.savefig = fail_save
    with pytest.raises(OSError, match="renderer failed"):
        _save(fig, "figure", tmp_path, {})
    assert target.read_bytes() == b"previous-complete-figure"
    assert list(tmp_path.glob(".figure.*")) == []
    destination = tmp_path / "export"
    with output_lock(destination):
        with pytest.raises(RuntimeError, match="Another experiment"):
            export_results(results=tmp_path / "does-not-exist", output=destination)
