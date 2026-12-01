"""Regression tests for the test supplement s component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from scripts import run_registered
from src.cli import load_config
from src.experiments.inference import paired_pricing_basic_inference, simultaneous_alpha_blocks
from src.experiments.supplement import validate_supplement_s_config

ROOT = Path(__file__).resolve().parents[1]


def test_supplement_s_is_isolated_and_lowers_only_the_sdf_history_gate():
    """Verify the registered contract `test_supplement_s_is_isolated_and_lowers_only_the_sdf_history_gate` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    baseline = load_config(ROOT / "configs" / "separated.yaml")
    supplement = load_config(ROOT / "configs" / "supplement_s.yaml")
    audit = validate_supplement_s_config(supplement, baseline)

    assert audit["stage"] == "supplement"
    assert audit["task"] == "S"
    assert audit["baseline_sdf_min_obs"] == 96
    assert audit["supplement_sdf_min_obs"] == 84
    assert audit["allow_noncontiguous_calendar"] is True
    assert audit["independent_relaxations"]["pca_min_obs"] == 84
    assert audit["independent_relaxations"]["kns_min_obs"] == 48
    assert audit["independent_relaxations"]["complement_max_gross_leverage"] == 15.0
    assert audit["independent_relaxations"]["pricing_audit_block_length"] == 2
    baseline_pricing = deepcopy(baseline["pricing"])
    supplement_pricing = deepcopy(supplement["pricing"])
    baseline_pricing.pop("sdf_min_obs")
    supplement_pricing.pop("sdf_min_obs")
    assert supplement_pricing == baseline_pricing


def test_gapped_calendar_is_available_only_when_explicitly_relaxed():
    """Verify the registered contract `test_gapped_calendar_is_available_only_when_explicitly_relaxed` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(7)
    left = rng.normal(size=(30, 3))
    right = rng.normal(size=(30, 3))
    dates = np.arange("2000-01", "2002-07", dtype="datetime64[M]")
    dates[15:] += np.timedelta64(2, "M")

    primary = paired_pricing_basic_inference(
        left, right, dates=dates, block_length=12, n_bootstrap=19
    )
    sensitivity = paired_pricing_basic_inference(
        left,
        right,
        dates=dates,
        block_length=12,
        n_bootstrap=19,
        allow_noncontiguous=True,
    )
    assert primary["interval_status"] == "unavailable_noncontiguous_calendar"
    assert sensitivity["interval_status"] == "available"
    assert "sensitivity" in sensitivity["interval_method"]
    assert sensitivity["calibration_status"] == "uncalibrated_gapped_sequence_sensitivity"


def test_registered_graph_contains_standalone_supplement_stage():
    """Verify the registered contract `test_registered_graph_contains_standalone_supplement_stage` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    jobs = yaml.safe_load((ROOT / "configs" / "registered_runs.yaml").read_text())["jobs"]
    job = next(item for item in jobs if item["id"] == "supplement_S")
    assert job["stage"] == "supplement"
    assert set(job["needs"]) == {"S", "conditional_pricing_calibration"}
    assert job["argv"][0] == "supplement-s"
    assert "{run_root}/supplement/S" in job["argv"]


def test_registered_runner_recognizes_completed_supplement(tmp_path):
    """Verify the registered contract `test_registered_runner_recognizes_completed_supplement` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    (tmp_path / "supplement_manifest.json").write_text(
        '{"status": "completed"}\n', encoding="utf-8"
    )
    assert run_registered._native_output_complete({"id": "supplement_S"}, tmp_path)


def test_complement_gapped_relaxation_is_explicitly_sensitivity_only():
    """Verify the registered contract `test_complement_gapped_relaxation_is_explicitly_sensitivity_only` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(11)
    benchmark = rng.normal(size=(14, 2))
    returns = benchmark @ np.array([[0.2], [-0.1]]) + rng.normal(scale=0.1, size=(14, 1))
    dates = np.arange("2000-01", "2001-03", dtype="datetime64[M]")
    dates[7:] += np.timedelta64(2, "M")
    primary = simultaneous_alpha_blocks(
        returns, benchmark, dates=dates, block_length=6, n_bootstrap=19
    )
    relaxed = simultaneous_alpha_blocks(
        returns,
        benchmark,
        dates=dates,
        block_length=6,
        n_bootstrap=19,
        minimum_months=12,
        allow_noncontiguous=True,
    )
    assert primary["status"] == "unavailable_calendar_or_history"
    assert relaxed["status"] == "available_conditional_uncalibrated"
    assert relaxed["calibration_status"] == "uncalibrated_gapped_sequence_sensitivity"
    assert "sensitivity" in relaxed["method"]
