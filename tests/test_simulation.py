"""Regression tests for the test simulation component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from src.experiments.simulation import (
    SCENARIOS,
    MonteCarloPlan,
    SimulationConfig,
    bounded_log_mgf,
    bounded_shocks,
    noncommuting_pair,
    oracle_metrics,
    positive_sdf_payoffs,
    run_monte_carlo,
    simulate_world,
)


def _config(scenario="S1"):
    """Build the controlled fixture required by `_config`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param scenario: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return SimulationConfig(scenario=scenario, n_industries=4, n_assets=20, n_months=30)


def test_bounded_shocks_have_registered_moments_and_finite_mgf():
    """Verify the registered contract `test_bounded_shocks_have_registered_moments_and_finite_mgf` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    shocks = bounded_shocks(np.random.default_rng(554), (200000,))
    assert abs(shocks.mean()) < 0.015
    assert abs(shocks.var() - 1) < 0.025
    empirical = np.exp(0.3 * shocks).mean()
    assert abs(empirical - np.exp(bounded_log_mgf(0.3))) < 0.004
    assert np.isfinite(bounded_log_mgf(np.array([-1e4, 1e4]))).all()


def test_independent_positive_sdf_euler_moments_without_sample_normalization():
    """Verify the registered contract `test_independent_positive_sdf_euler_moments_without_sample_normalization` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(55)
    common = bounded_shocks(rng, (120000, 3))
    idio = bounded_shocks(rng, (120000, 4))
    returns, sdf = positive_sdf_payoffs(
        common,
        idio,
        np.array([[0.1, 0.04, 0.03], [-0.1, 0.01, 0.1], [0.03, -0.08, 0.04], [0, 0, 0]]),
        np.array([0.08, -0.04, 0.07]),
        np.array([0.03, 0.07, 0.05, 0.02]),
    )
    assert np.all(returns > 0) and np.all(sdf > 0)
    moments = sdf[:, None] * returns
    standardized_error = np.abs(moments.mean(axis=0) - 1) / (
        moments.std(axis=0, ddof=1) / np.sqrt(len(moments))
    )
    assert np.max(standardized_error) < 4.5
    assert abs(sdf.mean() - np.exp(-0.002)) < 0.003
    # SDF scaling is population based: realized sample moments are not exactly 1.
    assert not np.allclose(moments.mean(axis=0), 1, rtol=0, atol=1e-10)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_eight_worlds_are_reproducible_finite_and_stable(scenario):
    """Verify the registered contract `test_eight_worlds_are_reproducible_finite_and_stable` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param scenario: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    first, second = simulate_world(_config(scenario)), simulate_world(_config(scenario))
    np.testing.assert_array_equal(first.daily_returns, second.daily_returns)
    np.testing.assert_array_equal(first.monthly_test, second.monthly_test)
    assert np.isfinite(first.daily_returns).all()
    assert np.all(first.monthly_test > 0) and np.all(first.true_sdf > 0)
    assert first.metadata["max_operator_norm"] < 0.95
    assert "layer_C" in first.metadata["not_implemented"]


def test_static_volatility_world_has_no_true_structural_news():
    """Verify the registered contract `test_static_volatility_world_has_no_true_structural_news` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    world = simulate_world(_config("S0"))
    assert np.all(world.true_news == 0)
    np.testing.assert_array_equal(world.true_operators[0], world.true_operators[-1])
    assert np.std(world.daily_returns[:60]) != np.std(world.daily_returns[-60:])


def test_s2_global_changes_high_rank_but_ideal_sensitivity_is_low_rank():
    """Verify the registered contract `test_s2_global_changes_high_rank_but_ideal_sensitivity_is_low_rank` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    world = simulate_world(replace(_config("S2"), n_months=120))
    change_rank = np.linalg.matrix_rank(world.true_news)
    assert change_rank > world.config.true_rank
    assert oracle_metrics(world)["true_sensitivity_retained"] > 1 - 1e-12
    spectrum = oracle_metrics(world)["true_sensitivity_eigenvalues"]
    assert spectrum[world.config.true_rank - 1] > 0.03
    assert spectrum[world.config.true_rank] < 1e-12
    # Dense co-pricing coordinates must not be mislabeled sparse signals.
    assert np.count_nonzero(np.abs(world.truth_basis) > 1e-10) == world.truth_basis.size


def test_rotating_counterexample_defeats_frozen_true_basis():
    """Verify the registered contract `test_rotating_counterexample_defeats_frozen_true_basis` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    world = simulate_world(_config("S3"))
    assert oracle_metrics(world)["true_fixed_basis_future_retained"] < 0.01


def test_existing_factors_exactly_span_new_news():
    """Verify the registered contract `test_existing_factors_exactly_span_new_news` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    world = simulate_world(_config("S5"))
    realized = world.true_news @ world.truth_basis
    scale = world.config.signal_strength / np.sqrt(world.config.true_rank)
    np.testing.assert_allclose(realized / scale, world.baseline_factors, atol=1e-12)


def test_noncommuting_spectrum_counterexample():
    """Verify the registered contract `test_noncommuting_spectrum_counterexample` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    first, second = noncommuting_pair(4)
    np.testing.assert_allclose(np.linalg.eigvalsh(first), np.linalg.eigvalsh(second))
    world = simulate_world(_config("S7"))
    assert world.metadata["commutator_frobenius"] > 0.01
    assert abs(world.metadata["ordered_AB_value"] - world.metadata["ordered_BA_value"]) > 0.01
    assert np.all(world.true_news == 0)  # deterministic schedule, not new information


def failing_pipeline(world):
    """Build the controlled fixture required by `failing_pipeline`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param world: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    raise RuntimeError("registered synthetic failure")


def test_streaming_mc_saves_failures_and_deterministic_resume(tmp_path):
    """Verify the registered contract `test_streaming_mc_saves_failures_and_deterministic_resume` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    plan = MonteCarloPlan(scenarios=("S1", "S2"), n_replicates=2)
    result = run_monte_carlo(_config(), plan, tmp_path / "ok")
    assert result["n_total"] == 4 and result["n_failed"] == 0
    before = (tmp_path / "ok/S1/replicate_00000.json").read_text()
    run_monte_carlo(_config(), replace(plan, workers=1), tmp_path / "ok")
    assert before == (tmp_path / "ok/S1/replicate_00000.json").read_text()
    failed = run_monte_carlo(_config(), plan, tmp_path / "failed", failing_pipeline)
    assert failed["n_failed"] == 4 and failed["status"] == "failure_gate_failed"
    assert failed["n_remaining"] == 4
    saved = json.loads((tmp_path / "failed/S1/replicate_00000.json").read_text())
    assert "registered synthetic failure" in saved["error"]


def test_mc_seed_change_exits_without_deleting_campaign(tmp_path):
    """Verify the registered contract `test_mc_seed_change_exits_without_deleting_campaign` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = tmp_path / "campaign"
    plan = MonteCarloPlan(scenarios=("S1",), n_replicates=1)
    first = _config()
    run_monte_carlo(first, plan, output)
    stale = output / "stale-derived-file.txt"
    stale.write_text("old protocol")
    changed = replace(first, seed=43)
    with pytest.raises(ValueError, match="random seed changed"):
        run_monte_carlo(changed, plan, output)
    assert stale.read_text() == "old protocol"


def test_mc_resume_retries_non_ok_child_checkpoint(tmp_path):
    """Verify the registered contract `test_mc_resume_retries_non_ok_child_checkpoint` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = tmp_path / "campaign"
    plan = MonteCarloPlan(scenarios=("S1",), n_replicates=1)
    run_monte_carlo(_config(), plan, output)
    checkpoint = output / "S1/replicate_00000.json"
    record = json.loads(checkpoint.read_text())
    record["status"] = "failed_worker"
    checkpoint.write_text(json.dumps(record))
    resumed = run_monte_carlo(_config(), plan, output)
    assert resumed["n_failed"] == 0
    assert json.loads(checkpoint.read_text())["status"] == "ok"


def test_mc_target_count_can_expand_and_reuses_addressed_checkpoints(tmp_path):
    """Verify the registered contract `test_mc_target_count_can_expand_and_reuses_addressed_checkpoints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = tmp_path / "campaign"
    plan = MonteCarloPlan(scenarios=("S1",), n_replicates=2)
    first = run_monte_carlo(_config(), plan, output)
    checkpoint = output / "S1/replicate_00000.json"
    before = checkpoint.read_bytes()
    # Simulate the manifest written by the pre-expansion implementation.
    manifest_path = output / "mc_manifest.json"
    legacy_manifest = json.loads(manifest_path.read_text())
    legacy_manifest["plan"]["n_replicates"] = 2
    manifest_path.write_text(json.dumps(legacy_manifest))

    expanded = run_monte_carlo(_config(), replace(plan, n_replicates=4), output)

    assert first["n_total"] == 2
    assert expanded["n_total"] == 4
    assert expanded["n_remaining"] == 0
    assert expanded["replicates_per_scenario"] == 4
    assert checkpoint.read_bytes() == before
    assert (output / "S1/replicate_00003.json").is_file()
    assert json.loads(manifest_path.read_text())["plan"]["n_replicates"] == 4


def test_mc_summary_ignores_checkpoints_outside_current_target(tmp_path):
    """Verify the registered contract `test_mc_summary_ignores_checkpoints_outside_current_target` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = tmp_path / "campaign"
    plan = MonteCarloPlan(scenarios=("S1",), n_replicates=3)
    run_monte_carlo(_config(), plan, output)

    reduced = run_monte_carlo(_config(), replace(plan, n_replicates=2), output)

    assert reduced["n_total"] == 2
    assert reduced["expected_replicates"] == 2
    assert reduced["n_remaining"] == 0
    assert (output / "S1/replicate_00002.json").is_file()


def test_parallel_matches_sequential(tmp_path):
    """Verify the registered contract `test_parallel_matches_sequential` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    plan = MonteCarloPlan(scenarios=("S2",), n_replicates=3)
    run_monte_carlo(_config(), plan, tmp_path / "serial")
    run_monte_carlo(_config(), replace(plan, workers=2), tmp_path / "parallel")
    for replicate in range(3):
        serial = json.loads((tmp_path / f"serial/S2/replicate_{replicate:05d}.json").read_text())
        parallel = json.loads(
            (tmp_path / f"parallel/S2/replicate_{replicate:05d}.json").read_text()
        )
        assert serial["result"] == parallel["result"]


def test_memory_gate_prevents_oversized_job(tmp_path):
    """Verify the registered contract `test_memory_gate_prevents_oversized_job` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with pytest.raises(ValueError, match="memory"):
        run_monte_carlo(_config(), MonteCarloPlan(max_memory_gib=0.001), tmp_path)
