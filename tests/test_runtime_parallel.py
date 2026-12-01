"""Resource enforcement and scheduling-independent complete-pipeline replicas."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.cli import load_config
from src.core import runtime
from src.experiments.bootstrap_pipeline import _bootstrap_worker_config, _single_worker_resources
from src.experiments.inference import (
    FULL_PIPELINE_STAGES,
    BootstrapProtocol,
    full_pipeline_bootstrap,
)


def _sampler(rng):
    """Build the controlled fixture required by `_sampler`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param rng: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return rng.normal(size=(24, 3))


def _pipeline(data, rng):
    """Build the controlled fixture required by `_pipeline`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param data: Input argument used by this operation.
    :param rng: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return {
        "reestimated_stages": sorted(FULL_PIPELINE_STAGES),
        "mean": float(np.mean(data)),
        "independent_pipeline_draw": float(rng.normal()),
    }


def _failing_pipeline(data, rng):
    """Build the controlled fixture required by `_failing_pipeline`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param data: Input argument used by this operation.
    :param rng: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    raise ValueError("intentional failed complete-pipeline fit")


def _crash_once_pipeline(data, rng):
    """Build the controlled fixture required by `_crash_once_pipeline`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param data: Input argument used by this operation.
    :param rng: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    marker = Path(os.environ["LOWDIM_TEST_CRASH_ONCE_MARKER"])
    try:
        descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return {
            "reestimated_stages": sorted(FULL_PIPELINE_STAGES),
            "mean": float(np.mean(data)),
        }
    else:
        os.close(descriptor)
        os._exit(23)


def test_json_write_retries_a_transient_windows_file_lock(tmp_path, monkeypatch):
    """Verify the registered contract `test_json_write_retries_a_transient_windows_file_lock` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    destination = tmp_path / "result.json"
    destination.write_text('{"old": true}', encoding="utf-8")
    original_replace = Path.replace
    calls = 0

    def transient_lock(path, target):
        """Build the controlled fixture required by `transient_lock`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param path: Input argument used by this operation.
        :param target: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("transient Windows file lock")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", transient_lock)
    monkeypatch.setattr(runtime.time, "sleep", lambda _delay: None)

    runtime.write_json(destination, {"seed": 42})

    assert json.loads(destination.read_text(encoding="utf-8")) == {"seed": 42}
    assert calls == 2


def test_bootstrap_worker_resources_allow_no_memory_limit():
    """Verify the registered contract `test_bootstrap_worker_resources_allow_no_memory_limit` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    assert _single_worker_resources({"workers": 2, "blas_threads": 1}) == {
        "workers": 1,
        "blas_threads": 1,
    }
    assert _single_worker_resources({"workers": 2, "blas_threads": 1, "memory_limit_gib": 8}) == {
        "workers": 1,
        "blas_threads": 1,
        "memory_limit_gib": 4,
    }


def test_bootstrap_worker_omits_only_nonendpoint_nested_experiments():
    """Verify the registered contract `test_bootstrap_worker_omits_only_nonendpoint_nested_experiments` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    config = {
        "resources": {"workers": 3, "blas_threads": 1, "memory_limit_gib": 12},
        "directions": {"random_pricing_repetitions": 100, "selection_repetitions": 500},
        "pricing": {"sdf_window": 120},
        "pricing_assets": {"additional_families": ["momentum", "industry"]},
    }

    worker = _bootstrap_worker_config(config)

    assert worker["resources"] == {
        "workers": 1,
        "blas_threads": 1,
        "memory_limit_gib": 4,
        "artifact_mode": "metrics_only",
    }
    assert worker["directions"] == {
        "random_pricing_repetitions": 0,
        "selection_repetitions": 500,
    }
    assert worker["pricing"] == config["pricing"]
    assert worker["pricing_assets"] == {"additional_families": []}
    assert config["directions"]["random_pricing_repetitions"] == 100
    assert config["pricing_assets"]["additional_families"] == ["momentum", "industry"]


def test_current_process_uses_procfs_visible_pid():
    """Verify the registered contract `test_current_process_uses_procfs_visible_pid` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    process = runtime.current_process()
    if Path("/proc/self/stat").exists():
        assert process.pid == int(Path("/proc/self/stat").read_text().split(maxsplit=1)[0])
    assert process.memory_info().rss > 0
    observed = process.memory_info().rss / 2**30
    assert runtime.process_tree_rss_gib(process) > 0.9 * observed


def test_process_tree_rss_survives_windows_child_enumeration_failure():
    """Verify the registered contract `test_process_tree_rss_survives_windows_child_enumeration_failure` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    class Process:
        """Structured record or service object for the Process stage.

        The object keeps numerical outputs and provenance explicit so downstream
        analysis can distinguish unavailable evidence from a failed computation.
        """
        def memory_info(self):
            """Build the controlled fixture required by `memory_info`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :return: Result produced by this operation.
            """
            return SimpleNamespace(rss=2**30)

        def children(self, recursive=True):
            """Build the controlled fixture required by `children`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param recursive: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            raise OSError(1455, "page file too small")

    assert runtime.process_tree_rss_gib(Process()) == 1.0


def test_resources_are_optional_execution_controls(monkeypatch):
    """Verify the registered contract `test_resources_are_optional_execution_controls` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    monkeypatch.setattr(runtime, "hardware", lambda: {"cpu_quota": 4, "memory_limit_gib": 10})
    runtime.validate_resources({"workers": 3, "blas_threads": 2})
    with pytest.raises(ValueError, match="positive integers"):
        runtime.validate_resources({"workers": 1.5})
    with pytest.raises(ValueError, match="memory_limit_gib"):
        runtime.validate_resources({"memory_limit_gib": 0})
    with pytest.raises(ValueError, match="wall_time_minutes"):
        runtime.validate_resources({"wall_time_minutes": 0})
    with pytest.raises(ValueError, match="min_free_disk_gib"):
        runtime.validate_resources({"min_free_disk_gib": -1})


def test_free_disk_guard_and_exclusive_output(tmp_path):
    """Verify the registered contract `test_free_disk_guard_and_exclusive_output` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with pytest.raises(OSError, match="Free disk"):
        runtime.check_free_disk(tmp_path, float("inf"))
    with runtime.output_lock(tmp_path):
        with pytest.raises(RuntimeError, match="owns output directory"):
            with runtime.output_lock(tmp_path):
                pass


def test_formal_profiles_inherit_scientific_configuration():
    """Verify the registered contract `test_formal_profiles_inherit_scientific_configuration` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    root = Path(__file__).resolve().parents[1]
    public = load_config(root / "configs/public.yaml")
    separated = load_config(root / "configs/separated.yaml")
    simulation = load_config(root / "configs/simulation.yaml")
    assert "memory_limit_gib" not in public["resources"]
    assert "wall_time_minutes" not in public["resources"]
    assert "min_free_disk_gib" not in public["resources"]
    assert "max_memory_gib" not in simulation["monte_carlo"]
    assert "wall_time_minutes" not in simulation["monte_carlo"]
    assert "min_free_disk_gib" not in simulation["monte_carlo"]
    assert public["operator"]["window"] == 756
    # Full-integer search to the branch configuration cap; actual execution is
    # truncated by the numerical rank and valid gradient count.
    assert public["directions"]["candidates"] == 144
    assert public["directions"]["configuration_cap"] == 144
    assert separated["directions"]["candidates"] == 144
    assert load_config(root / "configs/stress49.yaml")["directions"]["configuration_cap"] == 324
    assert load_config(root / "configs/china.yaml")["directions"]["configuration_cap"] == 82
    assert public["evidence_level"] == "P_public_overlapping_portfolios"
    assert separated["evidence_level"] == "S_stock_identifiers_separated"
    assert simulation["monte_carlo"]["n_replicates"] == 1000
    assert simulation["monte_carlo"]["artifact_retention"] == "checkpoint"
    assert public["bootstrap"]["n_replicates"] == 500
    assert public["bootstrap"]["artifact_retention"] == "checkpoint"
    assert separated["bootstrap"]["n_replicates"] == 500




def test_parallel_bootstrap_matches_serial_and_resumes_with_new_workers(tmp_path):
    """Verify the registered contract `test_parallel_bootstrap_matches_serial_and_resumes_with_new_workers` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    protocol = BootstrapProtocol(n_replicates=4, max_memory_gib=4.0)
    context = {"model": "iid_normal_24_by_3"}
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    first = full_pipeline_bootstrap(
        _sampler, _pipeline, serial, protocol, registered_context=context
    )
    second = full_pipeline_bootstrap(
        _sampler,
        _pipeline,
        parallel,
        replace(protocol, workers=2),
        registered_context=context,
    )
    assert first["n_replicates"] == second["n_replicates"] == 4
    assert first["n_failed"] == second["n_failed"] == 0
    for replicate in range(4):
        name = f"bootstrap_{replicate:05d}.json"
        a = json.loads((serial / name).read_text())
        b = json.loads((parallel / name).read_text())
        assert a["result"] == b["result"]
    before = (parallel / "bootstrap_00000.json").read_bytes()
    full_pipeline_bootstrap(_sampler, _pipeline, parallel, protocol, registered_context=context)
    assert (parallel / "bootstrap_00000.json").read_bytes() == before


def test_parallel_bootstrap_saves_failures(tmp_path):
    """Verify the registered contract `test_parallel_bootstrap_saves_failures` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    summary = full_pipeline_bootstrap(
        _sampler,
        _failing_pipeline,
        tmp_path,
        BootstrapProtocol(n_replicates=3, workers=2),
        registered_context={"model": "iid_normal_24_by_3"},
    )
    assert summary["n_failed"] == summary["n_replicates"] == 3
    assert summary["status"] == "failure_gate_failed"
    assert (
        "intentional failed" in json.loads((tmp_path / "bootstrap_00000.json").read_text())["error"]
    )


def test_parallel_bootstrap_restarts_broken_pool_and_requeues_address(tmp_path, monkeypatch):
    """Verify the registered contract `test_parallel_bootstrap_restarts_broken_pool_and_requeues_address` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    marker = tmp_path / "crashed_once"
    monkeypatch.setenv("LOWDIM_TEST_CRASH_ONCE_MARKER", str(marker))

    summary = full_pipeline_bootstrap(
        _sampler,
        _crash_once_pipeline,
        tmp_path / "bootstrap",
        BootstrapProtocol(n_replicates=1, workers=2),
        registered_context={"model": "crash_once_then_complete"},
    )

    record = json.loads((tmp_path / "bootstrap/bootstrap_00000.json").read_text())
    assert record["status"] == "ok"
    assert summary["n_failed"] == 0
    assert summary["n_remaining"] == 0
    assert summary["worker_pool_restarts"] == 1


def test_sensitivity_driver_plans_then_executes_small_independent_designs(tmp_path):
    """Verify the registered contract `test_sensitivity_driver_plans_then_executes_small_independent_designs` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import os
    import subprocess
    import sys


    root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "simulation.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "simulation": {
                    "n_industries": 2,
                    "n_assets": 8,
                    "n_months": 12,
                    "days_per_month": 2,
                    "true_rank": 1,
                },
                "monte_carlo": {
                    "scenarios": ["S1"],
                    "n_replicates": 1,
                    "workers": 1,
                    "max_memory_gib": 4.0,
                },
                "registered_sensitivities": {
                    "signal_strength": [0.02, 0.04],
                    "paired_conditional_block_lengths": [6, 12],
                },
            }
        )
    )
    environment = dict(os.environ, PYTHONPATH=str(root))
    output = tmp_path / "sensitivity"
    command = [
        sys.executable,
        str(root / "scripts/run_sensitivity.py"),
        "--config",
        str(config_path),
        "--output",
        str(output),
        "--mode",
        "oracle",
    ]
    planned = subprocess.run(command, cwd=root, env=environment, text=True, capture_output=True)
    assert planned.returncode == 0, planned.stderr
    plan = json.loads((output / "sensitivity_plan.json").read_text())
    assert len(plan["cases"]) == 2
    assert "paired_conditional_block_lengths" in plan["excluded_registered_parameters"]
    assert not (output / "baseline/mc_summary.json").exists()
    executed = subprocess.run(
        command + ["--execute"], cwd=root, env=environment, text=True, capture_output=True
    )
    assert executed.returncode == 0, executed.stderr
    for case in plan["cases"]:
        summary = json.loads((Path(case["output"]) / "mc_summary.json").read_text())
        assert summary["n_total"] == 1
        assert summary["n_failed"] == 0
    rejected = subprocess.run(
        command + ["--parameters", "paired_conditional_block_lengths"],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert rejected.returncode == 2
    assert "Unsupported or unregistered" in rejected.stderr


def test_compaction_policy_preserves_every_planned_resume_artifact(tmp_path):
    """Verify the registered contract `test_compaction_policy_preserves_every_planned_resume_artifact` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    trace = tmp_path / "pricing/large_beta_history.csv"
    trace.parent.mkdir()
    trace.write_text("asset,month,beta\na,2000-01,1.5\n")
    (tmp_path / "summary.json").write_text('{"selected_k": 1}')
    (tmp_path / "model_comparison.csv").write_text("model,loss\nFF3,1\n")
    record = runtime.retain_pipeline_artifacts(
        tmp_path, "compact", provenance={"seed": 42, "replicate": 3}
    )
    assert trace.exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "model_comparison.csv").exists()
    assert record["removed_files"] == []
    assert record["removed_bytes"] == 0
    assert json.loads((tmp_path / "replicate_provenance.json").read_text())["replicate"] == 3
    first = tmp_path / "first"
    first.mkdir()
    (first / "trace.npz").write_bytes(b"full trace")
    retained = runtime.retain_pipeline_artifacts(first, "compact", keep_full=True)
    assert retained["full_trace_retained"]
    assert (first / "trace.npz").exists()


def test_checkpoint_retention_preserves_successful_pipeline_for_resume(tmp_path):
    """Verify the registered contract `test_checkpoint_retention_preserves_successful_pipeline_for_resume` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    pipeline = tmp_path / "replicate_pipelines/S1/address"
    trace = pipeline / "pricing/large_beta_history.csv"
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b"large trace")
    (pipeline / "summary.json").write_text('{"selected_k": 1}')

    record = runtime.retain_pipeline_artifacts(pipeline, "checkpoint")

    assert record["removed_files"] == []
    assert record["removed_bytes"] == 0
    assert pipeline.exists()
    assert trace.exists()
    assert (tmp_path / "replicate_pipelines/S1").exists()


def test_checkpoint_retention_keeps_first_full_audit_trace(tmp_path):
    """Verify the registered contract `test_checkpoint_retention_keeps_first_full_audit_trace` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    pipeline = tmp_path / "replicate_pipelines/address"
    trace = pipeline / "operator_path.npz"
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b"full audit trace")

    record = runtime.retain_pipeline_artifacts(
        pipeline,
        "checkpoint",
        keep_full=True,
        provenance={"seed": 42, "replicate": 0},
    )

    assert record["full_trace_retained"]
    assert trace.exists()
    assert json.loads((pipeline / "replicate_provenance.json").read_text())["seed"] == 42


def test_retention_policy_is_runtime_and_replica_address_can_be_rerun(tmp_path):
    """Verify the registered contract `test_retention_policy_is_runtime_and_replica_address_can_be_rerun` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.simulation import MonteCarloPlan, SimulationConfig, run_monte_carlo

    config = SimulationConfig(n_industries=2, n_assets=8, n_months=12, true_rank=1)
    plan = MonteCarloPlan(scenarios=("S1",), n_replicates=3, artifact_retention="compact")
    run_monte_carlo(config, plan, tmp_path / "campaign")
    path = tmp_path / "campaign/S1/replicate_00002.json"
    before = path.read_bytes()
    run_monte_carlo(config, replace(plan, artifact_retention="full"), tmp_path / "campaign")
    assert path.read_bytes() == before
    run_monte_carlo(
        config,
        replace(plan, n_replicates=1, replicate_start=2, artifact_retention="full"),
        tmp_path / "rerun",
    )
    campaign = json.loads(before)
    rerun = json.loads((tmp_path / "rerun/S1/replicate_00002.json").read_text())
    assert campaign["result"] == rerun["result"]
    assert campaign["randomness"] == rerun["randomness"]
    bootstrap = BootstrapProtocol(n_replicates=2, artifact_retention="compact")
    context = {"model": "iid_24_3"}
    full_pipeline_bootstrap(
        _sampler, _pipeline, tmp_path / "bootstrap", bootstrap, registered_context=context
    )
    full_pipeline_bootstrap(
        _sampler,
        _pipeline,
        tmp_path / "bootstrap",
        replace(bootstrap, artifact_retention="full"),
        registered_context=context,
    )


class _TracePipeline:
    """A top-level picklable callback testing parent-only successful-fit cleanup."""

    def __init__(self, root, parent_pid):
        """Initialize the object with validated protocol state.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param root: Input argument used by this operation.
        :param parent_pid: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        self.root = Path(root)
        self.parent_pid = parent_pid

    def __call__(self, world):
        """Run one addressable replicate using the stored configuration.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        raise AssertionError("Replicate-aware callback must be used")

    def run_replicate(self, world, scenario, replicate):
        """Build the controlled fixture required by `run_replicate`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :param scenario: Input argument used by this operation.
        :param replicate: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        trace = self.root / scenario / f"trace_{replicate}.csv"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("large raw trace\n")
        return {"value": float(world.daily_returns.mean()), "trace": str(trace)}

    def finalize_replicate(self, record):
        """Build the controlled fixture required by `finalize_replicate`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param record: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        assert runtime.current_process().pid == self.parent_pid
        checkpoint = self.root / record["scenario"] / f"replicate_{record['replicate']:05d}.json"
        assert checkpoint.exists()  # successful statistics are durable before cleanup
        Path(record["result"]["trace"]).unlink(missing_ok=True)


class _CrashOncePipeline:
    """Abruptly terminate one spawned worker, then succeed after pool restart."""

    def __init__(self, root):
        """Initialize the object with validated protocol state.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param root: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        self.marker = Path(root) / "worker-crashed-once"

    def __call__(self, world):
        """Run one addressable replicate using the stored configuration.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        raise AssertionError("Replicate-aware callback must be used")

    def run_replicate(self, world, scenario, replicate):
        """Build the controlled fixture required by `run_replicate`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :param scenario: Input argument used by this operation.
        :param replicate: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        try:
            descriptor = os.open(self.marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return {"value": float(world.daily_returns.mean())}
        os.close(descriptor)
        os._exit(17)


def test_parallel_cleanup_runs_in_parent_after_checkpoint_is_saved(tmp_path):
    """Verify the registered contract `test_parallel_cleanup_runs_in_parent_after_checkpoint_is_saved` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.simulation import MonteCarloPlan, SimulationConfig, run_monte_carlo

    summary = run_monte_carlo(
        SimulationConfig(n_industries=2, n_assets=8, n_months=12, true_rank=1),
        MonteCarloPlan(scenarios=("S1",), n_replicates=2, workers=2),
        tmp_path,
        _TracePipeline(tmp_path, runtime.current_process().pid),
    )
    assert summary["n_failed"] == 0
    assert not list(tmp_path.rglob("trace_*.csv"))


def test_parallel_simulation_restarts_a_broken_spawn_pool(tmp_path):
    """Verify the registered contract `test_parallel_simulation_restarts_a_broken_spawn_pool` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from src.experiments.simulation import MonteCarloPlan, SimulationConfig, run_monte_carlo

    summary = run_monte_carlo(
        SimulationConfig(n_industries=2, n_assets=8, n_months=12, true_rank=1),
        MonteCarloPlan(scenarios=("S1",), n_replicates=2, workers=2),
        tmp_path,
        _CrashOncePipeline(tmp_path),
    )

    assert summary["n_failed"] == 0
    assert summary["n_remaining"] == 0
