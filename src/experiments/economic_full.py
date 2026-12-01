"""Parallel E0--E7 integrated economic-estimation pipelines."""

from __future__ import annotations

import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..core.protocol import ensure_resume_contract
from ..core.runtime import write_json


def run_economic_full(
    scenario,
    output,
    *,
    months=288,
    n_industries=8,
    n_assets=200,
    rank=3,
    seed=42,
    quick=False,
    blas_threads=1,
):
    """Run one integrated exchange-economy, estimator, pricing, and bridge pipeline."""
    from ..cli import synthetic_analysis_config
    from ..core.protocol import finish_run
    from ..datasets.fundamentals import construct_targets
    from ..models.equilibrium import economic_return_bundle
    from .mechanism import evaluate_bridge
    from .pipeline import run_analysis

    root = Path(output)
    completed_manifest = root / "run_manifest.json"
    completed_summary = root / "summary.json"
    full_products = (
        root / "economic_truth.npz",
        root / "fundamental_targets.csv",
        root / "independent_fundamental_news.csv",
        root / "mechanism" / "bridge_manifest.json",
        root / "mechanism" / "mechanism_results.csv",
    )
    if completed_manifest.is_file() and completed_summary.is_file():
        configuration = root / "configuration.json"
        if configuration.is_file() and json.loads(configuration.read_text()).get("seed") != seed:
            raise ValueError("Resume random seed changed")
        saved = json.loads(completed_manifest.read_text())
        if saved.get("status") == "completed" and all(path.is_file() for path in full_products):
            result = json.loads(completed_summary.read_text())
            return {
                "scenario": scenario,
                "status": "completed",
                "selected_k": result.get("selected_k"),
                "output": str(root),
            }
    root.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=blas_threads):
        pipeline_complete = completed_manifest.is_file() and completed_summary.is_file()
        if pipeline_complete:
            result = json.loads(completed_summary.read_text())
            config = json.loads((root / "configuration.json").read_text())
            targets = pd.read_csv(root / "fundamental_targets.csv")
        else:
            bundle, truth = economic_return_bundle(
                scenario,
                months=months,
                n_industries=n_industries,
                n_claims=n_assets,
                rank=rank,
                seed=seed,
            )
            world = SimpleNamespace(
                config=SimpleNamespace(
                    n_months=months,
                    n_industries=n_industries,
                    days_per_month=21,
                    seed=seed,
                )
            )
            config = synthetic_analysis_config(world, quick=quick)
            periods = pd.period_range("1999-12", periods=months + 1, freq="M")
            levels = np.r_[truth["initial_consumption"], truth["monthly_consumption"]]
            observations = pd.DataFrame(
                dict(
                    target="real_consumption_pc",
                    period=periods.astype(str),
                    frequency="M",
                    published_at=periods.to_timestamp("M").astype(str),
                    asof=periods.to_timestamp("M").astype(str),
                    value=levels,
                    source="synthetic_exchange_endowment_observation",
                    vintage="known_DGP",
                    unit="real_consumption_level",
                    price_basis="real",
                )
            )
            targets = construct_targets(observations, min_history=12)
            targets.to_csv(root / "fundamental_targets.csv", index=False)
            target_news = targets[targets.status == "ok"].copy().rename(
                columns={"period": "realized_month", "innovation": "economic_message"}
            )
            target_news.to_csv(root / "independent_fundamental_news.csv", index=False)
            config["economic"] = {
                "independent_messages": str(root / "independent_fundamental_news.csv")
            }
            result = run_analysis(
                bundle,
                config,
                root,
                phase="test",
                test_mode="exploratory",
                evidence="integrated_exchange_economy_measured_return_pipeline",
            )
            if not (root / "economic_truth.npz").is_file():
                np.savez_compressed(root / "economic_truth.npz", **truth)
        evaluate_bridge(
            targets,
            pd.read_csv(root / "economic_messages.csv"),
            train_end=config["splits"]["train_end"],
            evaluation_start=config["splits"]["test_start"],
            evaluation_end=config["splits"]["test_end"],
            output=root / "mechanism",
            frequency="M",
            min_obs=24,
        )
        finish_run(root, json.loads((root / "run_manifest.json").read_text()))
    return {
        "scenario": scenario,
        "status": "completed",
        "selected_k": result["selected_k"],
        "output": str(root),
    }


def _run_economic_full_task(task):
    """Implement the `_run_economic_full_task` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param task: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return run_economic_full(**task)


def run_economic_full_panel(
    output,
    *,
    scenarios=tuple(f"E{i}" for i in range(8)),
    workers=4,
    months=288,
    n_industries=8,
    n_assets=200,
    rank=3,
    seed=42,
    quick=False,
    blas_threads=1,
):
    """Run independent integrated scenarios with bounded process parallelism."""
    if workers < 1 or blas_threads < 1:
        raise ValueError("workers and blas_threads must be positive")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    ensure_resume_contract(root, seed=seed, data_inputs={})
    rows = []
    tasks = []
    for scenario in scenarios:
        destination = root / scenario
        manifest = destination / "run_manifest.json"
        scenario_products = (
            destination / "summary.json",
            destination / "economic_truth.npz",
            destination / "mechanism" / "bridge_manifest.json",
            destination / "mechanism" / "mechanism_results.csv",
        )
        if (
            manifest.is_file()
            and json.loads(manifest.read_text()).get("status") == "completed"
            and all(path.is_file() for path in scenario_products)
        ):
            rows.append(
                {"scenario": scenario, "status": "already_completed", "output": str(destination)}
            )
            continue
        tasks.append(
            dict(
                scenario=scenario,
                output=str(destination),
                months=months,
                n_industries=n_industries,
                n_assets=n_assets,
                rank=rank,
                seed=seed,
                quick=quick,
                blas_threads=blas_threads,
            )
        )
    def record_failure(task, error):
        """Implement the `record_failure` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param task: Input argument used by this operation.
        :param error: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        (root / f"{task['scenario']}_failure.log").write_text(trace, encoding="utf-8")
        print(f"[{task['scenario']}] integrated scenario failed\n{trace}", flush=True)
        return {
            "scenario": task["scenario"],
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": trace,
            "output": task["output"],
        }

    if workers == 1:
        for task in tasks:
            try:
                rows.append(_run_economic_full_task(task))
            except Exception as error:  # noqa: BLE001 -- preserve scenario diagnostics
                rows.append(record_failure(task, error))
    elif tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as executor:
            futures = {executor.submit(_run_economic_full_task, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    rows.append(future.result())
                except Exception as error:  # noqa: BLE001 -- preserve failed scenario identity
                    rows.append(record_failure(task, error))
    rows.sort(key=lambda row: row["scenario"])
    write_json(
        root / "panel_summary.json",
        {"workers": workers, "blas_threads": blas_threads, "scenarios": rows},
    )
    failed = [row for row in rows if row["status"] == "failed"]
    if failed:
        raise RuntimeError(f"Integrated economic scenarios failed: {[row['scenario'] for row in failed]}")
    return rows
