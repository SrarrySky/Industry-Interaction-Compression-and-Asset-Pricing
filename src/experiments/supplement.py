"""Audited runners for analyses that relax registered gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..core.runtime import write_json
from .pipeline import run_public


def validate_supplement_config(
    config: Mapping[str, Any], baseline_config: Mapping[str, Any], task: str
) -> dict[str, Any]:
    """Validate an isolated, labelled supplement route sensitivity."""
    spec = config.get("supplement", {})
    expected_branch = {"P": "P", "P49": "P-49", "China": "China"}.get(task, "S")
    if config.get("branch") != expected_branch or spec.get("task") != task:
        raise ValueError(f"Supplement {task} has an incompatible branch")
    if spec.get("stage") != "supplement":
        raise ValueError(f"Supplement {task} must be labelled as stage 'supplement'")
    if "sensitivity_only" not in str(spec.get("interpretation", "")):
        raise ValueError(f"Supplement {task} must be labelled as sensitivity-only evidence")
    baseline_min = int(baseline_config["pricing"]["sdf_min_obs"])
    supplement_min = int(config["pricing"]["sdf_min_obs"])
    declared_baseline = int(spec.get("baseline_sdf_min_obs", baseline_min))
    if declared_baseline != baseline_min:
        raise ValueError("Declared baseline_sdf_min_obs does not match the baseline config")
    if not 24 <= supplement_min < baseline_min:
        raise ValueError("Supplement sdf_min_obs must be at least 24 and below the baseline")
    for prefix in ("pca", "kns", "complement"):
        window = int(spec.get(f"{prefix}_window", 120 if prefix != "complement" else 60))
        minimum = int(spec.get(f"{prefix}_min_obs", 24))
        if minimum < 12 or window < minimum:
            raise ValueError(f"Invalid Supplement {task} {prefix} window/minimum")
    if float(spec.get("complement_max_gross_leverage", 3.0)) <= 0:
        raise ValueError("Supplement S complement leverage must be positive")
    correlation = float(spec.get("complement_minimum_correlation", 0.10))
    if not 0 <= correlation <= 1:
        raise ValueError("Supplement S complement correlation must be in [0, 1]")
    return {
        "stage": "supplement",
        "task": task,
        "status": "validated",
        "baseline_sdf_min_obs": baseline_min,
        "supplement_sdf_min_obs": supplement_min,
        "allow_noncontiguous_calendar": bool(
            spec.get("allow_noncontiguous_calendar", False)
        ),
        "independent_relaxations": {
            key: spec[key]
            for key in (
                "pca_window",
                "pca_min_obs",
                "kns_window",
                "kns_min_obs",
                "complement_window",
                "complement_min_obs",
                "complement_max_gross_leverage",
                "complement_minimum_correlation",
                "complement_block_length",
                "complement_min_inference_months",
                "complement_allow_noncontiguous_calendar",
                "pricing_audit_block_length",
            )
            if key in spec
        },
        "interpretation": spec["interpretation"],
        "rationale": spec.get("rationale"),
    }


def validate_supplement_s_config(config, baseline_config):
    """Implement the `validate_supplement_s_config` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :param baseline_config: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return validate_supplement_config(config, baseline_config, "S")


def _resolution_summary(output: Path) -> dict[str, Any]:
    """Implement the `_resolution_summary` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    paired_path = output / "pricing_audit" / "paired_losses.csv"
    if not paired_path.is_file():
        return {"paired_audit": "not_written"}
    paired = pd.read_csv(paired_path, engine="python")
    statuses = paired.get("interval_status", pd.Series(dtype=str)).fillna("missing")
    return {
        "paired_audit": "written",
        "n_comparisons": int(len(paired)),
        "n_interval_available": int((statuses == "available").sum()),
        "n_interval_unavailable": int(statuses.str.startswith("unavailable").sum()),
        "interval_status_counts": {
            str(key): int(value) for key, value in statuses.value_counts().items()
        },
    }


def run_supplement(
    bundle,
    config: dict[str, Any],
    baseline_config: dict[str, Any],
    baseline_results: str | Path,
    output: str | Path,
    *,
    task: str = "S",
    phase: str = "validation",
) -> dict[str, Any]:
    """Run and audit a lower-history supplement sensitivity."""
    destination = Path(output)
    baseline = Path(baseline_results)
    metadata = validate_supplement_config(config, baseline_config, task)
    baseline_manifest = baseline / "run_manifest.json"
    if not baseline_manifest.is_file():
        raise FileNotFoundError(f"Completed baseline {task} manifest required: {baseline_manifest}")
    baseline_record = json.loads(baseline_manifest.read_text(encoding="utf-8"))
    if baseline_record.get("status") != "completed":
        raise ValueError(f"Baseline {task} run must be completed before the supplement")
    metadata.update(
        status="running",
        phase=phase,
        baseline_results=str(baseline.resolve()),
        primary_results_unchanged=True,
    )
    write_json(destination / "supplement_manifest.json", metadata)
    try:
        result = run_public(bundle, config, destination, phase=phase)
        metadata.update(status="completed", resolution=_resolution_summary(destination))
        write_json(destination / "supplement_manifest.json", metadata)
        return {"supplement": metadata, "analysis": result}
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(destination / "supplement_manifest.json", metadata)
        raise


def run_s_supplement(*args, **kwargs):
    """Implement the `run_s_supplement` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param args: Input argument used by this operation.
    :param kwargs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return run_supplement(*args, task="S", **kwargs)
