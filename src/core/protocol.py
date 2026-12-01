"""Immutable experiment identities, input provenance, and evidence permissions.

Statistical settings exclude execution resources.  A successful file write is
never used as evidence that its scientific experiment was executed or calibrated.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .runtime import jsonable, software_versions, write_json


def digest(value: Any) -> str:
    """Implement the `digest` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if is_dataclass(value):
        value = asdict(value)
    return hashlib.sha256(
        json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def frame_digest(frame) -> str:
    """Implement the `frame_digest` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    h = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    h.update(str(list(getattr(frame, "columns", []))).encode())
    return h.hexdigest()


def ensure_resume_contract(output, *, seed, data_inputs) -> dict:
    """Bind a reusable output directory only to raw data identity and RNG seed."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    expected = {
        "seed": int(seed) if seed is not None else None,
        "data_inputs": jsonable(data_inputs),
    }
    path = root / "resume_contract.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        # Older runs may contain now-retired configuration/output identity
        # fields.  They are deliberately ignored: only input data and the RNG
        # seed bind a reusable directory.
        saved_inputs = saved.get("data_inputs", {})
        comparable = {
            "seed": saved.get("seed"),
            "data_inputs": {key: saved_inputs.get(key) for key in expected["data_inputs"]},
        }
        if comparable != expected:
            raise ValueError("Resume data inputs or random seed changed")
        if saved != expected:
            write_json(path, expected)
    else:
        write_json(path, expected)
    return expected


def validate_input_paths(paths: list[str | Path], allowed: list[str | Path]) -> None:
    """Exact-file allowlist: a parent directory never authorizes analysis caches."""
    whitelist = {Path(p).resolve() for p in allowed}
    for path in paths:
        p = Path(path).resolve()
        if p not in whitelist or not p.is_file():
            raise ValueError(f"Input is not a frozen, allowlisted regular file: {p}")


def start_run(output, config, input_manifest, *, phase, inputs=None) -> dict:
    """Implement the `start_run` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :param config: Input argument used by this operation.
    :param input_manifest: Input argument used by this operation.
    :param phase: Input argument used by this operation.
    :param inputs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    inputs = inputs or {}
    run = {
        "schema_version": 2,
        "run_id": str(uuid.uuid4()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "input_manifest_sha256": digest(input_manifest),
        "software_versions": software_versions(),
        "inputs": inputs,
        "status": "running",
    }
    write_json(Path(output) / "run_manifest.json", run)
    return run


def finish_run(output, run, status="completed") -> dict:
    """Implement the `finish_run` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :param run: Input argument used by this operation.
    :param status: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(output)
    result = {**run, "status": status, "finished_utc": datetime.now(timezone.utc).isoformat()}
    write_json(root / "run_manifest.json", result)
    return result


def calibration_permission(evidence, *, endpoint, scope) -> bool:
    """A permission is tied to the endpoint and estimator, never a free boolean."""
    if not evidence or evidence.get("status") != "passed":
        return False
    required = {"endpoint": endpoint, "inference_scope": scope}
    return all(evidence.get(k) == v for k, v in required.items()) and (
        evidence.get("independent_dgp_repetitions", 0) >= 1000
        and evidence.get("size_passed") is True
        and evidence.get("coverage_passed") is True
        and evidence.get("bootstrap_resamples", 0) >= 4999
    )


def validate_generated_calibration(evidence, config):
    """Check the actual generated-estimator calibration contract before Test."""
    from ..experiments.inference import FULL_PIPELINE_STAGES

    if not (
        evidence.get("status") == "passed"
        and evidence.get("generated_pipeline_calibration") is True
        and evidence.get("minimum_repetitions_per_dgp", 0) >= 1000
        and evidence.get("size_controls_passed") is True
        and evidence.get("coverage_controls_passed") is True
        and FULL_PIPELINE_STAGES.issubset(evidence.get("required_stages", []))
        and evidence.get("target_ids")
        and evidence.get("null_and_alternative_covered") is True
    ):
        raise ValueError("Complete matching generated-pipeline calibration has not passed")
    return True


def claim_permissions(
    *,
    representation=False,
    mechanism=False,
    pricing=False,
    omission=False,
    calibrated=False,
    separated=False,
) -> dict:
    """Implement the `claim_permissions` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param representation: Input argument used by this operation.
    :param mechanism: Input argument used by this operation.
    :param pricing: Input argument used by this operation.
    :param omission: Input argument used by this operation.
    :param calibrated: Input argument used by this operation.
    :param separated: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    gates = dict(
        representation=bool(representation),
        mechanism=bool(mechanism),
        pricing=bool(pricing),
        omission=bool(omission),
        calibrated=bool(calibrated),
        separated_assets=bool(separated),
    )
    gates["economic_sufficiency_authorized"] = all(gates.values())
    gates["scope"] = (
        "specified economic channel, assets, calendar and tolerances"
        if gates["economic_sufficiency_authorized"]
        else "no economic sufficiency claim"
    )
    return gates


def canonical_market(market):
    """Country identity is shared across routes and economic/transfer tasks."""
    label = str(market)
    if label in {"P", "S", "P49", "P-49", "US"}:
        return "US"
    if label in {"China", "CN"}:
        return "CN"
    return label


def append_usage_ledger(path, *, market, months, endpoint, action, run_id, purpose):
    """Implement the `append_usage_ledger` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param market: Input argument used by this operation.
    :param months: Input argument used by this operation.
    :param endpoint: Input argument used by this operation.
    :param action: Input argument used by this operation.
    :param run_id: Input argument used by this operation.
    :param purpose: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    allowed = {"access", "tune", "validate", "freeze", "evaluate"}
    if action not in allowed:
        raise ValueError("Unknown data-use action")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as stream:
        for month in pd.PeriodIndex(months, freq="M"):
            stream.write(
                json.dumps(
                    dict(
                        market=canonical_market(market),
                        route=market,
                        month=str(month),
                        endpoint=endpoint,
                        action=action,
                        run_id=run_id,
                        purpose=purpose,
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                )
                + "\n"
            )


def assert_unused_evaluation(path, *, market, months):
    """Reject an internally recorded previously used confirmation window.

    The external cross-task ledger must be explicitly supplied; an empty run-local
    log is not evidence that economic data were unseen in another task.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError("An explicit existing cross-task data-use ledger is required")
    requested = {str(m) for m in pd.PeriodIndex(months, freq="M")}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not {"market", "month", "action", "endpoint"}.issubset(item):
            raise ValueError("Incomplete cross-task data-use record")
        if (
            canonical_market(item["market"]) == canonical_market(market)
            and str(pd.Period(item["month"], "M")) in requested
            and item["action"] in {"access", "tune", "validate", "evaluate"}
        ):
            raise ValueError("Final Test months already used; relabel the run exploratory")
    return True
