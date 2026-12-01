"""Plan, preflight, or execute the registered paper experiment in stages.

The YAML describes explicit argv lists, never shell commands. Dependencies
determine execution order. A missing licensed input stops its branch; no
synthetic or overlapping-portfolio input is substituted for it.

The data layer is immutable input. This driver never downloads or rebuilds data.
Long computations can be resumed at the job boundary with ``--resume``; jobs
already recorded as completed are not launched again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.runtime import write_json  # noqa: E402

COMPLETION_MARKER = "registered_completion.json"


def ordered_jobs(jobs):
    """Implement the `ordered_jobs` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param jobs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    remaining = {job["id"]: job for job in jobs}
    if len(remaining) != len(jobs):
        raise ValueError("Experiment IDs must be unique")
    done, ordered = set(), []
    while remaining:
        ready = [name for name, job in remaining.items() if set(job.get("needs", [])) <= done]
        if not ready:
            raise ValueError("Experiment dependencies are cyclic or unresolved")
        for name in sorted(ready):
            ordered.append(remaining.pop(name))
            done.add(name)
    return ordered


def _expand(value, root):
    """Implement the `_expand` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :param root: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return str(value).replace("{run_root}", str(root))


def _selected_jobs(jobs, *, requested_ids=None, stages=None):
    """Implement the `_selected_jobs` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param jobs: Input argument used by this operation.
    :param requested_ids: Input argument used by this operation.
    :param stages: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    known = {job["id"] for job in jobs}
    requested = set(requested_ids or [])
    if requested - known:
        raise ValueError(f"Unknown experiment IDs: {sorted(requested - known)}")
    if stages:
        requested.update(job["id"] for job in jobs if job.get("stage") in stages)
    if not requested:
        return jobs
    changed = True
    while changed:
        before = len(requested)
        for job in jobs:
            if job["id"] in requested:
                requested.update(job.get("needs", []))
        changed = len(requested) > before
    return [job for job in jobs if job["id"] in requested]


def _input_report(jobs):
    """Implement the `_input_report` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param jobs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    records = []
    seen = set()
    for job in jobs:
        for name in job.get("inputs", []):
            path = Path(name).resolve()
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            exists = path.is_file()
            records.append(
                {
                    "path": str(name),
                    "resolved_path": key,
                    "exists": exists,
                }
            )
    return records


def _load_status(root):
    """Implement the `_load_status` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param root: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path = root / "execution_status.json"
    if not path.is_file():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("execution_status.json must contain a list")
    return value


def _read_json(path):
    """Implement the `_read_json` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def _listed_files_exist(output, manifest, key):
    """Implement the `_listed_files_exist` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :param manifest: Input argument used by this operation.
    :param key: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    names = manifest.get(key)
    return isinstance(names, list) and all((output / name).is_file() for name in names)


def _native_output_complete(job, output):
    """Recognise outputs created before the generic completion marker existed."""
    job_id = job["id"]
    if job_id in {"P", "S", "P49", "China"}:
        value = _read_json(output / "run_manifest.json")
        return bool(value and value.get("status") == "completed")
    if job_id.startswith("supplement_"):
        value = _read_json(output / "supplement_manifest.json")
        return bool(value and value.get("status") == "completed")
    if job_id == "conditional_pricing_calibration":
        value = _read_json(output / "calibration_manifest.json")
        return bool(value and value.get("status") in {"passed", "not_passed"})
    if job_id == "measured_full_simulation":
        value = _read_json(output / "mc_summary.json")
        return bool(
            value
            and value.get("n_remaining") == 0
            and str(value.get("status", "")).startswith("completed")
        )
    if job_id == "economic_full_E0_E7":
        value = _read_json(output / "panel_summary.json")
        rows = value.get("scenarios", []) if value else []
        return len(rows) == 8 and all(row.get("status") in {"completed", "already_completed"} for row in rows)
    if job_id == "economic_E0_E7":
        value = _read_json(output / "manifest.json")
        return bool(value and value.get("status") == "completed")
    if job_id.startswith("bootstrap_"):
        value = _read_json(output / "public_bootstrap_summary.json")
        return bool(value and value.get("n_remaining") == 0 and str(value.get("status", "")).startswith("completed"))
    if job_id in {"P_to_China", "S_to_China"}:
        return (output / "transfer_manifest.json").is_file() and (output / "transfer_curve.csv").is_file()
    if job_id == "canonical_export":
        value = _read_json(output / "export_manifest.json")
        return bool(value and _listed_files_exist(output, value, "products"))
    if job_id == "manuscript_assets":
        value = _read_json(output / "asset_manifest.json")
        return bool(value and _listed_files_exist(output, value, "files"))
    return False


def _recover_completed_outputs(jobs, root, latest):
    """Recover child completions lost when the parent runner was interrupted."""
    recovered = []
    for job in jobs:
        if latest.get(job["id"], {}).get("status") == "completed":
            continue
        expanded = [_expand(value, root) for value in job.get("argv", [])]
        if "--output" not in expanded:
            continue
        output = Path(expanded[expanded.index("--output") + 1]).resolve()
        marker = _read_json(output / COMPLETION_MARKER)
        marker_complete = bool(
            marker
            and marker.get("status") == "completed"
            and marker.get("job_id") == job["id"]
        )
        if job["id"] == "measured_full_simulation" and marker_complete:
            # The argv may only name a mutable YAML file.
            marker_complete = _native_output_complete(job, output)
        if not marker_complete and not _native_output_complete(job, output):
            continue
        record = {
            "id": job["id"],
            "stage": job.get("stage"),
            "status": "completed",
            "exit_code": 0,
            "finished_utc": marker.get("finished_utc") if marker else None,
            "recovered_after_parent_interruption": True,
            "output": str(output),
        }
        latest[job["id"]] = record
        recovered.append((record, output / "data_usage.jsonl"))
    return recovered


def _append_recovered_usage(root, recovered):
    """Implement the `_append_recovered_usage` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param root: Input argument used by this operation.
    :param recovered: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    ledger = root / "data_usage_ledger.jsonl"
    existing = set(ledger.read_text(encoding="utf-8").splitlines()) if ledger.is_file() else set()
    additions = []
    for _, source in recovered:
        if not source.is_file():
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            if line and line not in existing:
                existing.add(line)
                additions.append(line)
    if additions:
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(additions) + "\n")


def _clean_failed_output(job, root, expanded, previous_status=None):
    """Keep every partial output in place so the stage can resume from it."""
    return False


def _run_job(job, root, previous_status=None):
    """Run one registered subprocess and return its parent-owned status record."""
    command = [sys.executable, "-m", "src", *job["argv"]]
    expanded = [_expand(value, root) for value in command]
    expanded_argv = [_expand(value, root) for value in job["argv"]]
    cleaned = _clean_failed_output(job, root, expanded, previous_status)
    begin = time.monotonic()
    with (root / (job["id"] + ".log")).open("w", encoding="utf-8") as log:
        environment = os.environ.copy()
        if "--output" in expanded_argv:
            output = Path(expanded_argv[expanded_argv.index("--output") + 1]).resolve()
            environment.update(
                LOWDIM_REGISTERED_COMPLETION_PATH=str(output / COMPLETION_MARKER),
                LOWDIM_REGISTERED_JOB_ID=job["id"],
                LOWDIM_REGISTERED_STAGE=str(job.get("stage", "")),
                LOWDIM_REGISTERED_ARGV=json.dumps(expanded_argv),
            )
        result = subprocess.run(
            expanded,
            check=False,
            cwd=Path(__file__).resolve().parents[1],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    if result.returncode != 0:
        cleaned = _clean_failed_output(job, root, expanded, {"status": "failed"}) or cleaned
    record = dict(
        id=job["id"],
        stage=job.get("stage"),
        command=expanded,
        log=job["id"] + ".log",
        exit_code=result.returncode,
        status="completed" if result.returncode == 0 else "failed",
        finished_utc=datetime.now(timezone.utc).isoformat(),
        wall_seconds=time.monotonic() - begin,
        cleaned_previous_output=cleaned,
    )
    usage = None
    if result.returncode == 0 and "--output" in expanded:
        path = Path(expanded[expanded.index("--output") + 1]) / "data_usage.jsonl"
        if path.is_file():
            usage = path.read_text(encoding="utf-8")
    return record, usage


def main(argv=None):
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", default="configs/registered_runs.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", nargs="+")
    parser.add_argument(
        "--stage",
        action="append",
        help="Run one registered stage and its dependencies; repeat for multiple stages",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing run root and skip jobs already recorded as completed",
    )
    parser.add_argument("--list-stages", action="store_true")
    parser.add_argument(
        "--include-historical-test-use",
        action="store_true",
        help="Explicitly run exploratory 2017-2020 transfer jobs, consuming historical Test months",
    )
    args = parser.parse_args(argv)
    specification = yaml.safe_load(Path(args.matrix).read_text())
    jobs = ordered_jobs(specification["jobs"])
    stages = sorted({job.get("stage", "unclassified") for job in jobs})
    if args.list_stages:
        print("\n".join(stages))
        return 0
    if args.stage:
        unknown = sorted(set(args.stage) - set(stages))
        if unknown:
            parser.error(f"Unknown stages: {unknown}; available: {stages}")
    try:
        jobs = _selected_jobs(jobs, requested_ids=args.only, stages=args.stage)
    except ValueError as error:
        parser.error(str(error))
    root = Path(args.output).resolve()
    plan_path = root / "execution_plan.json"
    if args.resume:
        if not root.is_dir() or not plan_path.is_file():
            parser.error("--resume requires an existing run root with execution_plan.json")
    else:
        root.mkdir(parents=True, exist_ok=True)
    inputs = _input_report(jobs)
    plan = dict(
        jobs=jobs,
        execute=args.execute,
        matrix=str(Path(args.matrix)),
        selected_stages=args.stage or stages,
        seed=42,
        data_policy="reuse_frozen_bundles_only; never download or rebuild data",
        inputs=inputs,
    )
    if not args.resume:
        write_json(plan_path, plan)
        write_json(root / "execution_status.json", [])
    write_json(
        root / "preflight.json",
        {
            "inputs": inputs,
            "all_inputs_present": all(item["exists"] for item in inputs),
        },
    )
    if not args.execute:
        print(plan_path)
        return int(not all(item["exists"] for item in inputs))
    statuses = _load_status(root) if args.resume else []
    latest = {row["id"]: row for row in statuses if "id" in row}
    recovered = _recover_completed_outputs(jobs, root, latest) if args.resume else []
    if recovered:
        _append_recovered_usage(root, recovered)
        write_json(root / "execution_status.json", list(latest.values()))
    completed = {name for name, row in latest.items() if row.get("status") == "completed"}
    pending = list(jobs)
    while pending:
        job = pending.pop(0)
        if job["id"] in completed:
            continue
        group_name = job.get("parallel_group")
        group = [job]
        if group_name:
            matches = [candidate for candidate in pending if candidate.get("parallel_group") == group_name]
            group.extend(matches)
            pending = [candidate for candidate in pending if candidate not in matches]
        runnable = []
        for candidate in group:
            if candidate["id"] in completed:
                continue
            missing = [
                required for required in candidate.get("inputs", []) if not Path(required).exists()
            ]
            dependency_failed = sorted(set(candidate.get("needs", [])) - completed)
            if candidate.get("historical_test_use") and not args.include_historical_test_use:
                latest[candidate["id"]] = dict(
                    id=candidate["id"],
                    stage=candidate.get("stage"),
                    status="blocked_opt_in",
                    reason="historical Test use needs --include-historical-test-use",
                )
            elif missing or dependency_failed:
                latest[candidate["id"]] = dict(
                    id=candidate["id"],
                    stage=candidate.get("stage"),
                    status="blocked",
                    missing_inputs=missing,
                    failed_dependencies=dependency_failed,
                )
            else:
                runnable.append(candidate)
        results = []
        if len(runnable) == 1:
            results.append(_run_job(runnable[0], root, latest.get(runnable[0]["id"])))
        elif runnable:
            workers = min(int(job.get("parallel_workers", len(runnable))), len(runnable))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _run_job, candidate, root, latest.get(candidate["id"])
                    ): candidate
                    for candidate in runnable
                }
                for future in as_completed(futures):
                    results.append(future.result())
        for record, usage in results:
            latest[record["id"]] = record
            if record["status"] == "completed":
                completed.add(record["id"])
            if usage:
                with (root / "data_usage_ledger.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(usage)
        statuses = list(latest.values())
        write_json(root / "execution_status.json", statuses)
    selected_ids = {job["id"] for job in jobs}
    return int(
        any(latest.get(name, {}).get("status") != "completed" for name in selected_ids)
    )


if __name__ == "__main__":
    raise SystemExit(main())
