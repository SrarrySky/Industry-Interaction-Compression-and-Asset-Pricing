"""Validate numerical and provenance contracts of completed fresh runs.

This command checks saved evidence; it does not turn an executed computation
into statistical calibration. Pass one or more ``NAME=RUN_DIRECTORY`` values.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.protocol import ensure_resume_contract  # noqa: E402
from src.core.runtime import write_json  # noqa: E402


def audit_run(root):
    """Implement the audit_run step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence.
    :return: Result produced by this operation.
    """
    root = Path(root)
    findings = []

    def record(name, passed, detail):
        """Implement the record step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence.
        :return: Result produced by this operation.
        """
        findings.append(dict(check=name, passed=bool(passed), detail=detail))

    run = json.loads((root / "run_manifest.json").read_text())
    record("run_completed", run.get("status") == "completed", run.get("status"))
    required = ["configuration.json", "summary.json", "pricing_audit/paired_losses.csv"]
    missing = [name for name in required if not (root / name).is_file()]
    record("required_outputs", not missing, missing)
    summary = json.loads((root / "summary.json").read_text())
    dimension = summary["candidate_grid"]
    record(
        "full_integer_grid",
        dimension["executed"] == list(range(1, dimension["execution_limit"] + 1)),
        dimension,
    )
    selected = summary.get("selected_k")
    passing = [r["k"] for r in summary["selection"] if r["passes_provisional_validation"]]
    record(
        "honest_dimension_selection",
        selected == (min(passing) if passing else None),
        dict(selected=selected, fallback=summary.get("fallback_k")),
    )
    identity = summary["identity_projection_audit"]
    record(
        "identity_projection",
        identity["max_abs_reconstruction_error"] <= 1e-8 * max(1, identity["function_scale"]),
        identity,
    )
    with (root / "pricing_audit/paired_losses.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    inconsistent = []
    for row in pairs:
        if not all(
            row.get(k) not in (None, "", "nan") for k in ("left_loss", "right_loss", "delta")
        ):
            continue
        delta = float(row["left_loss"]) - float(row["right_loss"])
        if abs(delta - float(row["delta"])) > 1e-8 * max(1, abs(delta)):
            inconsistent.append(row["comparison_id"])
    record("loss_sign_and_units", not inconsistent, inconsistent)
    record(
        "formal_claim_requires_calibration",
        all(
            row.get("formal_decision", "").startswith("unavailable")
            or row.get("calibration_status", "").startswith("passed")
            for row in pairs
        ),
        "conditional success never implies calibrated inference",
    )
    return findings


def main(argv=None):
    """Implement the main step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Completed analysis as NAME=PATH; repeat for multiple routes",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.output)
    ensure_resume_contract(out, seed=None, data_inputs={})
    if (out / "protocol_audit.json").is_file() and (
        out / "run_contract_checks.csv"
    ).is_file():
        print(out / "protocol_audit.json")
        return 0
    findings = []
    runs = {}
    for item in args.run:
        name, separator, directory = item.partition("=")
        if not separator or not name or name in runs:
            parser.error("Each --run must be a unique NAME=PATH value")
        runs[name] = directory
        for finding in audit_run(directory):
            findings.append({"run": name, **finding})
    fields = ["run", "check", "passed", "detail"]
    with (out / "run_contract_checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(findings)
    write_json(
        out / "protocol_audit.json",
        dict(
            runs=runs,
            checks=len(findings),
            run_contracts_passed=all(x["passed"] for x in findings),
            statistical_acceptance_claim=False,
        ),
    )
    print(out / "protocol_audit.json")
    return int(args.strict and any(not x["passed"] for x in findings))


if __name__ == "__main__":
    raise SystemExit(main())
