"""Plan or execute one-factor-at-a-time Monte Carlo designs without nested pools."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path

import yaml

from src.cli import load_config
from src.core.runtime import check_free_disk, output_lock, write_json
from src.experiments.simulation import MonteCarloPlan, SimulationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DGP_PARAMETERS = {field.name for field in fields(SimulationConfig)} - {"scenario", "seed"}


def build_designs(config, parameters=None, replicates=None, workers=None):
    """Include one baseline and unique valid DGP changes, never a Cartesian grid."""
    registered = config.get("registered_sensitivities", {})
    excluded = {
        name: "Not a SimulationConfig DGP parameter; this driver does not change estimator/inference settings."
        for name in registered
        if name not in DGP_PARAMETERS
    }
    selected = (
        list(parameters)
        if parameters is not None
        else [name for name in registered if name in DGP_PARAMETERS]
    )
    for name in selected:
        if name not in DGP_PARAMETERS or name not in registered:
            raise ValueError(f"Unsupported or unregistered sensitivity parameter: {name}")
    baseline = copy.deepcopy(config)
    baseline.pop("registered_sensitivities", None)
    if replicates is not None:
        baseline["monte_carlo"]["n_replicates"] = replicates
    if workers is not None:
        baseline["monte_carlo"]["workers"] = workers
    SimulationConfig(**baseline["simulation"]).validate()
    plan = MonteCarloPlan(
        **{**baseline["monte_carlo"], "scenarios": tuple(baseline["monte_carlo"]["scenarios"])}
    )
    if plan.n_replicates < 1 or plan.workers < 1:
        raise ValueError("Positive replicate and worker counts are required")
    designs = [("baseline", None, None, baseline)]
    seen = {json.dumps(asdict(SimulationConfig(**baseline["simulation"])), sort_keys=True)}
    for name in selected:
        values = registered[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Sensitivity {name} requires a nonempty list of values")
        for value in values:
            variant = copy.deepcopy(baseline)
            variant["simulation"][name] = value
            world = SimulationConfig(**variant["simulation"])
            world.validate()
            fingerprint = json.dumps(asdict(world), sort_keys=True)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            # Values enter YAML, never a shell. Case paths contain only an ordinal.
            designs.append((f"case_{len(designs):03d}_{name}", name, value, variant))
    return designs, excluded


def main(argv=None):
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/simulation.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Run the written designs; otherwise only plan them"
    )
    parser.add_argument(
        "--parameters", nargs="+", help="Select registered SimulationConfig DGP fields"
    )
    parser.add_argument(
        "--replicates", type=int, help="Override the repetition count in every generated design"
    )
    parser.add_argument(
        "--workers", type=int, help="Override workers, for example for a local smoke check"
    )
    parser.add_argument("--mode", choices=["oracle", "measured", "full"], default="full")
    args = parser.parse_args(argv)
    config = load_config(Path(args.config).resolve())
    try:
        designs, excluded = build_designs(config, args.parameters, args.replicates, args.workers)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    output = Path(args.output).resolve()
    guard = config["monte_carlo"].get("min_free_disk_gib", 0.0)
    check_free_disk(output, guard)
    with output_lock(output):
        rows = []
        for name, parameter, value, design in designs:
            config_path = output / "designs" / f"{name}.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = yaml.safe_dump(design, sort_keys=False)
            if config_path.exists() and config_path.read_text() != serialized:
                parser.error(f"A different sensitivity configuration already exists: {config_path}")
            config_path.write_text(serialized)
            rows.append(
                {
                    "case": name,
                    "parameter": parameter,
                    "value": value,
                    "configuration": str(config_path),
                    "output": str(output / name),
                }
            )
        record = {
            "design": "one_parameter_at_a_time_common_replicate_addresses",
            "source_configuration": str(Path(args.config).resolve()),
            "mode": args.mode,
            "supported_registered_parameters": [
                name
                for name in config.get("registered_sensitivities", {})
                if name in DGP_PARAMETERS
            ],
            "excluded_registered_parameters": excluded,
            "cases": rows,
            "execution": "requested" if args.execute else "planned_only",
        }
        write_json(output / "sensitivity_plan.json", record)
        print(
            json.dumps(
                {
                    "cases": len(rows),
                    "execution": record["execution"],
                    "plan": str(output / "sensitivity_plan.json"),
                    "excluded": excluded,
                }
            ),
            flush=True,
        )
        if not args.execute:
            return 0
        statuses = []
        for row in rows:
            check_free_disk(output, guard)
            command = [
                sys.executable,
                "-m",
                "src",
                "simulate",
                "--config",
                row["configuration"],
                "--mode",
                args.mode,
                "--output",
                row["output"],
            ]
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            statuses.append({"case": row["case"], "exit_code": completed.returncode})
            write_json(
                output / "sensitivity_execution.json",
                {"cases": statuses, "n_requested": len(rows), "n_completed": len(statuses)},
            )
            if completed.returncode:
                return completed.returncode
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
