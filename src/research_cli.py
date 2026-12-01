"""Additional research commands with explicit inputs and immutable output roots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

COMMANDS = {
    "economic-simulate",
    "economic-full",
    "economic-full-panel",
    "calibrate-pricing",
    "build-fundamentals",
    "mechanism",
    "ipca",
    "audit-support",
    "procedure-sensitivity",
    "export-canonical",
    "install-manuscript-assets",
    "transfer-matrix",
    "bootstrap-downstream",
    "attach-inputs",
}


def main(argv):
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    command, arguments = argv[0], argv[1:]
    parser = argparse.ArgumentParser(prog=f"pricing-interactions {command}")
    parser.add_argument("--output", required=True)
    if command == "attach-inputs":
        parser.add_argument("--data", required=True)
        parser.add_argument("--daily-factors")
        parser.add_argument("--demand-weights")
        parser.add_argument("--source", required=True)
        parser.add_argument("--version", required=True)
        args = parser.parse_args(arguments)
        from .datasets.supplementary import attach_inputs

        print(
            attach_inputs(
                args.data,
                args.output,
                daily_factors=args.daily_factors,
                demand_weights=args.demand_weights,
                source=args.source,
                version=args.version,
            )
        )
    elif command == "bootstrap-downstream":
        parser.add_argument("--results", required=True)
        parser.add_argument("--replicates", type=int, default=500)
        parser.add_argument("--block-length", type=int, default=12)
        parser.add_argument("--seed", type=int, default=42)
        args = parser.parse_args(arguments)
        from .experiments.downstream_bootstrap import run_downstream_bootstrap

        result = run_downstream_bootstrap(
            args.results,
            args.output,
            repetitions=args.replicates,
            block_length=args.block_length,
            seed=args.seed,
        )
        print(json.dumps(dict(attempted=len(result), failed=int(result.status.ne("ok").sum()))))
    elif command == "transfer-matrix":
        parser.add_argument("--config", default="configs/transfer_matrix.yaml")
        parser.add_argument("--us-data", required=True)
        parser.add_argument("--china-data", required=True)
        args = parser.parse_args(arguments)
        from .cli import load_config
        from .datasets.data import load_public_bundle
        from .equities.stock_project import load_separated_bundle
        from .experiments.transfer_matrix import run_transfer_matrix

        us = (
            load_separated_bundle(args.us_data)
            if (Path(args.us_data) / "separation_manifest.json").exists()
            else load_public_bundle(args.us_data)
        )
        print(
            run_transfer_matrix(
                us, load_separated_bundle(args.china_data), load_config(args.config), args.output
            )
        )
    elif command == "economic-simulate":
        parser.add_argument("--replicates", type=int, default=500)
        parser.add_argument("--months", type=int, default=288)
        parser.add_argument("--industries", type=int, default=8)
        parser.add_argument("--assets", type=int, default=200)
        parser.add_argument("--rank", type=int, default=3)
        parser.add_argument("--scenarios", nargs="+", default=[f"E{i}" for i in range(8)])
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--blas-threads", type=int, default=1)
        args = parser.parse_args(arguments)
        from .models.equilibrium import economic_panel

        result = economic_panel(
            args.output,
            scenarios=args.scenarios,
            repetitions=args.replicates,
            months=args.months,
            n_industries=args.industries,
            n_claims=args.assets,
            rank=args.rank,
            seed=args.seed,
            workers=args.workers,
            blas_threads=args.blas_threads,
        )
        print(json.dumps(dict(attempted=len(result), failed=int(result.status.ne("ok").sum()))))
    elif command in {"economic-full", "economic-full-panel"}:
        if command == "economic-full":
            parser.add_argument("--scenario", choices=[f"E{i}" for i in range(8)], default="E1")
        else:
            parser.add_argument("--scenarios", nargs="+", default=[f"E{i}" for i in range(8)])
            parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--months", type=int, default=288)
        parser.add_argument("--industries", type=int, default=8)
        parser.add_argument("--assets", type=int, default=200)
        parser.add_argument("--rank", type=int, default=3)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--blas-threads", type=int, default=1)
        parser.add_argument("--quick", action="store_true")
        args = parser.parse_args(arguments)
        from .experiments.economic_full import run_economic_full, run_economic_full_panel

        common = dict(
            months=args.months,
            n_industries=args.industries,
            n_assets=args.assets,
            rank=args.rank,
            seed=args.seed,
            quick=args.quick,
            blas_threads=args.blas_threads,
        )
        if command == "economic-full":
            result = run_economic_full(args.scenario, args.output, **common)
        else:
            result = run_economic_full_panel(
                args.output, scenarios=tuple(args.scenarios), workers=args.workers, **common
            )
        print(json.dumps(result))
    elif command == "calibrate-pricing":
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--replicates", type=int, default=1000)
        parser.add_argument("--resamples", type=int, default=4999)
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--lengths", nargs="+", type=int, default=[120, 48, 44, 180])
        parser.add_argument("--block-lengths", nargs="+", type=int, default=[6, 12, 18])
        parser.add_argument(
            "--interval-method",
            choices=["basic_centered", "joint_mean_norm_bounds"],
            default="basic_centered",
        )
        args = parser.parse_args(arguments)
        from .experiments.calibration import CalibrationPlan, run_calibration

        result = run_calibration(
            args.output,
            CalibrationPlan(
                repetitions=args.replicates,
                resamples=args.resamples,
                lengths=tuple(args.lengths),
                block_lengths=tuple(args.block_lengths),
                interval_method=args.interval_method,
                seed=args.seed,
            ),
            workers=args.workers,
        )
        print(json.dumps(result))
    elif command == "build-fundamentals":
        parser.add_argument("--input", required=True)
        parser.add_argument("--min-history", type=int, default=12)
        parser.add_argument(
            "--transformation", choices=["log_growth", "level"], default="log_growth"
        )
        parser.add_argument("--revised-data", action="store_true")
        args = parser.parse_args(arguments)
        from .core.protocol import ensure_resume_contract
        from .core.runtime import file_hash
        from .datasets.fundamentals import load_targets

        output = Path(args.output)
        ensure_resume_contract(
            output, seed=None, data_inputs={"input": file_hash(args.input)}
        )
        target = output / "fundamental_targets.csv"
        if target.is_file():
            print(target)
            return 0
        frame = load_targets(
            args.input,
            min_history=args.min_history,
            transformation=args.transformation,
            real_time=not args.revised_data,
        )
        frame.to_csv(target, index=False)
        print(target)
    elif command == "mechanism":
        for name in ("targets", "messages", "train-end", "start", "end"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--frequency", choices=["M", "Q"], default="Q")
        parser.add_argument("--min-observations", type=int, default=24)
        args = parser.parse_args(arguments)
        from .experiments.mechanism import evaluate_bridge

        evaluate_bridge(
            pd.read_csv(args.targets),
            pd.read_csv(args.messages),
            train_end=args.train_end,
            evaluation_start=args.start,
            evaluation_end=args.end,
            output=args.output,
            frequency=args.frequency,
            min_obs=args.min_observations,
        )
        print(args.output)
    elif command == "ipca":
        for name in ("donor", "test"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--characteristics", nargs="+", required=True)
        parser.add_argument("--rank", type=int, default=3)
        parser.add_argument("--window", type=int, default=120)
        parser.add_argument("--minimum", type=int, default=96)
        parser.add_argument("--start")
        parser.add_argument("--end")
        args = parser.parse_args(arguments)
        from .core.protocol import ensure_resume_contract
        from .core.runtime import file_hash
        from .models.ipca import sequential_ipca

        root = Path(args.output)
        ensure_resume_contract(
            root,
            seed=None,
            data_inputs={"donor": file_hash(args.donor), "test": file_hash(args.test)},
        )
        products = [root / f"{name}.csv" for name in ("predictions", "factors", "diagnostics")]
        if all(path.is_file() for path in products):
            print(root)
            return 0
        result = sequential_ipca(
            pd.read_csv(args.donor),
            pd.read_csv(args.test),
            args.characteristics,
            rank=args.rank,
            window=args.window,
            min_obs=args.minimum,
            start=args.start,
            end=args.end,
        )
        for name, frame in zip(("predictions", "factors", "diagnostics"), result, strict=True):
            frame.to_csv(root / f"{name}.csv", index=False)
        print(root)
    elif command == "audit-support":
        parser.add_argument("--results", required=True)
        parser.add_argument("--states", required=True)
        args = parser.parse_args(arguments)
        from .core.protocol import ensure_resume_contract
        from .core.runtime import file_hash
        from .experiments.support import state_balance

        root = Path(args.output)
        comparison_manifest = Path(args.results) / "pricing_audit/comparison_manifest.json"
        ensure_resume_contract(
            root,
            seed=None,
            data_inputs={
                "states": file_hash(args.states),
            },
        )
        manifest = json.loads(
            comparison_manifest.read_text()
        )
        states = pd.read_csv(args.states, index_col=0)
        states.index = pd.to_datetime(states.index)
        if "known_at" not in states:
            raise ValueError("Support-state input needs known_at provenance")
        known = pd.to_datetime(states.pop("known_at"))
        if (known > states.index - pd.offsets.MonthEnd(1)).any():
            raise ValueError("Support states must be known at the preceding origin")
        for name, sample in manifest["samples"].items():
            state_balance(states, pd.to_datetime(sample["months"])).to_csv(
                root / f"{name}.csv", index=False
            )
        print(root)
    elif command == "procedure-sensitivity":
        for name in ("donor", "test", "rf", "state", "factor-spec", "start", "end", "benchmark"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--resamples", type=int, default=4999)
        parser.add_argument("--seed", type=int, default=42)
        args = parser.parse_args(arguments)

        def read(path):
            """Read the declared artifact without altering its scientific contents.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param path: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            x = pd.read_csv(path, index_col=0)
            x.index = pd.PeriodIndex(x.index, freq="M")
            return x

        specification = json.loads(Path(args.factor_spec).read_text())
        factors = {name: read(path) for name, path in specification.items()}
        from .experiments.sensitivity import run_sensitivity
        from .models.pricing import PricingConfig

        run_sensitivity(
            read(args.donor),
            read(args.test),
            factors,
            read(args.rf).iloc[:, 0],
            read(args.state).iloc[:, 0],
            benchmark=args.benchmark,
            start=args.start,
            end=args.end,
            output=args.output,
            config=PricingConfig(conditional=True, evaluation_conditional=True),
            resamples=args.resamples,
            seed=args.seed,
        )
        print(args.output)
    elif command == "export-canonical":
        parser.add_argument("--run", action="append", required=True)
        parser.add_argument("--evidence", action="append", default=[])
        args = parser.parse_args(arguments)
        from .publication.canonical import export_canonical

        print(
            export_canonical(
                dict(x.split("=", 1) for x in args.run),
                args.output,
                evidence=dict(x.split("=", 1) for x in args.evidence),
            )
        )
    elif command == "install-manuscript-assets":
        parser.add_argument("--source", required=True)
        args = parser.parse_args(arguments)
        from .publication.canonical import install_manuscript_assets

        print(install_manuscript_assets(args.source, args.output))
    return 0
