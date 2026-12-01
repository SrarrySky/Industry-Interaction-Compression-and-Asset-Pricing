"""Explicit, budgeted commands. Downloading data never opens pricing Test."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .core.runtime import jsonable, run_budget, write_json


def load_config(path):
    """Implement the `load_config` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    p = Path(path)
    config = yaml.safe_load(p.read_text())
    if "extends" in config:
        base = load_config(p.parent / config.pop("extends"))

        def merge(a, b):
            """Implement the `merge` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param a: Input argument used by this operation.
            :param b: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            for k, v in b.items():
                if isinstance(v, dict) and isinstance(a.get(k), dict):
                    merge(a[k], v)
                else:
                    a[k] = v
            return a

        config = merge(base, config)
    if "pricing" in config:
        from .models.pricing import PricingConfig

        config["pricing"] = asdict(PricingConfig(**config["pricing"]))
    return config


def _add_resource_options(parser):
    """Implement the `_add_resource_options` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param parser: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser.add_argument("--workers", type=int, help="Maximum independent worker processes")
    parser.add_argument("--blas-threads", type=int, help="Numerical threads per worker")
    parser.add_argument(
        "--memory-limit-gib", type=float, help="Total process-tree RSS budget in GiB"
    )
    parser.add_argument("--wall-time-minutes", type=float)
    parser.add_argument("--min-free-disk-gib", type=float)


def _resource_overrides(config, args, *, simulation=False):
    """Implement the `_resource_overrides` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :param args: Input argument used by this operation.
    :param simulation: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    destination = config.setdefault("monte_carlo" if simulation else "resources", {})
    for key in (
        "workers",
        "blas_threads",
        "memory_limit_gib",
        "wall_time_minutes",
        "min_free_disk_gib",
    ):
        value = getattr(args, key, None)
        if value is not None:
            destination["max_memory_gib" if simulation and key == "memory_limit_gib" else key] = (
                value
            )
    return config


def synthetic_bundle(world):
    """Implement the `synthetic_bundle` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param world: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from types import SimpleNamespace

    months = pd.period_range("2000-01", periods=world.config.n_months, freq="M")
    dates = pd.DatetimeIndex(
        [
            month.start_time + pd.Timedelta(days=int(i))
            for month in months
            for i in range(world.config.days_per_month)
        ]
    )
    columns = [f"industry_{i + 1}" for i in range(world.config.n_industries)]
    daily = pd.DataFrame(world.daily_returns, index=dates, columns=columns)
    # The experiment base seed is world.config.seed (42 by default).  The
    # nonzero offset separates this nuisance-factor stream from the DGP stream.
    rng = np.random.default_rng(world.config.seed + 73)
    factors = rng.normal(0, 0.025, size=(len(months), 6))
    original = world.baseline_factors
    factors[:, : min(6, original.shape[1])] = original[:, :6]
    f = pd.DataFrame(factors, index=months, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])
    f["RF"] = world.true_risk_free_gross - 1
    test = pd.DataFrame(
        world.monthly_test - 1,
        index=months,
        columns=[f"test_asset_{i}" for i in range(world.monthly_test.shape[1])],
    )
    bundle = SimpleNamespace(
        industry_daily=daily,
        factors_monthly=f,
        size_bm_monthly=test,
        momentum_monthly=test.copy(),
        manifest=dict(
            evidence="synthetic_A_B",
            disclaimer="synthetic factor labels are interface placeholders, not French factors",
            world_metadata=world.metadata,
            configuration=asdict(world.config),
        ),
    )
    bundle.donor_monthly = pd.DataFrame(
        world.monthly_donor - 1,
        index=months,
        columns=[f"donor_asset_{i}" for i in range(world.monthly_donor.shape[1])],
    )
    return bundle


def synthetic_analysis_config(world, quick=True):
    """Implement the `synthetic_analysis_config` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param world: Input argument used by this operation.
    :param quick: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    config_path = Path(__file__).resolve().parents[2] / "configs/public.yaml"
    if not config_path.exists():
        config_path = Path("configs/public.yaml")
    if not config_path.exists():
        raise FileNotFoundError(
            "Synthetic analysis requires configs/public.yaml; run from the extracted project root"
        )
    cfg = load_config(config_path)
    months = pd.period_range("2000-01", periods=world.config.n_months, freq="M")
    train_n = int(len(months) * 0.55)
    validation_n = int(len(months) * 0.2)
    cfg["splits"] = dict(
        train_start=str(months[0]),
        train_end=str(months[train_n - 1]),
        validation_start=str(months[train_n]),
        validation_end=str(months[train_n + validation_n - 1]),
        test_start=str(months[train_n + validation_n]),
        test_end=str(months[-1]),
    )
    cfg["operator"]["window"] = min(756, max(60, world.config.days_per_month * 36))
    # Full simulations inherit the current P-route candidate menu. Tiny test/demo
    # worlds retain only feasible values; the execution grid is additionally
    # truncated by the actual numerical rank inside run_analysis.
    maximum_candidate = max(1, world.config.n_industries**2)
    spec = cfg["directions"]["candidates"]
    configured = list(range(1, spec + 1)) if isinstance(spec, int) else list(spec)
    cfg["directions"]["candidates"] = [k for k in configured if k <= maximum_candidate]
    cfg["directions"]["configuration_cap"] = min(
        int(cfg["directions"].get("configuration_cap", maximum_candidate)), maximum_candidate
    )
    # Empirical 100-subspace pricing is a separate experiment, not nested in every MC world.
    cfg["directions"]["random_pricing_repetitions"] = 0
    cfg["pricing_assets"] = {"additional_families": []}
    cfg["functional"]["full_mechanical_audit"] = not quick
    if quick:
        cfg["directions"]["selection_repetitions"] = 29
        cfg["inference"]["conditional_repetitions"] = 29
        cfg["inference"]["pricing_audit_resamples"] = 29
        cfg["pricing"].update(beta_window=24, beta_min_obs=18, sdf_window=48, sdf_min_obs=36)
    cfg["seed"] = world.config.seed
    return cfg


def measured_simulation_metrics(world):
    """Measured finite-propagation audit vs its actual truth, not ideal S2 basis.

    Uses the same function on true and measured return operators. The DGP's
    ideal consumption-sensitive function is a different object, so recovery of
    this propagation proxy is NOT recovery of its economic pricing basis.
    """
    from .experiments.simulation import oracle_metrics
    from .models.operators import (
        coefficient_news,
        covariance_scale,
        fit_monthly_operators,
        learn_directions,
        propagation_value_gradient,
        retention_loss,
    )

    bundle = synthetic_bundle(world)
    cfg = synthetic_analysis_config(world)
    s = cfg["splits"]
    window = cfg["operator"]["window"]
    path = fit_monthly_operators(
        bundle.industry_daily, s["train_end"], window, 0.01, train_start=s["train_start"]
    )
    news = coefficient_news(path)
    train = news.index <= s["train_end"]
    evaluation = news.index > s["validation_end"]
    scale = covariance_scale(news.news[train])
    w = np.ones(world.config.n_industries) / world.config.n_industries
    measured = np.array(
        [
            propagation_value_gradient(a, y, w, 22)[1]
            for a, y in zip(news.reference_matrices, news.states)
        ]
    )
    learned = learn_directions(measured[train], scale, world.config.true_rank)
    month_lookup = {period: i for i, period in enumerate(bundle.factors_monthly.index)}
    positions = np.array([month_lookup[p] for p in path.index])
    transformed = (
        world.true_operators[positions] * path.scale[None, None, :] / path.scale[None, :, None]
    )
    true_grad = np.array(
        [propagation_value_gradient(a, y, w, 22)[1] for a, y in zip(transformed[:-1], news.states)]
    )
    truth = learn_directions(true_grad[train], scale, world.config.true_rank)
    k = world.config.true_rank
    distance = np.linalg.norm(
        learned.basis @ learned.basis.T - truth.basis @ truth.basis.T, "fro"
    ) / np.sqrt(2 * k)
    from scipy.linalg import subspace_angles

    result = oracle_metrics(world)
    result.update(
        measured_operator_rmse=float(np.sqrt(np.mean((path.matrices - transformed) ** 2))),
        measured_propagation_subspace_error=float(distance),
        measured_principal_angle_degrees=float(
            np.rad2deg(subspace_angles(learned.basis, truth.basis)).max()
        ),
        measured_transfer_loss=retention_loss(measured[evaluation] @ scale.sqrt, learned.basis),
        measured_vs_true_propagation_retention=1
        - retention_loss(true_grad[evaluation] @ scale.sqrt, learned.basis),
        measurement_scope="finite return-propagation proxy; NOT ideal S2 economic functional or equilibrium C",
    )
    return result


def main(argv=None):
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import sys

    from .research_cli import COMMANDS
    from .research_cli import main as research_main

    selected_argv = sys.argv[1:] if argv is None else argv
    if selected_argv and selected_argv[0] in COMMANDS:
        return research_main(selected_argv)

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Research commands (use COMMAND --help): " + ", ".join(sorted(COMMANDS))),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download")
    d.add_argument("--config", default="configs/public.yaml")
    d.add_argument("--include-49", action="store_true")
    d.add_argument("--refresh", action="store_true")
    tu = sub.add_parser("download-tushare")
    tu.add_argument(
        "--endpoint",
        choices=[
            "stock_basic",
            "daily",
            "daily_basic",
            "adj_factor",
            "fina_indicator",
            "income",
            "balancesheet",
        ],
        help="Single endpoint; omit to download the full A-share preset",
    )
    tu.add_argument("--params", default="{}", help="JSON object of endpoint parameters")
    tu.add_argument("--cache", default="data/raw/tushare")
    tu.add_argument("--token-env", default="TUSHARE_TOKEN")
    tu.add_argument("--start-date", default="20140101", help="Preset trade-date lower bound")
    tu.add_argument("--end-date", default="20261231", help="Preset trade-date upper bound")
    tu.add_argument("--sleep", type=float, default=0.2, help="Seconds between preset API calls")
    wrds = sub.add_parser("build-wrds")
    wrds.add_argument("--dsf", default="data/CRSP/crsp_dsf.csv")
    wrds.add_argument("--delist", default="data/CRSP/crsp_dsedelist.csv")
    wrds.add_argument("--name-history", default="data/CRSP/crsp_name_history.csv")
    wrds.add_argument("--funda", default="data/CRSP/comp_funda.csv")
    wrds.add_argument("--fundq", default="data/CRSP/comp_fundq.csv")
    wrds.add_argument("--linktable", default="data/CRSP/crsp_ccmxpf_linktable.csv")
    wrds.add_argument("--output", required=True)
    wrds.add_argument("--start", default="1970-01-01")
    wrds.add_argument("--end", default="2024-12-31")
    wrds.add_argument("--stock-chunk-rows", type=int, default=250_000)
    wrds.add_argument("--funda-chunk-rows", type=int, default=100_000)
    wrds.add_argument("--compustat-unit-multiplier", type=float, default=1_000_000.0)
    ash = sub.add_parser("build-ashare")
    ash.add_argument("--daily", required=True)
    ash.add_argument("--adj-factor", required=True)
    ash.add_argument("--daily-basic", required=True)
    ash.add_argument("--stock-basic", required=True)
    ash.add_argument("--balancesheet")
    ash.add_argument("--industry-map", help="JSON file mapping permanent_id -> industry")
    ash.add_argument("--output", required=True)
    china_download = sub.add_parser(
        "download-china", help="Resume the complete Tushare China raw-data snapshot"
    )
    china_download.add_argument("--config", default="configs/china.yaml")
    china_preflight = sub.add_parser(
        "preflight-china", help="Check configured China data/artifact volumes before running"
    )
    china_preflight.add_argument("--config", default="configs/china.yaml")
    china_convert = sub.add_parser(
        "build-china", help="Convert the full Tushare snapshot to three canonical S tables"
    )
    china_convert.add_argument("--config", default="configs/china.yaml")
    china_bundle = sub.add_parser(
        "build-china-bundle", help="Build donor/test A-share portfolios and local CNY factors"
    )
    china_bundle.add_argument("--config", default="configs/china.yaml")
    china_validate = sub.add_parser(
        "validate-china", help="Run the China-only Train/Validation experiment without Test"
    )
    china_validate.add_argument("--config", default="configs/china.yaml")
    china_transfer = sub.add_parser(
        "transfer-china", help="Apply a completed fixed US scale/basis to China Validation"
    )
    china_transfer.add_argument("--config", default="configs/china.yaml")
    china_transfer.add_argument("--us-results")
    china_transfer.add_argument("--china-results")
    china_transfer.add_argument("--china-data")
    china_transfer.add_argument("--output")
    china_transfer.add_argument("--workers", type=int, default=4)
    china_transfer.add_argument("--route", help="Configured US route label, for example P or S")
    china_transfer.add_argument(
        "--protocol",
        choices=["legacy", "common_refit"],
        help=(
            "legacy keeps the mixed-coordinate replay; common_refit re-estimates raw "
            "returns in frozen common US units before evaluation"
        ),
    )
    pricing_audit = sub.add_parser(
        "audit-pricing",
        help="Build comparison-specific pricing samples, availability ledgers and H3 tables",
    )
    pricing_audit.add_argument("--results", required=True)
    pricing_audit.add_argument("--output")
    pricing_audit.add_argument("--route", default="unspecified")
    pricing_audit.add_argument("--benchmark")
    pricing_audit.add_argument("--start")
    pricing_audit.add_argument("--end")
    pricing_audit.add_argument("--block-length", type=int, default=12)
    pricing_audit.add_argument("--resamples", type=int, default=4999)
    pricing_audit.add_argument("--margin-bps", type=float, default=5.0)
    pricing_audit.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run")
    r.add_argument("--config", default="configs/public.yaml")
    r.add_argument("--data", default="data/canonical")
    r.add_argument("--output", required=True)
    r.add_argument("--phase", choices=["validation", "test"], default="validation")
    r.add_argument("--test-mode", choices=["exploratory", "confirmatory"])
    r.add_argument("--freeze")
    r.add_argument(
        "--calibration",
        help="Passed conditional pricing calibration manifest used by this run",
    )
    separated = sub.add_parser("run-separated")
    separated.add_argument("--config", default="configs/separated.yaml")
    separated.add_argument("--data", required=True)
    separated.add_argument("--output", required=True)
    separated.add_argument("--phase", choices=["validation", "test"], default="validation")
    separated.add_argument("--test-mode", choices=["exploratory", "confirmatory"])
    separated.add_argument("--freeze")
    separated.add_argument(
        "--calibration",
        help="Passed conditional pricing calibration manifest used by this run",
    )
    supplement_s = sub.add_parser(
        "supplement-s", help="Run the labelled lower-history SDF sensitivity for route S"
    )
    supplement_s.add_argument("--config", default="configs/supplement_s.yaml")
    supplement_s.add_argument("--baseline-config", default="configs/separated.yaml")
    supplement_s.add_argument("--baseline-results", required=True)
    supplement_s.add_argument("--data", required=True)
    supplement_s.add_argument("--output", required=True)
    supplement_s.add_argument("--phase", choices=["validation", "test"], default="validation")
    supplement_s.add_argument("--calibration")
    for supplement_name, supplement_config in (
        ("supplement-p", "configs/supplement_p.yaml"),
        ("supplement-p49", "configs/supplement_p49.yaml"),
        ("supplement-china", "configs/supplement_china.yaml"),
    ):
        supplement_parser = sub.add_parser(supplement_name)
        supplement_parser.add_argument("--config", default=supplement_config)
        supplement_parser.add_argument("--baseline-config")
        supplement_parser.add_argument("--baseline-results", required=True)
        supplement_parser.add_argument("--data", required=True)
        supplement_parser.add_argument("--output", required=True)
        supplement_parser.add_argument("--phase", choices=["validation", "test"], default="validation")
        supplement_parser.add_argument("--calibration")
    demo = sub.add_parser("demo")
    demo.add_argument("--output", default="artifacts/demo")
    demo.add_argument("--seed", type=int, default=42)
    sim = sub.add_parser("simulate")
    sim.add_argument("--config", default="configs/simulation_smoke.yaml")
    sim.add_argument("--output", required=True)
    sim.add_argument("--mode", choices=["oracle", "measured", "full"], default="measured")
    sim.add_argument("--replicates", type=int, help="Override monte_carlo.n_replicates")
    sim.add_argument(
        "--replicate-start",
        type=int,
        help="First replicate ID, for an addressed rerun in a fresh output directory",
    )
    sim.add_argument("--artifact-retention", choices=["checkpoint", "compact", "full"])
    bootstrap = sub.add_parser("bootstrap")
    bootstrap.add_argument("--config", default="configs/public.yaml")
    bootstrap.add_argument("--data", default="data/canonical")
    bootstrap.add_argument("--output", required=True)
    bootstrap.add_argument(
        "--replicates",
        type=int,
        help="Override bootstrap.n_replicates (default: configuration or 2)",
    )
    bootstrap.add_argument("--block-length", type=int)
    bootstrap.add_argument("--replicate-start", type=int)
    bootstrap.add_argument("--artifact-retention", choices=["checkpoint", "compact", "full"])
    bootstrap.add_argument("--separated", action="store_true")
    kns = sub.add_parser("kns-l2")
    for name in ["donor", "test", "market", "rf", "output"]:
        kns.add_argument("--" + name, required=True)
    kns.add_argument("--kappa", type=float, default=0.3)
    kns.add_argument("--start", default="2000-01")
    kns.add_argument("--end", default="2009-12")
    kns.add_argument(
        "--input-kind",
        choices=["donor_characteristic_portfolios", "input_matched_variant"],
        default="input_matched_variant",
    )
    vis = sub.add_parser("figures")
    vis.add_argument("--results", required=True)
    vis.add_argument("--output")
    prof = sub.add_parser("profile")
    prof.add_argument("--output", default="artifacts/profile")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--config", default="configs/public.yaml")
    freeze.add_argument("--data", default="data/canonical")
    freeze.add_argument("--calibration", required=True)
    freeze.add_argument(
        "--usage-ledger",
        required=True,
        help="Existing cross-task JSONL data-use ledger; never inferred from one run",
    )
    freeze.add_argument("--output", default="artifacts/freeze.json")
    for resource_parser in (r, separated, supplement_s, sim, bootstrap):
        _add_resource_options(resource_parser)
    for supplement_name in ("supplement-p", "supplement-p49", "supplement-china"):
        _add_resource_options(sub.choices[supplement_name])
    args = parser.parse_args(argv)
    if args.command == "download":
        from .datasets.data import download_public_bundle, save_public_bundle

        c = load_config(args.config)
        b = download_public_bundle(
            c["data"]["cache"],
            start=c["data"]["start"],
            end=c["data"]["end"],
            refresh=args.refresh,
            include_49=args.include_49,
        )
        save_public_bundle(b, c["data"]["canonical"])
        print(
            json.dumps({"canonical": c["data"]["canonical"], "sources": len(b.manifest["sources"])})
        )
    elif args.command == "download-tushare":
        if args.endpoint is None:
            from .datasets.data import download_tushare_preset

            manifest = download_tushare_preset(
                args.cache,
                start_date=args.start_date,
                end_date=args.end_date,
                token_env=args.token_env,
                sleep=args.sleep,
            )
            print(json.dumps({"manifest": str(manifest)}))
        else:
            from .datasets.data import download_tushare_api

            params = json.loads(args.params)
            if not isinstance(params, dict):
                raise ValueError("--params must be a JSON object")
            path = download_tushare_api(args.endpoint, params, args.cache, token_env=args.token_env)
            print(json.dumps({"path": str(path)}))
    elif args.command == "build-wrds":
        from .datasets.wrds import build_wrds_inputs

        manifest = build_wrds_inputs(
            args.dsf,
            args.delist,
            args.name_history,
            args.funda,
            args.linktable,
            args.output,
            quarterly_path=args.fundq,
            start=args.start,
            end=args.end,
            stock_chunk_rows=args.stock_chunk_rows,
            funda_chunk_rows=args.funda_chunk_rows,
            unit_multiplier=args.compustat_unit_multiplier,
        )
        print(json.dumps({"manifest": str(manifest)}))
    elif args.command == "build-ashare":
        from .datasets.ashare import build_ashare_inputs

        industry_map = None
        if args.industry_map:
            industry_map = json.loads(Path(args.industry_map).read_text())
        manifest = build_ashare_inputs(
            args.daily,
            args.adj_factor,
            args.daily_basic,
            args.stock_basic,
            args.output,
            balance_sheet_path=args.balancesheet,
            industry_map=industry_map,
        )
        print(json.dumps({"manifest": str(manifest)}))
    elif args.command == "preflight-china":
        from .equities.china import preflight_china_storage

        print(json.dumps(preflight_china_storage(load_config(args.config))))
    elif args.command == "download-china":
        from .datasets.tushare_download import download_china

        manifest = download_china(load_config(args.config))
        print(json.dumps({"manifest": str(manifest)}))
    elif args.command == "build-china":
        from .equities.china import build_china_inputs

        manifest = build_china_inputs(load_config(args.config))
        print(json.dumps({"manifest": str(manifest)}))
    elif args.command == "build-china-bundle":
        from .equities.stock_project import build_separated_bundle

        c = load_config(args.config)
        china = c["china"]
        salt = os.environ.get(china.get("salt_env", "CHINA_SPLIT_SALT"))
        if not salt:
            raise RuntimeError(
                f"Set the frozen salt in environment variable {china.get('salt_env', 'CHINA_SPLIT_SALT')}"
            )
        canonical = Path(china["canonical"])
        bundle = build_separated_bundle(
            canonical / "stocks.csv",
            canonical / "classifications.csv",
            canonical / "disclosures.csv",
            china["separated"],
            Path(china["raw"]) / "french_cache_unused",
            salt=salt,
            industries=tuple(china["industries"]),
            start=china["start"],
            end=china["end"],
            missing_delisting=china.get("missing_delisting", "nan"),
            chunk_rows=china.get("chunk_rows", 250_000),
            memory_mb=china.get("bundle_memory_mb", 12_288),
            minimum_industry_stocks=china.get("minimum_industry_stocks", 5),
            minimum_portfolio_stocks=china.get("minimum_portfolio_stocks", 3),
            minimum_breakpoint_stocks=china.get("minimum_breakpoint_stocks", 20),
            minimum_cap_coverage=china.get("minimum_cap_coverage", 0.95),
            maximum_weight_age_days=china.get("maximum_weight_age_days", 14),
            market="CN",
            risk_free_path=canonical / "shibor.csv",
        )
        print(
            json.dumps(
                {
                    "directory": china["separated"],
                    "donor_assets": bundle.donor_monthly.shape[1],
                    "test_assets": bundle.size_bm_monthly.shape[1],
                }
            )
        )
    elif args.command == "validate-china":
        from .equities.stock_project import load_separated_bundle
        from .experiments.pipeline import run_public

        c = load_config(args.config)
        china = c["china"]
        result = run_public(
            load_separated_bundle(china["separated"]),
            c,
            china["validation_output"],
            phase="validation",
        )
        print(json.dumps(jsonable(result)))
    elif args.command == "transfer-china":
        from .equities.china import cross_market_transfer
        from .equities.transfer import common_refit_transfer

        c = load_config(args.config)
        china = c["china"]
        routes = china.get("transfer_routes")
        if args.us_results or args.output:
            selected_routes = {
                args.route or "explicit": {
                    "us_results": args.us_results or china.get("us_results"),
                    "output": args.output or china.get("transfer_output"),
                }
            }
        elif args.route:
            if args.route not in routes:
                raise ValueError(f"Unknown China transfer route: {args.route}")
            selected_routes = {args.route: routes[args.route]}
        elif routes:
            selected_routes = routes
        elif routes is None:
            raise ValueError("China transfer routes are disabled in this configuration")
        else:
            selected_routes = {
                "legacy": {
                    "us_results": china["us_results"],
                    "output": china["transfer_output"],
                }
            }
        completed = {}
        for route, spec in selected_routes.items():
            if not spec.get("us_results") or not spec.get("output"):
                raise ValueError(f"China transfer route {route} needs us_results and output")
            import numpy as np

            us_path = Path(spec["us_results"]) / "operator_path.npz"
            if not us_path.is_file():
                raise FileNotFoundError(f"US operator path not found: {us_path}")
            us_basis_columns = int(np.load(us_path)["basis"].shape[1])
            configured = list(range(1, us_basis_columns + 1))
            candidates = [
                k for k in (configured or range(1, us_basis_columns + 1)) if k <= us_basis_columns
            ]
            if not candidates:
                raise ValueError("No configured transfer candidate fits the source basis rank")
            protocol = spec.get("protocol", args.protocol or "common_refit")
            runner = common_refit_transfer if protocol == "common_refit" else cross_market_transfer
            path = runner(
                spec["us_results"],
                args.china_results or china["validation_output"],
                args.china_data or china["separated"],
                spec["output"],
                candidates=candidates,
                validation_start=c["splits"]["validation_start"],
                validation_end=c["splits"]["validation_end"],
                horizon=c["functional"]["horizon"],
                discount=c["functional"]["discount"],
                us_route=route,
                **({"workers": args.workers} if protocol == "common_refit" else {}),
            )
            completed[route] = str(path)
        print(json.dumps({"transfer_curves": completed}))
    elif args.command == "audit-pricing":
        from .experiments.pricing_audit import load_saved_results, write_pricing_audit

        results_dir = Path(args.results)
        loaded = load_saved_results(results_dir)
        if not loaded:
            raise FileNotFoundError(f"No saved pricing model directories under {results_dir}")
        benchmark = args.benchmark
        configuration = results_dir / "configuration.json"
        if benchmark is None and configuration.is_file():
            benchmark = json.loads(configuration.read_text()).get("benchmarks", {}).get("name")
        if benchmark is None:
            benchmark = "FF5_MOM" if "FF5_MOM" in loaded else ("CN4" if "CN4" in loaded else None)
        if benchmark is None:
            raise ValueError("Specify --benchmark; the configured benchmark name is unavailable")
        summary = write_pricing_audit(
            args.output or (results_dir / "pricing_audit"),
            route=args.route,
            results=loaded,
            benchmark=benchmark,
            evaluation_start=args.start,
            evaluation_end=args.end,
            tolerance=args.margin_bps / 10000,
            block_length=args.block_length,
            n_bootstrap=args.resamples,
            seed=args.seed,
        )
        print(json.dumps(jsonable(summary)))
    elif args.command in {"supplement-s", "supplement-p", "supplement-p49", "supplement-china"}:
        from .datasets.data import load_public_bundle
        from .equities.stock_project import load_separated_bundle
        from .experiments.supplement import run_supplement

        c = _resource_overrides(load_config(args.config), args)
        task = {"supplement-s": "S", "supplement-p": "P", "supplement-p49": "P49", "supplement-china": "China"}[args.command]
        baseline_defaults = {"S": "configs/separated.yaml", "P": "configs/public.yaml", "P49": "configs/stress49.yaml", "China": "configs/china.yaml"}
        baseline_c = load_config(args.baseline_config or baseline_defaults[task])
        if args.calibration:
            c.setdefault("inference", {})["calibration_file"] = str(
                Path(args.calibration).resolve()
            )
        bundle = load_separated_bundle(args.data) if task == "China" or task == "S" else load_public_bundle(args.data)
        if task == "P49":
            from dataclasses import replace

            if bundle.industry49_daily is None:
                raise ValueError("Download --include-49 first")
            bundle = replace(bundle, industry_daily=bundle.industry49_daily)
        result = run_supplement(
            bundle,
            c,
            baseline_c,
            args.baseline_results,
            args.output,
            task=task,
            phase=args.phase,
        )
        print(json.dumps(jsonable(result)))
    elif args.command in {"run", "run-separated"}:
        from .datasets.data import load_public_bundle
        from .experiments.pipeline import run_public

        c = _resource_overrides(load_config(args.config), args)
        if args.command == "run-separated":
            from .equities.stock_project import load_separated_bundle

            b = load_separated_bundle(args.data)
        else:
            b = load_public_bundle(args.data)
        if args.calibration:
            c.setdefault("inference", {})["calibration_file"] = str(
                Path(args.calibration).resolve()
            )
        if c.get("industry_count") == 49:
            if b.industry49_daily is None:
                raise ValueError("Download --include-49 first")
            from dataclasses import replace

            b = replace(b, industry_daily=b.industry49_daily)
        print(
            json.dumps(
                jsonable(run_public(b, c, args.output, args.phase, args.test_mode, args.freeze))
            )
        )
    elif args.command == "demo":
        from .experiments.pipeline import run_analysis
        from .experiments.simulation import SimulationConfig, simulate_world

        world = simulate_world(
            SimulationConfig(n_industries=4, n_assets=40, n_months=240, true_rank=2, seed=args.seed)
        )
        c = synthetic_analysis_config(world)
        with run_budget(c["resources"], args.output) as cp:
            result = run_analysis(
                synthetic_bundle(world), c, args.output, evidence="synthetic_A_B", checkpoint=cp
            )
        print(json.dumps(jsonable(result)))
    elif args.command == "simulate":
        from .experiments.simulation import (
            MonteCarloPlan,
            SimulationConfig,
            oracle_metrics,
            run_monte_carlo,
        )

        c = _resource_overrides(load_config(args.config), args, simulation=True)
        if args.replicates is not None:
            c["monte_carlo"]["n_replicates"] = args.replicates
        if args.replicate_start is not None:
            c["monte_carlo"]["replicate_start"] = args.replicate_start
        if args.artifact_retention is not None:
            c["monte_carlo"]["artifact_retention"] = args.artifact_retention
        simulation = SimulationConfig(**c["simulation"])
        mc = dict(c["monte_carlo"])
        mc["scenarios"] = tuple(mc["scenarios"])
        plan = MonteCarloPlan(**mc)
        if args.mode == "full":
            from .experiments.bootstrap_pipeline import FullSimulationPipeline

            callback = FullSimulationPipeline(
                Path(args.output) / "replicate_pipelines",
                {
                    "workers": 1,
                    "blas_threads": plan.blas_threads,
                    **(
                        {"memory_limit_gib": plan.max_memory_gib / plan.workers}
                        if plan.max_memory_gib is not None
                        else {}
                    ),
                    **(
                        {"wall_time_minutes": plan.wall_time_minutes}
                        if plan.wall_time_minutes is not None
                        else {}
                    ),
                    **(
                        {"min_free_disk_gib": plan.min_free_disk_gib}
                        if plan.min_free_disk_gib is not None
                        else {}
                    ),
                },
                artifact_retention=plan.artifact_retention,
                seed=plan.seed,
                first_replicate=plan.replicate_start,
            )
        else:
            callback = measured_simulation_metrics if args.mode == "measured" else oracle_metrics
        result = run_monte_carlo(simulation, plan, args.output, callback)
        print(json.dumps(result))
        if not result["status"].startswith("completed"):
            return 2
    elif args.command == "bootstrap":
        from .experiments.bootstrap_pipeline import run_public_bootstrap

        if args.separated:
            from .equities.stock_project import load_separated_bundle

            b = load_separated_bundle(args.data)
        else:
            from .datasets.data import load_public_bundle

            b = load_public_bundle(args.data)
        c = _resource_overrides(load_config(args.config), args)
        if c.get("industry_count") == 49:
            from dataclasses import replace

            if b.industry49_daily is None:
                raise ValueError("P-49 bootstrap requires the frozen 49-industry data")
            b = replace(b, industry_daily=b.industry49_daily)
        if args.block_length is not None:
            c.setdefault("bootstrap", {})["block_length"] = args.block_length
        if args.replicate_start is not None:
            c.setdefault("bootstrap", {})["replicate_start"] = args.replicate_start
        if args.artifact_retention is not None:
            c.setdefault("bootstrap", {})["artifact_retention"] = args.artifact_retention
        result = run_public_bootstrap(b, c, args.output, args.replicates)
        print(json.dumps(jsonable(result)))
        if not result["status"].startswith("completed"):
            return 2
    elif args.command == "kns-l2":
        from .models.kns import sequential_kns_l2

        def read_monthly(path):
            """Implement the `read_monthly` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param path: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            f = pd.read_csv(path, index_col=0)
            f.index = pd.PeriodIndex(f.index, freq="M")
            return f

        with run_budget(dict(workers=1, blas_threads=1), args.output):
            result = sequential_kns_l2(
                read_monthly(args.donor),
                read_monthly(args.test),
                read_monthly(args.market).iloc[:, 0],
                read_monthly(args.rf).iloc[:, 0],
                kappa=args.kappa,
                evaluation_start=args.start,
                evaluation_end=args.end,
                input_kind=args.input_kind,
            )
            result.save(args.output)
        print(json.dumps(jsonable(result.summary)))
    elif args.command == "figures":
        from .publication.visuals import load_visual_payload, render_figures

        output = args.output or str(Path(args.results) / "figures")
        files = render_figures(load_visual_payload(args.results), output)
        print(json.dumps({"files": len(files), "directory": output}))
    elif args.command == "profile":
        from .experiments.simulation import SimulationConfig, profiling_projection, simulate_world

        result = {}
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        with run_budget(dict(workers=1, blas_threads=1), output):
            start = time.perf_counter()
            for seed in range(3):
                measured_simulation_metrics(simulate_world(SimulationConfig(seed=42 + seed)))
            seconds = (time.perf_counter() - start) / 3
            result.update(
                measured_seconds_per_replica=seconds,
                measured_projection=profiling_projection(seconds, workers=1),
                note="measurement-only callback; add measured full pricing/bootstrap costs separately",
            )
        write_json(output / "profile.json", result)
        print(json.dumps(jsonable(result)))
    elif args.command == "freeze":
        from .datasets.data import load_public_bundle
        c = load_config(args.config)
        cal = json.loads(Path(args.calibration).read_text())
        from .core.protocol import (
            assert_unused_evaluation,
            digest,
            validate_generated_calibration,
        )

        validate_generated_calibration(cal, c)
        from .equities.stock_project import load_separated_bundle

        b = (
            load_separated_bundle(args.data)
            if (Path(args.data) / "separation_manifest.json").exists()
            else load_public_bundle(args.data)
        )
        test_months = pd.period_range(c["splits"]["test_start"], c["splits"]["test_end"], freq="M")
        assert_unused_evaluation(args.usage_ledger, market=c.get("branch", "P"), months=test_months)
        write_json(
            args.output,
            dict(
                input_manifest_sha256=digest(b.manifest),
                calibration_passed=True,
                calibration_relative_path=os.path.relpath(
                    Path(args.calibration).resolve(), Path(args.output).parent.resolve()
                ),
                usage_ledger=str(Path(args.usage_ledger).resolve()),
            ),
        )
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
