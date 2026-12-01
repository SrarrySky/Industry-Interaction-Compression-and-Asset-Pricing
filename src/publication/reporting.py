"""Extract manuscript tables and figures from saved experimental evidence.

This module does not fit models, open new data, or manufacture unavailable
estimates. CSV files retain missing numeric cells; LaTeX displays an em dash.
Every table carries the evidence tier and the scope of its uncertainty.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.runtime import output_lock, write_json
from ..experiments.inference import monte_carlo_rate
from ..experiments.simulation import SCENARIOS
from .visuals import load_visual_payload, normalize_visual_payload, render_figures

TABLE_NAMES = (
    "table1_data",
    "table2_competition",
    "table4_pricing",
    "table5_riskprices",
    "table6_omission",
)
PAYLOAD_KEYS = (
    "spectra",
    "retention",
    "stability",
    "simulations",
    "asset_pricing",
    "risk_prices",
    "pricing",
    "complement",
    "mechanisms",
    "horizons",
)
MODEL_NAMES = {
    "MKT": "Market",
    "FF3": "FF3",
    "FF5_MOM": "FF5 + momentum",
    "FF5_MOM_OP": "FF5 + MOM + retained news",
    "FF5_MOM_OPPCA": "FF5 + MOM + operator PCA",
    "FF5_MOM_RETURN_PCA": "FF5 + MOM + return PCA",
    "FF5_MOM_RP_PCA": "FF5 + MOM + donor RP-PCA",
    "FF5_MOM_DY_CHANGE": "FF5 + MOM + DY connectedness change",
    "FF5_MOM_RANDOM": "FF5 + MOM + fixed random directions",
    "RIDGE_RETURN_SDF": "Donor-return ridge SDF",
    "FF5_MOM_ALLNEWS": "FF5 + MOM + all news",
    "FF5_MOM_OP_COMP": "FF5 + MOM + retained and complement",
    "DNI_FAITHFUL": "DNI (faithful reproduction)",
    "DNR_FAITHFUL": "Dynamic Network Risk (faithful)",
    "KNS_NATIVE": "KNS (native characteristic portfolios)",
    "IPCA": "IPCA",
    "CIV": "CIV",
}

# This is a methodological comparison, never a ranking inferred from losses.
COMPETITORS = (
    (
        "Herskovic (2018); Ramirez (2024)",
        "Production networks and equilibrium risk",
        "Proxy operators require an external economic bridge",
        (),
    ),
    (
        "Uddin et al. (2024)",
        "Signed-Laplacian network-change pricing",
        "Faithful DNI; bidirectional increment and omission",
        ("DNI_FAITHFUL",),
    ),
    (
        "Barunik and Ellington (2020)",
        "Horizon-specific Dynamic Network Risk",
        "Original horizon convention and common asset menu",
        ("DNR_FAITHFUL",),
    ),
    (
        "Diebold-Yilmaz; Barunik-Krehlik",
        "Directed and frequency connectedness",
        "DY change is descriptive; frequency method remains separate",
        ("FF5_MOM_DY_CHANGE",),
    ),
    (
        "Lettau and Pelger (2020)",
        "Return variance and expected-return factors",
        "Donor RP-PCA; matched information and dimension",
        ("FF5_MOM_RP_PCA",),
    ),
    (
        "Kelly, Pruitt and Su (2019)",
        "Characteristics and time-varying exposures",
        "Same information timing and test menu",
        ("IPCA",),
    ),
    (
        "Kozak, Nagel and Santosh (2020)",
        "High-dimensional SDF shrinkage",
        "Native signals; donor-return ridge is a distinct comparator",
        ("KNS_NATIVE",),
    ),
    (
        "Giglio-Xiu; Giglio-Xiu-Zhang",
        "Omitted and weak-factor risk prices",
        "Exposure diagnostics and full generated-chain uncertainty",
        (),
    ),
    (
        "Constantine et al. (2014)",
        "Gradient second moments and active subspaces",
        "Generated financial measurement and future pricing",
        (),
    ),
    (
        "Ellington et al. (2026)",
        "Industry TVP connections and return prediction",
        "Independent pricing endpoint and fixed-space omission",
        (),
    ),
    (
        "Ren et al. (2026)",
        "Chinese supply-chain centrality and returns",
        "Common action space and institutional transfer boundary",
        (),
    ),
)


def _json(path: Path) -> dict[str, Any]:
    """Implement the `_json` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _csv(path: Path) -> pd.DataFrame:
    """Implement the `_csv` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _beta_history(path: Path) -> pd.DataFrame:
    """Read the declared two-column index, including the known legacy header.

    Earlier saved beta histories had two index columns but a one-column index
    header. Recognize that exact layout, instead of accepting pandas' implicit
    index inference and thereby shifting economic variables by one column.
    """
    if not path.exists():
        return pd.DataFrame()
    open_text = gzip.open if path.suffix == ".gz" else open
    with open_text(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header, first = next(reader, []), next(reader, [])
    if header[:2] == ["month", "n_obs"] and len(first) == len(header) + 1:
        return pd.read_csv(path, names=["month", "asset", *header[1:]], header=0, index_col=False)
    return pd.read_csv(path)


def _finite(value: Any) -> float | None:
    """Implement the `_finite` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
        return float(value) if np.isfinite(value) else None
    return None


def _median(frame: pd.DataFrame, column: str) -> float | None:
    """Implement the `_median` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param column: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    values = values[np.isfinite(values)]
    return float(values.median()) if len(values) else None


def _frame(payload: Mapping[str, Any], key: str) -> pd.DataFrame:
    """Implement the `_frame` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param payload: Input argument used by this operation.
    :param key: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.DataFrame(payload.get(key, []))


def _month_count(start: str | None, end: str | None) -> int | None:
    """Implement the `_month_count` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return len(pd.period_range(start, end, freq="M")) if start and end else None


def _evidence_scope(snapshot: Mapping[str, Any]) -> str:
    """Implement the `_evidence_scope` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    summary, meta = snapshot["summary"], snapshot["payload"].get("metadata", {})
    evidence = summary.get("evidence_level", meta.get("evidence_kind", "unavailable"))
    stage = summary.get("phase", meta.get("stage", "unavailable"))
    return f"Evidence: {evidence}; evaluation stage: {stage}."


def load_results(directory: str | Path | None) -> dict[str, Any]:
    """Read one pipeline run, without recursively pooling incompatible runs."""
    root = Path(directory).resolve() if directory is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"Result directory does not exist: {root}")
    result: dict[str, Any] = {
        "root": root,
        "summary": {},
        "config": {},
        "input_manifest": {},
        "inference": {},
        "comparison": pd.DataFrame(),
        "payload": {},
        "diagnostics": pd.DataFrame(),
        "valid_price_months": None,
    }
    if root is None:
        return result
    if not any(
        (root / name).exists()
        for name in (
            "summary.json",
            "visual_payload.json",
            "visuals_payload.json",
            "model_comparison.csv",
        )
    ):
        raise ValueError(f"No recognized pipeline evidence in {root}")
    result.update(
        summary=_json(root / "summary.json"),
        config=_json(root / "configuration.json"),
        input_manifest=_json(root / "input_manifest.json"),
        inference=_json(root / "conditional_inference.json"),
        comparison=_csv(root / "model_comparison.csv"),
        payload=load_visual_payload(root),
    )
    result["canonical_pairs"] = _csv(root / "pricing_audit" / "paired_losses.csv")
    result["canonical_h3"] = _csv(root / "pricing_audit" / "h3_fullnews_audit.csv")
    comparison = result["comparison"]
    if not comparison.empty and (
        "model" not in comparison or comparison["model"].duplicated().any()
    ):
        raise ValueError("model_comparison.csv requires unique model labels")
    primary = root / "pricing" / "FF5_MOM_OP"
    prices = _csv(primary / "fmb_lambdas.csv")
    diagnostics = _csv(primary / "diagnostics.csv")
    if not prices.empty and "month" in prices:
        numeric = prices.drop(columns="month").apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(numeric).all(axis=1)
        months = set(prices.loc[valid, "month"].astype(str))
        result["valid_price_months"] = len(months)
        if "month" in diagnostics:
            diagnostics = diagnostics[diagnostics["month"].astype(str).isin(months)]
    result["diagnostics"] = diagnostics
    meta = result["payload"].setdefault("metadata", {})
    meta.setdefault("evidence_kind", result["summary"].get("evidence_level", "unavailable"))
    meta.setdefault("stage", result["summary"].get("phase", "unavailable"))
    meta.setdefault("claim_scope", "Saved output; no generated-chain calibration inferred")
    tolerance = result["config"].get("inference", {}).get("alpha_equivalence_bps")
    if tolerance is not None:
        meta["alpha_tolerance_bps"] = tolerance
    if not result["payload"].get("asset_pricing"):
        assets, factor = _saved_asset_exposures(primary)
        if assets:
            result["payload"]["asset_pricing"] = assets
            meta["asset_beta_factor"] = factor
    return result


def _saved_asset_exposures(primary: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Mean past-window beta and observed returns, from saved legal rows only."""
    beta_path = primary / "beta_history.csv.gz"
    if not beta_path.is_file():
        beta_path = primary / "beta_history.csv"
    beta = _beta_history(beta_path)
    predictions, errors = _csv(primary / "predictions.csv"), _csv(primary / "pricing_errors.csv")
    factors = [c for c in beta if str(c).startswith("OP")]
    if (
        not factors
        or not {"month", "asset"}.issubset(beta)
        or any(f.empty or "month" not in f for f in (predictions, errors))
    ):
        return [], None
    factor = factors[0]
    predictions, errors = [f.set_index("month") for f in (predictions, errors)]
    if predictions.index.has_duplicates or errors.index.has_duplicates:
        raise ValueError("Saved pricing files contain duplicate months")
    observed = predictions + errors
    complete = np.isfinite(observed.apply(pd.to_numeric, errors="coerce")).all(axis=1)
    observed = observed.loc[complete]
    beta = beta[beta["month"].astype(str).isin(observed.index.astype(str))]
    records = []
    for asset, frame in beta.groupby("asset", sort=False):
        if asset not in observed:
            continue
        frame = frame.set_index("month")
        if frame.index.has_duplicates:
            raise ValueError("Saved beta history contains duplicate asset-month rows")
        legal = frame.index.intersection(observed.index)
        values = pd.to_numeric(frame.loc[legal, factor], errors="coerce")
        finite = np.isfinite(values)
        legal = legal[finite]
        if len(legal):
            records.append(
                {
                    "asset": asset,
                    "family": "primary saved test assets",
                    "factor": factor,
                    "beta": float(values.loc[legal].mean()),
                    "mean_return_bps": float(observed.loc[legal, asset].mean() * 10000),
                    "n_months": len(legal),
                    "scope": "descriptive_mean_past_beta_not_a_pricing_test",
                }
            )
    return records, factor


def summarize_simulations(directory: str | Path | None) -> dict[str, Any]:
    """Summarize checkpoints; failed and unattempted repetitions stay explicit.

    Continuous metrics condition on finite successful estimates. Binary rates
    use only recorded binary outcomes, with Wilson intervals and an explicit
    finite-outcome denominator. Failure rates never disappear from the table.
    """
    root = Path(directory).resolve() if directory is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"Simulation directory does not exist: {root}")
    manifest = _json(root / "mc_manifest.json") if root else {}
    summary = _json(root / "mc_summary.json") if root else {}
    paths = sorted(root.glob("S*/replicate_*.json")) if root else []
    if root and not paths and not manifest and not summary:
        raise ValueError(f"No recognized Monte Carlo evidence in {root}")
    plan = manifest.get("plan", {})
    planned_scenarios = set(plan.get("scenarios", []))
    attempts: dict[str, list[dict[str, Any]]] = {}
    failures, metrics = [], []
    seen = set()
    for path in paths:
        record = _json(path)
        scenario, replica = record.get("scenario"), record.get("replicate")
        if scenario not in SCENARIOS or not isinstance(replica, int) or replica < 0:
            raise ValueError(f"Invalid scenario or replicate identifier in {path}")
        identity = (scenario, replica)
        if identity in seen:
            raise ValueError(f"Duplicate Monte Carlo identity: {identity}")
        seen.add(identity)
        attempts.setdefault(scenario, []).append(record)
        if record.get("status") != "ok":
            failures.append(
                {
                    "scenario": scenario,
                    "replicate": replica,
                    "status": record.get("status", "missing_status"),
                    "error": record.get("error", ""),
                    "source_file": str(path.relative_to(root)),
                }
            )
        elif not isinstance(record.get("result"), dict):
            raise ValueError(f"Successful replicate requires a result object: {path}")
    rows = []
    for scenario, description in SCENARIOS.items():
        records = attempts.get(scenario, [])
        stored = summary.get("by_scenario", {}).get(scenario, {}) if not records else {}
        n_attempted = len(records) if records else stored.get("n_total", 0)
        n_failed = (
            sum(r.get("status") != "ok" for r in records) if records else stored.get("n_failed", 0)
        )
        n_planned = plan.get("n_replicates") if scenario in planned_scenarios else None
        row: dict[str, Any] = {
            "scenario": scenario,
            "description": description,
            "projection_error": None,
            "projection_error_mcse": None,
            "projection_n": 0,
            "oracle_future_retention": None,
            "n_planned": n_planned,
            "n_attempted": n_attempted,
            "n_failed": n_failed,
            "n_successful": n_attempted - n_failed,
            "n_not_attempted": max(0, n_planned - n_attempted) if n_planned is not None else None,
            "pipeline": manifest.get("pipeline", "unavailable"),
            "status": "not_executed"
            if not n_attempted
            else "all_replicates_failed"
            if n_failed == n_attempted
            else "partial_failures"
            if n_failed
            else "executed_diagnostics",
        }
        successful = [r["result"] for r in records if r.get("status") == "ok"]
        scalar_keys = set(stored.get("conditional_successful_rep_metrics", {}))
        scalar_keys.update(k for r in successful for k, v in r.items() if _finite(v) is not None)
        for key in sorted(scalar_keys):
            values = [v for r in successful if (v := _finite(r.get(key))) is not None]
            previous = stored.get("conditional_successful_rep_metrics", {}).get(key, {})
            count = len(values) if records else previous.get("n_finite", 0)
            mean = float(np.mean(values)) if values else previous.get("mean")
            mcse = (
                float(np.std(values, ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else (previous.get("mcse_mean") if not records else None)
            )
            metrics.append(
                {
                    "scenario": scenario,
                    "metric": key,
                    "mean": mean,
                    "mcse_mean": mcse,
                    "n_finite": count,
                    "n_attempted": n_attempted,
                    "n_failed": n_failed,
                    "scope": "conditional_on_successful_finite_replicates",
                }
            )
            if key == "measured_propagation_subspace_error":
                row.update(projection_error=mean, projection_error_mcse=mcse, projection_n=count)
            if key == "true_fixed_basis_future_retained":
                row["oracle_future_retention"] = mean
        for label, field in (
            ("size_conditional", "zero_channel_rejection_conditional"),
            ("coverage", "risk_price_interval_coverage"),
            ("power", "noninferiority_power"),
        ):
            outcomes = []
            for result in successful:
                value = result.get(field)
                if value is not None and not (
                    isinstance(value, (bool, np.bool_)) or _finite(value) in (0, 1)
                ):
                    raise ValueError(f"Binary calibration outcome required for {field}")
                if value is not None:
                    outcomes.append(int(value))
            row[label] = row[label + "_lower"] = row[label + "_upper"] = None
            row[label + "_n"] = len(outcomes)
            if outcomes:
                rate = monte_carlo_rate(sum(outcomes), len(outcomes))
                row.update(
                    {
                        label: rate["rate"],
                        label + "_lower": rate["wilson_lower"],
                        label + "_upper": rate["wilson_upper"],
                    }
                )
            row[label + "_status"] = (
                "conditional_uncalibrated"
                if outcomes and label == "size_conditional"
                else (
                    "recorded_binary_diagnostic" if outcomes else "missing_truth_target_or_outcome"
                )
            )
        rows.append(row)
    return {
        "root": root,
        "manifest": manifest,
        "summary": summary,
        "table": pd.DataFrame(rows),
        "metrics": pd.DataFrame(
            metrics,
            columns=[
                "scenario",
                "metric",
                "mean",
                "mcse_mean",
                "n_finite",
                "n_attempted",
                "n_failed",
                "scope",
            ],
        ),
        "failures": pd.DataFrame(
            failures, columns=["scenario", "replicate", "status", "error", "source_file"]
        ),
        "checkpoint_files": paths,
    }


def data_table(snapshot: Mapping[str, Any], simulations: Mapping[str, Any]) -> pd.DataFrame:
    """Implement the `data_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :param simulations: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    records = []
    manifest = snapshot["input_manifest"]
    for key, value in manifest.get("sources", {}).items():
        records.append(
            {
                "component": key,
                "frequency": "daily" if "daily" in key else "monthly",
                "start": str(value["selected_start"])[:10] if value.get("selected_start") else None,
                "end": str(value["selected_end"])[:10] if value.get("selected_end") else None,
                "observations": value.get("rows"),
                "series": len(value["columns"]) if "columns" in value else None,
                "missing_cells": value.get("missing_cells"),
                "status": "saved_source_snapshot",
            }
        )
    if not records and manifest.get("evidence", "").startswith("synthetic"):
        config = manifest.get("configuration", {})
        records.append(
            {
                "component": "linked synthetic A/B world",
                "frequency": "monthly",
                "observations": config.get("n_months"),
                "series": config.get("n_assets"),
                "status": "synthetic_no_market_evidence",
            }
        )
    if not records:
        records.append({"component": "Input data audit", "status": "missing_source_coverage"})
    splits, summary = snapshot["config"].get("splits", {}), snapshot["summary"]
    for name, prefix, count in (
        ("Train", "train", "effective_train_months"),
        ("Validation", "validation", "effective_validation_months"),
        ("Final Test", "test", "test_months_accessed"),
    ):
        accessed = summary.get(count)
        not_accessed = prefix == "test" and summary.get("phase") == "validation"
        records.append(
            {
                "component": name,
                "frequency": "monthly",
                "start": splits.get(prefix + "_start"),
                "end": splits.get(prefix + "_end"),
                "observations": None if not_accessed else accessed,
                "planned_calendar_months": _month_count(
                    splits.get(prefix + "_start"), splits.get(prefix + "_end")
                ),
                "test_months_accessed": accessed if prefix == "test" else None,
                "status": "not_accessed"
                if not_accessed
                else "effective_estimator_months"
                if accessed is not None
                else "missing",
            }
        )
    simulation_config = simulations["manifest"].get("configuration", {})
    if simulation_config:
        records.append(
            {
                "component": "Monte Carlo world per repetition",
                "frequency": "monthly",
                "observations": simulation_config.get("n_months"),
                "series": simulation_config.get("n_assets"),
                "status": "synthetic_no_market_evidence",
            }
        )
    return pd.DataFrame(records)


def competition_table(snapshot: Mapping[str, Any]) -> pd.DataFrame:
    """Implement the `competition_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    comparison = snapshot["comparison"]
    available = set(comparison["model"]) if "model" in comparison else set()
    rows = []
    for literature, objective, restriction, models in COMPETITORS:
        executed = [m for m in models if m in available]
        status = "methodological_reference" if not models else "not_executed"
        if executed:
            status = (
                "descriptive_DY_only" if executed == ["FF5_MOM_DY_CHANGE"] else "saved_comparator"
            )
        rows.append(
            {
                "literature": literature,
                "objective": objective,
                "comparison_rule": restriction,
                "status": status,
                "executed_model": ";".join(executed),
            }
        )
    return pd.DataFrame(rows)


def pricing_table(snapshot: Mapping[str, Any]) -> pd.DataFrame:
    """Implement the `pricing_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    canonical = snapshot.get("canonical_pairs", pd.DataFrame())
    if len(canonical):
        rows = []
        for _, pair in canonical.iterrows():
            if pair.get("comparison_id") != "core_pricing":
                continue
            for side in ("left", "right"):
                rows.append(
                    dict(
                        model=pair[side + "_model"],
                        description=pair[side + "_model"],
                        pricing_loss_bps_month=pair[side + "_loss_bps_month"],
                        pricing_months=pair.n_months,
                        sample_id=pair.sample_id,
                        comparison_id=pair.comparison_id,
                        status="conditional_uncalibrated",
                    )
                )
        return pd.DataFrame(rows).drop_duplicates(["model", "sample_id"])
    comparison, payload = snapshot["comparison"], snapshot["payload"]
    by_model = (
        comparison.set_index("model").to_dict(orient="index") if "model" in comparison else {}
    )
    gains = _frame(payload, "pricing")
    if not gains.empty and {"model", "metric"}.issubset(gains):
        if gains.duplicated(["model", "metric"]).any():
            raise ValueError("Pricing payload requires one row per model and metric")
        by_gain = {(r["model"], r["metric"]): r for r in gains.to_dict(orient="records")}
    else:
        by_gain = {}
    models = {**MODEL_NAMES, **{m: m for m in by_model if m not in MODEL_NAMES}}
    rows = []
    for model, name in models.items():
        saved = by_model.get(model, {})
        row = {
            "model": model,
            "description": name,
            "pricing_loss_bps_month": _finite(saved.get("matched_pricing_loss_bps_month")),
            "euler_distance": _finite(saved.get("matched_euler_distance")),
            "pricing_months": saved.get("matched_pricing_months"),
            "euler_months": saved.get("matched_euler_months"),
            "status": "executed_conditional_uncalibrated" if saved else "not_executed",
        }
        for prefix, metric in (
            ("pricing_gain_bps_month", "pricing_rmse_increment"),
            ("euler_gain", "euler_increment"),
        ):
            gain = by_gain.get((model, metric), {})
            row[prefix] = _finite(gain.get("estimate"))
            row[prefix + "_lower"] = _finite(gain.get("lower"))
            row[prefix + "_upper"] = _finite(gain.get("upper"))
        if saved and row["pricing_loss_bps_month"] is None:
            row["status"] = "no_common_legal_pricing_sample"
        rows.append(row)
    return pd.DataFrame(rows)


def risk_price_table(snapshot: Mapping[str, Any]) -> pd.DataFrame:
    """Implement the `risk_price_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    inference, diagnostics = snapshot["inference"], snapshot["diagnostics"]
    joint = inference.get("new_price_joint", {})
    common = {
        "beta_min_singular_median": _median(diagnostics, "beta_min_singular"),
        "beta_condition_median": _median(diagnostics, "beta_condition"),
        "valid_months": snapshot["valid_price_months"],
    }
    rows = [
        {
            "specification": "Past-beta FMB: joint OP prices",
            "factor": "joint",
            "joint_p_unadjusted": _finite(joint.get("p_value")),
            **common,
            "status": joint.get("status", "missing_insufficient_legal_months")
            + "; generated_chain_uncalibrated",
        }
    ]
    for record in snapshot["payload"].get("risk_prices", []):
        if str(record.get("factor", "")).startswith("OP"):
            rows.append(
                {
                    "specification": "Past-beta FMB",
                    "factor": record["factor"],
                    "estimate": _finite(record.get("estimate")),
                    "lower": _finite(record.get("lower")),
                    "upper": _finite(record.get("upper")),
                    **common,
                    "status": record.get("scope", "conditional_HAC_uncalibrated"),
                }
            )
    for name in (
        "FMB without zero-beta intercept",
        "Strict donor-parameter freeze",
        "Three-pass sensitivity",
        "Weak-identification calibration",
        "Donor/test group swap",
    ):
        rows.append({"specification": name, "status": "not_executed"})
    columns = [
        "specification",
        "factor",
        "joint_p_unadjusted",
        "estimate",
        "lower",
        "upper",
        "beta_min_singular_median",
        "beta_condition_median",
        "valid_months",
        "status",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def omission_table(snapshot: Mapping[str, Any]) -> pd.DataFrame:
    """Implement the `omission_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param snapshot: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    canonical = snapshot.get("canonical_h3", pd.DataFrame())
    if len(canonical):
        return pd.DataFrame(
            [
                dict(
                    restriction="Retained minus complete news",
                    unit="bps/month",
                    estimate=row.delta_op_all_bps_month,
                    lower=row.lower_one_sided_bps_month,
                    upper=row.upper_one_sided_bps_month,
                    tolerance=row.margin_bps_month,
                    status=row.formal_decision,
                    scope=row.inference_scope,
                )
                for _, row in canonical.iterrows()
            ]
        )
    inference, config, payload = snapshot["inference"], snapshot["config"], snapshot["payload"]
    rows = []
    for model in ("FF5_MOM_ALLNEWS", "FF5_MOM_OP_COMP", "RIDGE_RETURN_SDF"):
        saved = inference.get("retained_vs_" + model, {})
        passed = saved.get("noninferior")
        rows.append(
            {
                "restriction": "Retained minus " + MODEL_NAMES[model],
                "unit": "bps/month",
                "estimate": _scaled(saved.get("difference_monthly_decimal"), 10000),
                "upper": _scaled(saved.get("upper_one_sided"), 10000),
                "tolerance": _scaled(saved.get("tolerance_monthly_decimal"), 10000),
                "status": "missing"
                if passed is None
                else "conditional_pass_uncalibrated"
                if passed
                else "conditional_bound_exceeds_tolerance",
                "scope": saved.get("scope", "not_executed"),
            }
        )
    rows.append(
        {
            "restriction": "Retained minus full-news Euler distance",
            "unit": "Euler distance",
            "status": "missing_paired_euler_noninferiority_inference",
        }
    )
    equivalence = inference.get("complement_simultaneous", {})
    complements = {r["direction"]: r for r in payload.get("complement", [])}
    directions = list(equivalence.get("planned_directions", complements))
    if not directions:
        rows.append(
            {
                "restriction": "Frozen-complement alpha",
                "unit": "bps/month",
                "status": "missing_complement_evidence",
            }
        )
    for direction in directions:
        saved = complements.get(direction, {})
        rows.append(
            {
                "restriction": direction + " mimicking-return alpha",
                "unit": "bps/month",
                "estimate": _finite(saved.get("alpha_bps")),
                "lower": _finite(saved.get("lower")),
                "upper": _finite(saved.get("upper")),
                "tolerance": config.get("inference", {}).get("alpha_equivalence_bps"),
                "status": "conditional_simultaneous_uncalibrated"
                if saved
                else "unavailable_direction",
                "scope": equivalence.get("risk_budget_status", "risk_budget_unavailable"),
            }
        )
    for record in payload.get("stability", []):
        if record.get("metric") == "functional_loss":
            rows.append(
                {
                    "restriction": record.get("method", "unspecified") + " functional RMS loss",
                    "unit": "relative RMS",
                    "estimate": _finite(record.get("value")),
                    "tolerance": config.get("directions", {}).get("functional_tolerance"),
                    "status": "descriptive_functional_diagnostic",
                }
            )
    for restriction in (
        "Unit and regularization synchronization",
        "Alternative rolling windows",
        "Donor/test separation and swap",
    ):
        rows.append({"restriction": restriction, "status": "missing_sensitivity_run"})
    return pd.DataFrame(rows).reindex(
        columns=[
            "restriction",
            "unit",
            "estimate",
            "lower",
            "upper",
            "tolerance",
            "status",
            "scope",
        ]
    )


def _scaled(value: Any, scale: float) -> float | None:
    """Implement the `_scaled` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :param scale: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    number = _finite(value)
    return None if number is None else number * scale


def _tex(value: Any) -> str:
    """Implement the `_tex` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return r"\textemdash"
    if isinstance(value, (int, float, np.number)):
        return f"{value:.4g}"
    escapes = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(escapes.get(char, char) for char in str(value))


def _interval(row: Mapping[str, Any], estimate: str, lower: str, upper: str) -> str:
    """Implement the `_interval` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param row: Input argument used by this operation.
    :param estimate: Input argument used by this operation.
    :param lower: Input argument used by this operation.
    :param upper: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    value = _finite(row.get(estimate))
    if value is None:
        return r"\textemdash"
    result = _tex(value)
    lo, hi = _finite(row.get(lower)), _finite(row.get(upper))
    return result + (f" [{_tex(lo)}, {_tex(hi)}]" if lo is not None and hi is not None else "")


def _status_tex(value: Any) -> str:
    """Implement the `_status_tex` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return _tex(value.replace("_", " ") if isinstance(value, str) else value)


def _table_tex(
    caption: str,
    label: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    specification: str,
    note: str,
) -> str:
    """Implement the `_table_tex` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param caption: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :param headers: Input argument used by this operation.
    :param rows: Input argument used by this operation.
    :param specification: Input argument used by this operation.
    :param note: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return (
        "\\begin{table}[!htbp]\\centering\n"
        f"\\caption{{{_tex(caption)}}}\\label{{tab:{label}}}\n"
        "\\begin{threeparttable}\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        f"\\begin{{tabularx}}{{\\linewidth}}{{@{{}}{specification}@{{}}}}\n"
        "\\toprule\n"
        + " & ".join(headers)
        + r" \\"
        + "\n\\midrule\n"
        + body
        + "\n\\bottomrule\n\\end{tabularx}\n"
        "\\begin{tablenotes}[flushleft]\\footnotesize\n"
        f"\\item {_tex(note)}\n"
        "\\end{tablenotes}\\end{threeparttable}\n\\end{table}\n"
    )


def table_latex(name: str, frame: pd.DataFrame, scope: str) -> str:
    """Complete booktabs/threeparttable environments with manuscript labels."""
    records = frame.to_dict(orient="records")
    missing = " Em dashes are missing estimates, not zeros."
    if name == "table1_data":
        return _table_tex(
            "Saved data and effective experimental coverage",
            "data",
            ["Component", "Start", "End", "Obs.", "Series", "Status"],
            [
                [
                    _tex(r.get("component")),
                    _tex(r.get("start")),
                    _tex(r.get("end")),
                    _tex(r.get("observations")),
                    _tex(r.get("series")),
                    _status_tex(r.get("status")),
                ]
                for r in records
            ],
            "p{.24\\linewidth}llrrL",
            scope
            + missing
            + " Source observations retain their daily/monthly frequency in the CSV. Effective months differ from planned calendar months after estimator warm-up. A Final Test marked not accessed supplies no empirical test estimate. Public snapshots can be historically revised; synthetic observations are not market evidence.",
        )
    if name == "table2_competition":
        return _table_tex(
            "Closest methodological comparisons and executed scope",
            "competition",
            ["Literature", "Established objective", "Comparison rule", "Execution"],
            [
                [
                    _tex(r["literature"]),
                    _tex(r["objective"]),
                    _tex(r["comparison_rule"]),
                    _status_tex(r["status"]),
                ]
                for r in records
            ],
            "p{.20\\linewidth}LLp{.15\\linewidth}",
            scope
            + " This table states comparison requirements, not benchmark victories. A donor-return ridge SDF is distinct from faithful native-signal KNS; DY connectedness change is distinct from DNI and Dynamic Network Risk. Saved comparator means the current run contains that method, without certifying the original authors' implementation.",
        )
    if name == "table4_pricing":
        return _table_tex(
            "Pricing comparisons on a common held-out asset menu",
            "pricing",
            ["Model", r"$L_P$", r"$I_P$ [CI]", r"$D_H$", r"$\Delta D_H$ [CI]", "Common T"],
            [
                [
                    _tex(r["description"]),
                    _tex(r.get("pricing_loss_bps_month")),
                    _interval(
                        r,
                        "pricing_gain_bps_month",
                        "pricing_gain_bps_month_lower",
                        "pricing_gain_bps_month_upper",
                    ),
                    _tex(r.get("euler_distance")),
                    _interval(r, "euler_gain", "euler_gain_lower", "euler_gain_upper"),
                    _tex(r.get("pricing_months")),
                ]
                for r in records
            ],
            "p{.31\\linewidth}rLrLr",
            scope
            + missing
            + " LP is the cross-sectional RMS of time-averaged held-out residuals in bps/month, not realized-return forecast RMSE. IP is FF5+MOM minus comparator LP on identical legal months/assets. DH uses the fixed past-only instrumented-payoff metric; its common-month count is separate in CSV. Saved paired pricing intervals condition on predictions and exclude upstream training/selection uncertainty. No interval is inferred when only an Euler point estimate was saved. Unexecuted faithful benchmarks remain blank; model status is retained in CSV.",
        )
    if name == "table5_riskprices":
        return _table_tex(
            "Risk prices and descriptive exposure diagnostics",
            "riskprices",
            [
                "Specification / factor",
                "Joint p",
                "Price [CI]",
                r"Median $\sigma_{\min}$",
                "Median cond.",
                "Valid T",
            ],
            [
                [
                    _tex(
                        r["specification"]
                        + (" / " + str(r["factor"]) if pd.notna(r.get("factor")) else "")
                    ),
                    _tex(r.get("joint_p_unadjusted")),
                    _interval(r, "estimate", "lower", "upper"),
                    _tex(r.get("beta_min_singular_median")),
                    _tex(r.get("beta_condition_median")),
                    _tex(r.get("valid_months")),
                ]
                for r in records
            ],
            "p{.32\\linewidth}rLrrr",
            scope
            + missing
            + " Prices use declared factor units/month; factors are scaled using Train standard deviations. Joint p is unadjusted and conditional. Intervals are conditional HAC, not calibrated full-generated-chain coverage. Exposure singular values/condition numbers are medians across eligible monthly beta estimates; CSV retains their aggregation labels and status. Only saved OP prices are shown; raw factor-price records are exported separately. If dimension selection failed, the run's diagnostic dimension does not establish sufficient compression.",
        )
    return _table_tex(
        "Omission tolerances and available conditional diagnostics",
        "omission",
        ["Restriction / sensitivity", "Estimate", "Upper / interval", "Tolerance", "Status"],
        [
            [
                _tex(r["restriction"]),
                _tex(r.get("estimate")),
                (
                    f"[{_tex(r.get('lower'))}, {_tex(r.get('upper'))}]"
                    if _finite(r.get("lower")) is not None
                    else _tex(r.get("upper"))
                ),
                _tex(r.get("tolerance")),
                _status_tex(r.get("status")),
            ]
            for r in records
        ],
        "p{.31\\linewidth}rLrL",
        scope
        + missing
        + " Pricing differences are retained minus comparator loss in bps/month. Their saved upper bounds and decisions are conditional on predictions. Complement alpha intervals are conditional simultaneous intervals for the finite planned directions, in bps/month; risk-budget failures and unavailable directions remain explicit in CSV. Conditional passes are not calibrated omission or equivalence conclusions. Functional RMS ratios are descriptive. No unexecuted robustness run is populated from another specification.",
    )


def _simulation_visuals(simulations: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Implement the `_simulation_visuals` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param simulations: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rows = []
    for record in simulations["table"].to_dict(orient="records"):
        for field, metric in (
            ("projection_error", "subspace_error"),
            ("size_conditional", "size"),
            ("coverage", "coverage"),
            ("power", "power"),
        ):
            value = _finite(record.get(field))
            if value is None:
                continue
            row = {
                "dgp": record["scenario"],
                "metric": metric,
                "value": value,
                "method": "measured propagation"
                if field == "projection_error"
                else "saved conditional diagnostic",
                "n_attempted": record["n_attempted"],
                "n_failed": record["n_failed"],
            }
            if field != "projection_error":
                row.update(lower=record.get(field + "_lower"), upper=record.get(field + "_upper"))
            rows.append(row)
    return rows


def export_results(
    *,
    results: str | Path | None = None,
    simulation: str | Path | None = None,
    output: str | Path = "artifacts/P_Validation/publication",
    include_figures: bool = True,
) -> dict[str, Any]:
    """Write six CSV/LaTeX tables, plot data, figures, and their path manifest."""
    if results is None and simulation is None:
        raise ValueError("Supply at least one saved --results or --simulation directory")
    destination = Path(output).resolve()
    for source in (results, simulation):
        if source is not None and Path(source).resolve() == destination:
            raise ValueError("Export output must differ from source evidence directory")
    with output_lock(destination):
        return _export_results_unlocked(
            results=results,
            simulation=simulation,
            output=destination,
            include_figures=include_figures,
        )


def _export_results_unlocked(
    *,
    results: str | Path | None,
    simulation: str | Path | None,
    output: str | Path,
    include_figures: bool,
) -> dict[str, Any]:
    """Implement the `_export_results_unlocked` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param simulation: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param include_figures: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    destination = Path(output).resolve()
    existing_manifest = destination / "export_manifest.json"
    if existing_manifest.is_file():
        saved = json.loads(existing_manifest.read_text(encoding="utf-8"))
        existing_outputs = [destination / item["path"] for item in saved.get("outputs", [])]
        if existing_outputs and all(path.is_file() for path in existing_outputs):
            return {
                "output": str(destination),
                "tables": len(saved.get("table_rows", {})),
                "figures": 6 if include_figures else 0,
                "simulation_attempted": 0,
                "simulation_failed": 0,
                "evidence_scope": saved.get("evidence_scope"),
            }
    snapshot, simulations = load_results(results), summarize_simulations(simulation)
    tables = {
        "table1_data": data_table(snapshot, simulations),
        "table2_competition": competition_table(snapshot),
        "table4_pricing": pricing_table(snapshot),
        "table5_riskprices": risk_price_table(snapshot),
        "table6_omission": omission_table(snapshot),
    }
    payload = normalize_visual_payload(snapshot["payload"])
    if simulation is not None:
        payload["simulations"] = _simulation_visuals(simulations)
        payload.setdefault("metadata", {})["simulation_evidence"] = (
            "synthetic_A_B; calibration not inferred"
        )
        if results is None:
            payload["metadata"].update(
                evidence_kind="synthetic_A_B",
                stage="Monte Carlo diagnostics",
                claim_scope="Measured propagation recovery; missing coverage/power targets remain blank",
            )
    table_dir, data_dir = destination / "tables", destination / "data"
    for directory in (table_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    scope = (
        _evidence_scope(snapshot) if results is not None else "No empirical pipeline run supplied."
    )
    for name, frame in tables.items():
        csv_path, tex_path = table_dir / f"{name}.csv", table_dir / f"{name}.tex"
        frame.to_csv(csv_path, index=False, na_rep="", float_format="%.12g")
        tex_path.write_text(table_latex(name, frame, scope), encoding="utf-8")
        outputs.extend([csv_path, tex_path])
    empty_columns = {
        "spectra": ["object", "rank", "share"],
        "retention": ["k", "retention"],
        "stability": ["period", "metric", "value"],
        "simulations": ["dgp", "metric", "value"],
        "asset_pricing": ["asset", "beta", "mean_return_bps"],
        "risk_prices": ["factor", "estimate", "lower", "upper"],
        "pricing": ["model", "metric", "estimate"],
        "complement": ["direction", "alpha_bps", "lower", "upper"],
        "mechanisms": ["mechanism", "estimate"],
        "horizons": ["horizon", "kappa", "pricing_increment_bps"],
    }
    for key in PAYLOAD_KEYS:
        frame = _frame(payload, key)
        if frame.empty:
            frame = frame.reindex(columns=empty_columns[key])
        path = data_dir / f"{key}.csv"
        frame.to_csv(path, index=False, na_rep="", float_format="%.12g")
        outputs.append(path)
    for name in ("metrics", "failures"):
        path = data_dir / f"monte_carlo_{name}.csv"
        simulations[name].to_csv(path, index=False, na_rep="", float_format="%.12g")
        outputs.append(path)
    selection = pd.DataFrame(snapshot["summary"].get("selection", []))
    if selection.empty:
        selection = selection.reindex(
            columns=[
                "k",
                "sensitivity_loss",
                "sensitivity_upper_conditional",
                "functional_rms_relative",
                "passes_provisional_validation",
            ]
        )
    selection_path = data_dir / "dimension_selection.csv"
    selection.to_csv(selection_path, index=False, na_rep="", float_format="%.12g")
    outputs.append(selection_path)
    payload_path = data_dir / "visual_payload.json"
    write_json(payload_path, payload)
    outputs.append(payload_path)
    if include_figures:
        outputs.extend(render_figures(payload, destination / "figures"))
        outputs.append(destination / "figures" / "figure_manifest.json")
    sources = []
    if snapshot["root"] is not None:
        root = snapshot["root"]
        sources.extend(
            root / name
            for name in (
                "summary.json",
                "configuration.json",
                "input_manifest.json",
                "conditional_inference.json",
                "model_comparison.csv",
                "visual_payload.json",
                "visuals_payload.json",
                "visual_metadata.json",
            )
        )
        sources.extend(root / f"{key}.csv" for key in PAYLOAD_KEYS)
        sources.extend(
            root / "pricing" / "FF5_MOM_OP" / f"{key}.csv"
            for key in (
                "fmb_lambdas",
                "diagnostics",
                "beta_history",
                "predictions",
                "pricing_errors",
            )
        )
    if simulations["root"] is not None:
        sources.extend(
            simulations["root"] / name for name in ("mc_manifest.json", "mc_summary.json")
        )
        sources.extend(simulations["checkpoint_files"])
    manifest = {
        "evidence_scope": scope,
        "missing_numeric_policy": "empty CSV cell; LaTeX em dash; blank figure panel; never zero imputation",
        "inference_policy": "saved conditional inference only; no generated-chain calibration inferred",
        "simulation_policy": "continuous summaries conditional on finite success; failures and attempted/planned counts explicit",
        "table_rows": {name: len(frame) for name, frame in tables.items()},
        "sources": [{"path": str(path)} for path in sources if path.exists()],
        "outputs": [{"path": str(path.relative_to(destination))} for path in outputs],
    }
    write_json(destination / "export_manifest.json", manifest)
    return {
        "output": str(destination),
        "tables": len(tables),
        "figures": 6 if include_figures else 0,
        "simulation_attempted": int(simulations["table"]["n_attempted"].sum()),
        "simulation_failed": int(simulations["table"]["n_failed"].sum()),
        "evidence_scope": scope,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="One saved pipeline result directory")
    parser.add_argument("--simulation", type=Path, help="Saved Monte Carlo checkpoint directory")
    parser.add_argument("--output", type=Path, default=Path("artifacts/P_Validation/publication"))
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Extract tables and plot data without rendering figures",
    )
    args = parser.parse_args(argv)
    if args.results is None and args.simulation is None:
        parser.error("supply --results, --simulation, or both")
    try:
        result = export_results(
            results=args.results,
            simulation=args.simulation,
            output=args.output,
            include_figures=not args.tables_only,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
