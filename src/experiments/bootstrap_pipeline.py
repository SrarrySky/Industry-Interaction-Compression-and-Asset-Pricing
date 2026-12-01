"""Usable registered-pipeline bootstrap and complete synthetic experiment callbacks.

Public resampling is restricted to Train/Validation and is explicitly model
dependent. The callback rebuilds every estimator stage from jointly generated
bottom-level observations; it never recycles fixed operator factors or SDFs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from ..core.runtime import (
    output_lock,
    retain_pipeline_artifacts,
    run_budget,
    validate_resources,
    write_json,
)
from ..datasets.data import compound_daily_returns
from .inference import (
    FULL_PIPELINE_STAGES,
    BootstrapProtocol,
    DailyMonthlyBundle,
    fit_joint_innovation_sampler,
    full_pipeline_bootstrap,
)

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
MONTHLY_COMPLETION_RIDGE = 0.01


def _months(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Implement the `_months` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    result = frame.copy()
    if isinstance(result.index, pd.DatetimeIndex):
        result.index = result.index.to_period("M")
    elif isinstance(result.index, pd.PeriodIndex):
        result.index = result.index.asfreq("M")
    else:
        raise TypeError("Monthly inputs require DatetimeIndex or PeriodIndex")
    if result.index.has_duplicates:
        raise ValueError("More than one observation per monthly label")
    return result.sort_index().astype(float)


def _data_manifest_hash(value: Mapping[str, Any]) -> str:
    """Implement the `_data_manifest_hash` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _frame_fingerprint(frame: pd.DataFrame | pd.Series) -> str:
    """Implement the `_frame_fingerprint` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    if isinstance(frame, pd.DataFrame):
        digest.update(str(list(frame.columns)).encode())
    return digest.hexdigest()


def _single_worker_resources(resources: Mapping[str, Any]) -> dict[str, Any]:
    """Build per-replicate controls without requiring optional resource limits."""
    result = dict(resources)
    configured_workers = resources.get("workers", 1)
    result["workers"] = 1
    memory_limit = resources.get("memory_limit_gib")
    if memory_limit is not None:
        result["memory_limit_gib"] = memory_limit / configured_workers
    return result


def _bootstrap_worker_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the full-estimator configuration used inside each outer replica.

    The empirical random-subspace pricing distribution and additional test-
    asset-family panels are separate descriptive/robustness experiments that
    are already run on the observed sample.  Neither supplies an outer-
    bootstrap endpoint.  Repeating their auxiliary pricing fits inside every
    one of 500 outer replicas creates accidental nested experiments without
    changing any checkpointed bootstrap metric.  Keep the registered RANDOM
    comparator and the primary test-asset menu in every replica.
    """
    worker = copy.deepcopy(dict(config))
    worker["resources"] = _single_worker_resources(config["resources"])
    worker["resources"]["artifact_mode"] = "metrics_only"
    worker.setdefault("directions", {})["random_pricing_repetitions"] = 0
    worker.setdefault("pricing_assets", {})["additional_families"] = []
    return worker


def _complete_monthly_returns_for_sampler(
    frame: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    ridge: float = MONTHLY_COMPLETION_RIDGE,
    factor_columns=FACTOR_COLUMNS,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Complete only the sampler-fitting copy and preserve the observed mask.

    Missing log gross returns are replaced by their ridge conditional mean on
    the same six baseline factors. Observed returns are never changed, and the
    returned mask is reapplied to every generated pipeline data set.
    """
    values = frame.to_numpy(dtype=float)
    observed = np.isfinite(values)
    audit = {
        "method": "fixed_mask_factor_conditional_mean_log_gross",
        "ridge": ridge,
        "rows": len(frame),
        "columns": frame.shape[1],
        "missing_cells": int((~observed).sum()),
        "columns_with_missing": int((~observed).any(axis=0).sum()),
    }
    if observed.all():
        return frame.copy(), observed, audit
    if ridge <= 0:
        raise ValueError("Monthly missingness completion ridge must be positive")
    if np.any(values[observed] <= -1):
        raise ValueError("Observed monthly simple returns must exceed -100%")
    factor_values = factors[list(factor_columns)].to_numpy(dtype=float)
    if not np.isfinite(factor_values).all():
        raise ValueError("Baseline factors must be finite for monthly missingness completion")
    scale = factor_values.std(axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (factor_values - factor_values.mean(axis=0)) / scale
    design = np.column_stack([np.ones(len(frame)), standardized])
    penalty = np.diag(np.r_[0.0, np.repeat(ridge * len(frame), design.shape[1] - 1)])
    completed = values.copy()
    for column in range(values.shape[1]):
        available = observed[:, column]
        if available.sum() < design.shape[1] + 2:
            raise ValueError(
                f"Too few observed months to complete sampler series {frame.columns[column]}"
            )
        response = np.log1p(values[available, column])
        x = design[available]
        coefficient = np.linalg.solve(x.T @ x + penalty, x.T @ response)
        missing = ~available
        completed[missing, column] = np.expm1(design[missing] @ coefficient)
    if not np.isfinite(completed).all() or np.any(completed <= -1):
        raise ValueError("Monthly conditional-mean completion produced invalid returns")
    return pd.DataFrame(completed, index=frame.index, columns=frame.columns), observed, audit


def _complete_factors_for_sampler(
    factors: pd.DataFrame,
    factor_columns: list[str],
    *,
    ridge: float = MONTHLY_COMPLETION_RIDGE,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Complete only the bootstrap-fitting factor copy and retain its legal mask."""
    frame = factors[factor_columns].copy()
    values = frame.to_numpy(float)
    observed = np.isfinite(values)
    completed = values.copy()
    for target in range(values.shape[1]):
        missing = ~observed[:, target]
        if not missing.any():
            continue
        predictors = [column for column in range(values.shape[1]) if column != target]
        predictor_values = values[:, predictors]
        predictor_ok = np.isfinite(predictor_values).all(axis=1)
        fit = observed[:, target] & predictor_ok
        if fit.sum() < len(predictors) + 2 or not predictor_ok[missing].all():
            raise ValueError(
                f"Insufficient legal cofactor observations to complete {frame.columns[target]}"
            )
        centre = predictor_values[fit].mean(axis=0)
        scale = predictor_values[fit].std(axis=0, ddof=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        design = np.column_stack(
            [np.ones(len(frame)), (predictor_values - centre) / scale]
        )
        penalty = np.diag(np.r_[0.0, np.repeat(ridge * fit.sum(), len(predictors))])
        coefficient = np.linalg.solve(
            design[fit].T @ design[fit] + penalty,
            design[fit].T @ values[fit, target],
        )
        completed[missing, target] = design[missing] @ coefficient
    if not np.isfinite(completed).all():
        raise ValueError("Factor sampler completion did not produce a finite fitting panel")
    return (
        pd.DataFrame(completed, index=frame.index, columns=frame.columns),
        observed,
        {
            "method": "fixed_mask_cross_factor_ridge_mean",
            "ridge": ridge,
            "missing_cells": int((~observed).sum()),
            "missing_by_factor": {
                name: int(count)
                for name, count in zip(frame.columns, (~observed).sum(axis=0), strict=True)
                if count
            },
            "generated_mask_reapplied": True,
        },
    )


def extract_pipeline_metrics(
    directory: str | Path, runtime_artifacts: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Read saved estimator artifacts without rerunning or fabricating a result."""
    root = Path(directory)
    if runtime_artifacts is None:
        summary = json.loads((root / "summary.json").read_text())
        # Bootstrap workers may concurrently parse independent result files on
        # shared/container filesystems.  The pandas C parser has exhibited
        # native segfaults in this exact fan-out path; use the pure-Python
        # parser only for this small scalar extraction step while retaining
        # process-level parallelism for the numerical pipeline.
        comparison = pd.read_csv(root / "model_comparison.csv", engine="python")
        inference = json.loads((root / "conditional_inference.json").read_text())
        payload = json.loads((root / "visual_payload.json").read_text())
        audit_file = root / "pricing_audit" / "paired_losses.csv"
        audit = pd.read_csv(audit_file, engine="python") if audit_file.is_file() else None
    else:
        summary = runtime_artifacts["summary"]
        comparison = runtime_artifacts["model_comparison"]
        inference = runtime_artifacts["inference"]
        payload = runtime_artifacts["payload"]
        audit = runtime_artifacts["paired_losses"]
    result: dict[str, Any] = {
        "selected_k": summary["selected_k"],
        "fallback_k": summary.get("fallback_k"),
        "downstream_k": summary.get("downstream_k", summary["diagnostic_k"]),
        "dimension_decision": summary.get("dimension_decision", "legacy_diagnostic_dimension"),
        "diagnostic_k": summary["diagnostic_k"],
        "h1_status": summary["h1_status"],
        "effective_train_months": summary["effective_train_months"],
        "effective_validation_months": summary["effective_validation_months"],
        "test_months_accessed": summary["test_months_accessed"],
        "phase": summary["phase"],
        "reestimated_stages": summary["reestimated_stages"],
        "inference_status": summary["inference_status"],
        "pipeline_output_directory": str(root),
    }
    for _, row in comparison.iterrows():
        model = row["model"]
        for key in (
            "matched_pricing_loss_bps_month",
            "matched_euler_distance",
            "matched_pricing_months",
            "matched_euler_months",
        ):
            value = row.get(key)
            result[f"{model}__{key}"] = (
                float(value) if value is not None and pd.notna(value) else None
            )
    primary = "FF5_MOM_OP__matched_pricing_loss_bps_month"
    base = "FF5_MOM__matched_pricing_loss_bps_month"
    if result.get(primary) is not None and result.get(base) is not None:
        result["pricing_rmse_gain_bps_month"] = result[base] - result[primary]
    else:
        result["pricing_rmse_gain_bps_month"] = None
    if audit is not None:
        for _, row in audit.iterrows():
            stem = f"{row['comparison_id']}__{row['left_model']}__vs__{row['right_model']}"
            result[f"{stem}__delta_bps_month"] = row.get("delta_bps_month")
            result[f"{stem}__upper_one_sided_bps_month"] = row.get("upper_one_sided_bps_month")
            result[f"{stem}__lower_one_sided_bps_month"] = row.get("lower_one_sided_bps_month")
            result[f"{stem}__n_months"] = row.get("n_months")
            result[f"{stem}__decision_status"] = row.get("decision_status")
            result[f"{stem}__inference_scope"] = row.get("inference_scope")
        manifest_file = root / "pricing_audit" / "comparison_manifest.json"
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text())
            result["pricing_comparison_samples"] = {
                key: value.get("sample_id") for key, value in manifest.get("samples", {}).items()
            }
    joint = inference.get("new_price_joint", {})
    result["new_price_joint_p_conditional"] = joint.get("p_value")
    result["new_price_joint_status"] = joint.get("status", "unavailable_insufficient_legal_months")
    equivalence = inference.get("complement_simultaneous", {})
    result["complement_equivalence_pass"] = equivalence.get("all_equivalent_simultaneous")
    result["complement_equivalence_status"] = equivalence.get(
        "status", equivalence.get("scope", "unavailable")
    )
    result["complement_risk_budget_status"] = equivalence.get("risk_budget_status", "unavailable")
    result["complement_unavailable_directions"] = equivalence.get("unavailable_directions", [])
    for factor in payload.get("risk_prices", []):
        if str(factor["factor"]).startswith("OP"):
            name = factor["factor"]
            result[f"risk_price__{name}"] = factor["estimate"]
            result[f"risk_price_lower_conditional__{name}"] = factor["lower"]
            result[f"risk_price_upper_conditional__{name}"] = factor["upper"]
    for name, value in inference.items():
        if name.startswith("retained_vs_"):
            result[f"{name}__difference_bps_month"] = value["difference_monthly_decimal"] * 10000
            result[f"{name}__upper_bps_month"] = (
                value["upper_one_sided"] * 10000
                if value.get("upper_one_sided") is not None
                else None
            )
            result[f"{name}__noninferior_conditional"] = value["noninferior"]
    result["metric_units"] = (
        "pricing losses and risk-price effects explicitly labeled; bps/month where named"
    )
    return result


@dataclass
class RegisteredBootstrapPipeline:
    """Joint-data transport back into the exact parent estimator API."""

    dates: pd.DatetimeIndex
    months: pd.PeriodIndex
    industry_columns: list[str]
    donor_columns: list[str]
    size_columns: list[str]
    momentum_columns: list[str]
    risk_free: pd.Series
    config: dict[str, Any]
    root: Path
    source_manifest: dict[str, Any]
    has_explicit_donor: bool
    fixed_aggregation_weights: pd.DataFrame | None = None
    artifact_retention: str = "checkpoint"
    first_replicate: int = 0
    donor_observed_mask: np.ndarray | None = None
    size_observed_mask: np.ndarray | None = None
    momentum_observed_mask: np.ndarray | None = None
    missingness_audit: dict[str, Any] | None = None
    test_industry_columns: list[str] | None = None
    test_industry_observed_mask: np.ndarray | None = None
    separation_manifest: dict | None = None
    trading_calendar: pd.DatetimeIndex | None = None
    baseline_columns: list[str] | None = None
    factor_observed_mask: np.ndarray | None = None
    fixed_demand_weights: pd.DataFrame | None = None

    def __call__(self, generated: DailyMonthlyBundle, rng: np.random.Generator) -> dict[str, Any]:
        """Run one addressable replicate using the stored configuration.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param generated: Input argument used by this operation.
        :param rng: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return self._run(generated, rng)

    def run_replicate(self, generated, rng, replicate):
        """Implement the `run_replicate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param generated: Input argument used by this operation.
        :param rng: Input argument used by this operation.
        :param replicate: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return self._run(generated, rng, replicate)

    def _run(self, generated, rng, replicate=None):
        """Implement the `_run` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param generated: Input argument used by this operation.
        :param rng: Input argument used by this operation.
        :param replicate: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        from .pipeline import run_analysis

        pipeline_root = self.root / "replicate_pipelines"
        if replicate is None:
            # Preserve the standalone/local callback behaviour.
            token = f"{int(rng.integers(0, 2**63)):016x}"
            destination = pipeline_root / token
        else:
            # A random directory made every retry start from an empty pipeline
            # tree, defeating stage-level resume.  Address the tree by the
            # deterministic replicate number.  If an older run already has a
            # random directory with provenance, reuse that directory for
            # compatibility instead of discarding its artifacts.
            destination = pipeline_root / f"replicate_{replicate:05d}"
            if not destination.exists() and pipeline_root.is_dir():
                for candidate in pipeline_root.iterdir():
                    provenance_path = candidate / "replicate_provenance.json"
                    if not provenance_path.is_file():
                        continue
                    try:
                        saved = json.loads(provenance_path.read_text())
                    except (OSError, ValueError, TypeError):
                        continue
                    if saved.get("replicate") == replicate:
                        destination = candidate
                        break
        # The Bootstrap process pool is the outer parallelism boundary.  The
        # CLI's ``--workers`` value is also stored in the analysis config, but
        # using it again inside every replicate creates nested fan-out
        # (e.g. 24 processes x 24 pricing threads) and can starve or deadlock
        # the remote host without producing checkpoints.  Keep each replica
        # single-threaded/single-worker; independent replicas remain parallel
        # in ``full_pipeline_bootstrap``.
        analysis_config = copy.deepcopy(self.config)
        analysis_config.setdefault("resources", {})["workers"] = 1
        if replicate == self.first_replicate:
            analysis_config.setdefault("resources", {})["artifact_mode"] = "full"
        daily = pd.DataFrame(
            generated.daily_returns, index=self.dates, columns=self.industry_columns
        )
        if self.trading_calendar is not None:
            daily.attrs["trading_calendar"] = self.trading_calendar
        if (daily.to_numpy() <= -1).any():
            raise ValueError(
                "Generated simple daily return <= -100%; reject the fitted innovation model"
            )
        factors = pd.DataFrame(
            generated.baseline_factors,
            index=self.months,
            columns=self.baseline_columns or FACTOR_COLUMNS,
        )
        if self.factor_observed_mask is not None:
            factors = factors.where(self.factor_observed_mask)
        factors["RF"] = self.risk_free.reindex(self.months)
        n_size = len(self.size_columns)
        size = pd.DataFrame(
            generated.test_gross[:, :n_size] - 1, index=self.months, columns=self.size_columns
        )
        momentum = pd.DataFrame(
            generated.test_gross[:, n_size : n_size + len(self.momentum_columns)] - 1,
            index=self.months,
            columns=self.momentum_columns,
        )
        if self.size_observed_mask is not None:
            size = size.where(self.size_observed_mask)
        if self.momentum_observed_mask is not None:
            momentum = momentum.where(self.momentum_observed_mask)
        bundle = SimpleNamespace(
            industry_daily=daily,
            factors_monthly=factors,
            size_bm_monthly=size,
            momentum_monthly=momentum,
            manifest={
                "evidence": "restricted_joint_innovation_public_bootstrap",
                "original_input_manifest": self.source_manifest,
                "phase": "validation",
                "test_months_accessed": 0,
                "risk_free_path": "fixed original monthly RF proxy",
                "donor_monthly_mode": "jointly_simulated_explicit_donor"
                if self.has_explicit_donor
                else "recompound_generated_daily_to_preserve_accounting",
                "monthly_missingness": self.missingness_audit,
            },
        )
        if self.test_industry_columns is not None:
            offset = n_size + len(self.momentum_columns)
            frame = pd.DataFrame(
                generated.test_gross[:, offset:] - 1,
                index=self.months,
                columns=self.test_industry_columns,
            )
            bundle.test_industry_monthly = frame.where(self.test_industry_observed_mask)
        if self.separation_manifest is not None:
            bundle.separation_manifest = self.separation_manifest
        if self.fixed_demand_weights is not None:
            bundle.demand_weights_monthly = self.fixed_demand_weights
        if self.has_explicit_donor:
            bundle.donor_monthly = pd.DataFrame(
                generated.donor_gross - 1, index=self.months, columns=self.donor_columns
            )
            if self.donor_observed_mask is not None:
                bundle.donor_monthly = bundle.donor_monthly.where(self.donor_observed_mask)
        if self.fixed_aggregation_weights is not None:
            bundle.aggregation_weights_monthly = self.fixed_aggregation_weights
            weights = self.fixed_aggregation_weights.reindex(daily.index.to_period("M"))
            if not np.isfinite(weights.to_numpy()).all():
                raise ValueError("Missing fixed predictable aggregation weights in bootstrap")
            bundle.donor_market_daily = pd.Series(
                np.sum(daily.to_numpy() * weights.to_numpy(), axis=1), index=daily.index
            )
        with run_budget(analysis_config["resources"], destination) as checkpoint:
            _, runtime_artifacts = run_analysis(
                bundle,
                analysis_config,
                destination,
                phase="validation",
                evidence=(
                    f"{analysis_config.get('evidence_level', 'public')}_"
                    "restricted_fitted_innovation_full_pipeline_bootstrap"
                ),
                checkpoint=checkpoint,
                return_runtime_artifacts=True,
            )
        # Do not re-open worker-written CSVs from the parallel child.  The
        # pipeline already returns the in-memory summary/comparison/audit
        # objects; using them avoids the container's reproducible pandas
        # segfault during concurrent CSV parsing while preserving all files.
        result = extract_pipeline_metrics(destination, runtime_artifacts)
        if not FULL_PIPELINE_STAGES.issubset(result.get("reestimated_stages", [])):
            raise ValueError(
                "Incomplete bootstrap estimator stages; preserve full failed-replica trace"
            )
        if replicate is not None:
            write_json(
                destination / "replicate_provenance.json",
                {
                    "experiment": "fitted_joint_innovation_bootstrap",
                    "seed": self.config["seed"],
                    "replicate": replicate,
                    "sampler_stream": 1,
                    "pipeline_stream": 2,
                    "artifact_mode": analysis_config["resources"].get(
                        "artifact_mode", "full"
                    ),
                    "settings": {
                        key: value for key, value in self.config.items() if key != "resources"
                    },
                },
            )
        return result

    def finalize_replicate(self, record):
        """Implement the `finalize_replicate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param record: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        destination = Path(record["result"]["pipeline_output_directory"])
        if not destination.exists() and self.artifact_retention == "checkpoint":
            return {"policy": "checkpoint", "status": "already_applied"}
        provenance = json.loads((destination / "replicate_provenance.json").read_text())
        return retain_pipeline_artifacts(
            destination,
            self.artifact_retention,
            keep_full=record["replicate"] == self.first_replicate,
            provenance=provenance,
        )


def run_public_bootstrap(
    bundle: Any,
    config: Mapping[str, Any],
    output: str | Path,
    replicates: int | None = None,
    phase: str = "validation",
) -> dict[str, Any]:
    """Execute one bootstrap experiment with exclusive ownership of its output."""
    with output_lock(output):
        return _run_public_bootstrap(bundle, config, output, replicates, phase)


def _run_public_bootstrap(
    bundle: Any,
    config: Mapping[str, Any],
    output: str | Path,
    replicates: int | None = None,
    phase: str = "validation",
) -> dict[str, Any]:
    """Run a real complete estimator callback, defaulting to a two-replicate audit.

    Only data through Validation end enter the sampler, model fit or original
    estimator. Formal 500 repetitions must be requested explicitly and resumed
    using the same statistical protocol. The sampler is a restricted static
    VAR / fixed-volatility innovation model, not proven TVP/SV inference.
    """
    from ..core.protocol import ensure_resume_contract
    from .pipeline import _analysis_input_hashes, apply_industry_missing_policy, run_analysis

    ensure_resume_contract(output, seed=config.get("seed"), data_inputs=_analysis_input_hashes(bundle, config))

    if phase != "validation":
        raise ValueError(
            "Public bootstrap currently supports validation only; Final Test remains closed"
        )
    cfg = copy.deepcopy(dict(config))
    if cfg.get("operator", {}).get("factor_control"):
        raise ValueError(
            "Full bootstrap for daily factor-controlled measurement needs a joint daily-factor sampler; no fixed-factor substitution"
        )
    validate_resources(cfg.get("resources", {}))
    bootstrap_options = cfg.get("bootstrap", {})
    replicates = int(bootstrap_options.get("n_replicates", 2)) if replicates is None else replicates
    if replicates < 1:
        raise ValueError("replicates must be positive")
    end = pd.Period(cfg["splits"]["validation_end"], "M")
    daily = bundle.industry_daily.loc[: str(end.end_time.date())].sort_index().astype(float)
    if not isinstance(daily.index, pd.DatetimeIndex) or daily.index.has_duplicates:
        raise ValueError("Daily inputs require unique DatetimeIndex")
    daily, daily_missingness_audit = apply_industry_missing_policy(daily, cfg)
    # The raw missing cells have now been audited and removed exactly once.
    # Every replicate retains the original exchange calendar, so no daily lag
    # bridges those removed dates. It must not demand the removed cells again.
    if (
        cfg.get("data_quality", {}).get("industry_daily_missing", {}).get("expected_locations")
        is not None
    ):
        cfg["data_quality"]["industry_daily_missing"]["expected_locations"] = []
    factors = _months(bundle.factors_monthly).loc[:end]
    size = _months(bundle.size_bm_monthly).loc[:end]
    momentum = _months(bundle.momentum_monthly).loc[:end]
    test_industry = getattr(bundle, "test_industry_monthly", None)
    if test_industry is not None:
        test_industry = _months(test_industry).loc[:end]
    explicit_donor = getattr(bundle, "donor_monthly", None)
    donor = (
        _months(explicit_donor).loc[:end]
        if explicit_donor is not None
        else compound_daily_returns(daily)
    )
    weights = getattr(bundle, "aggregation_weights_monthly", None)
    if weights is not None:
        weights = _months(weights).loc[:end]
    month_index = (
        factors.index.intersection(size.index)
        .intersection(momentum.index)
        .intersection(donor.index)
    )
    month_index = month_index.intersection(daily.index.to_period("M").unique()).sort_values()
    if weights is not None:
        # S predictable aggregation weights begin only when a prior closing
        # cross-section exists. Keep the common sampler calendar honest instead
        # of inventing first-month weights.
        month_index = month_index.intersection(weights.index).sort_values()
    if len(month_index) < 48 or not month_index.equals(
        pd.period_range(month_index[0], month_index[-1], freq="M")
    ):
        raise ValueError("Require at least 48 consecutive common daily/monthly months")
    daily = daily.loc[daily.index.to_period("M").isin(month_index)]
    factors, size, momentum, donor = [
        frame.reindex(month_index) for frame in (factors, size, momentum, donor)
    ]
    if test_industry is not None:
        test_industry = test_industry.reindex(month_index)
    baseline_columns = list(cfg.get("benchmarks", {}).get("factors", FACTOR_COLUMNS))
    if not set(baseline_columns + ["RF"]).issubset(factors.columns):
        raise ValueError("Expected the registered local baseline factor columns and monthly RF")
    if not np.isfinite(daily.to_numpy()).all() or not np.isfinite(factors["RF"]).all():
        raise ValueError("Registered daily policy and monthly RF must be finite")
    factor_sampler, factor_observed, factor_missingness = _complete_factors_for_sampler(
        factors, baseline_columns
    )
    if any((frame.to_numpy() <= -1).any() for frame in (donor, size, momentum)):
        raise ValueError("Nonpositive gross monthly payoffs cannot enter log-return bootstrap")
    donor_for_sampler, donor_observed, donor_missingness = _complete_monthly_returns_for_sampler(
        donor, factor_sampler, factor_columns=baseline_columns
    )
    size_for_sampler, size_observed, size_missingness = _complete_monthly_returns_for_sampler(
        size, factor_sampler, factor_columns=baseline_columns
    )
    momentum_for_sampler, momentum_observed, momentum_missingness = (
        _complete_monthly_returns_for_sampler(
            momentum, factor_sampler, factor_columns=baseline_columns
        )
    )
    industry_for_sampler, industry_observed, industry_missingness = None, None, None
    if test_industry is not None:
        industry_for_sampler, industry_observed, industry_missingness = (
            _complete_monthly_returns_for_sampler(
                test_industry, factor_sampler, factor_columns=baseline_columns
            )
        )
    missingness_audit = {
        "daily": daily_missingness_audit,
        "monthly_sampler_fit_only": {
            "factors": factor_missingness,
            "donor": donor_missingness,
            "size_bm": size_missingness,
            "momentum": momentum_missingness,
            "test_industry": industry_missingness,
        },
        "generated_pipeline": "original observed masks reapplied before every full estimator run",
        "zero_imputation": False,
    }
    labels = month_index.get_indexer(daily.index.to_period("M"))
    innovations = DailyMonthlyBundle(
        daily.to_numpy(),
        labels,
        donor_for_sampler.to_numpy() + 1,
        np.column_stack(
            [size_for_sampler.to_numpy() + 1, momentum_for_sampler.to_numpy() + 1]
            + ([industry_for_sampler.to_numpy() + 1] if industry_for_sampler is not None else [])
        ),
        factor_sampler.to_numpy(),
    )
    block_length = int(
        bootstrap_options.get(
            "block_length", cfg.get("inference", {}).get("full_pipeline_block_length", 6)
        )
    )
    daily_ridge = float(bootstrap_options.get("daily_ridge", 0.01))
    sampler_operators, sampler_intercepts = None, None
    model = bootstrap_options.get("operator_model", "static_restricted")
    if model == "tvp_fitted":
        from ..models.operators import fit_monthly_operators, select_ridge

        split, op = cfg["splits"], cfg["operator"]
        lam, _ = select_ridge(
            daily, split["train_start"], split["train_end"], op["window"], op["ridge_grid"]
        )
        fitted_path = fit_monthly_operators(
            daily,
            split["train_end"],
            op["window"],
            lam,
            op["method"],
            split["train_start"],
            process_variance=op.get("process_variance", 1e-5),
            observation_variance=op.get("observation_variance", 1.0),
        )
        positions = fitted_path.index.get_indexer(month_index, method="pad")
        positions = np.maximum(positions, 0)
        sampler_operators = (
            fitted_path.matrices[positions]
            * fitted_path.scale[None, :, None]
            / fitted_path.scale[None, None, :]
        )
        sampler_intercepts = (
            fitted_path.centre
            + fitted_path.intercepts[positions] * fitted_path.scale
            - np.einsum("tij,j->ti", sampler_operators, fitted_path.centre)
        )
    elif model != "static_restricted":
        raise ValueError("Unknown registered bootstrap operator model")
    sampler = fit_joint_innovation_sampler(
        innovations,
        ridge=daily_ridge,
        block_length=block_length,
        daily_operators=sampler_operators,
        daily_intercepts=sampler_intercepts,
    )
    root = Path(output)
    resources = cfg["resources"]
    worker_cfg = _bootstrap_worker_config(cfg)
    callback = RegisteredBootstrapPipeline(
        dates=daily.index,
        months=month_index,
        industry_columns=list(daily.columns),
        donor_columns=list(donor.columns),
        size_columns=list(size.columns),
        momentum_columns=list(momentum.columns),
        risk_free=factors["RF"],
        config=worker_cfg,
        root=root,
        source_manifest=dict(bundle.manifest),
        has_explicit_donor=explicit_donor is not None,
        fixed_aggregation_weights=weights,
        artifact_retention=bootstrap_options.get("artifact_retention", "checkpoint"),
        first_replicate=bootstrap_options.get("replicate_start", 0),
        donor_observed_mask=donor_observed,
        size_observed_mask=size_observed,
        momentum_observed_mask=momentum_observed,
        missingness_audit=missingness_audit,
        test_industry_columns=list(test_industry.columns) if test_industry is not None else None,
        test_industry_observed_mask=industry_observed,
        separation_manifest=getattr(bundle, "separation_manifest", None),
        trading_calendar=pd.DatetimeIndex(daily.attrs.get("trading_calendar", daily.index)),
        baseline_columns=baseline_columns,
        factor_observed_mask=factor_observed,
        fixed_demand_weights=getattr(bundle, "demand_weights_monthly", None),
    )
    context = {
        "seed": cfg.get("seed"),
        "original_manifest_sha256": _data_manifest_hash(bundle.manifest),
        "daily_sha256": _frame_fingerprint(daily),
        "monthly_inputs_sha256": {
            name: _frame_fingerprint(frame)
            for name, frame in (
                ("donor", donor),
                ("test_bm", size),
                ("test_momentum", momentum),
                ("factors", factors),
            )
        },
        "test_industry_sha256": _frame_fingerprint(test_industry)
        if test_industry is not None
        else None,
        "rf_sha256": _frame_fingerprint(factors["RF"]),
        "weights_sha256": _frame_fingerprint(weights) if weights is not None else None,
    }
    context_path = root / "public_bootstrap_context.json"
    if context_path.exists():
        saved_context = json.loads(context_path.read_text())
        if saved_context != context:
            raise ValueError("Resume data inputs or random seed changed")
    write_json(context_path, context)
    original = root / "original_pipeline"
    # A previous invocation may have written the planned summary before an
    # older manifest/retention implementation marked the run completed.  The
    # summary is the durable artifact used below, so do not force an expensive
    # original-pipeline recomputation merely because its manifest is absent or
    # has a stale status.  Human review remains responsible for deciding
    # whether those existing artifacts are appropriate for reuse.
    original_complete = (original / "summary.json").is_file()
    if not original_complete and (original / "run_manifest.json").is_file():
        saved = json.loads((original / "run_manifest.json").read_text())
        original_complete = saved.get("status") == "completed" and (
            original / "summary.json"
        ).is_file()
    if not original_complete:
        original_bundle = SimpleNamespace(
            industry_daily=daily,
            factors_monthly=factors,
            size_bm_monthly=size,
            momentum_monthly=momentum,
            manifest=dict(bundle.manifest),
        )
        if explicit_donor is not None:
            original_bundle.donor_monthly = donor
        if test_industry is not None:
            original_bundle.test_industry_monthly = test_industry
        if getattr(bundle, "separation_manifest", None) is not None:
            original_bundle.separation_manifest = bundle.separation_manifest
        if getattr(bundle, "demand_weights_monthly", None) is not None:
            original_bundle.demand_weights_monthly = bundle.demand_weights_monthly
        if weights is not None:
            original_bundle.aggregation_weights_monthly = weights
        original_market = getattr(bundle, "donor_market_daily", None)
        if original_market is not None:
            original_bundle.donor_market_daily = original_market.reindex(daily.index)
        with run_budget(cfg.get("resources", {}), original) as checkpoint:
            run_analysis(
                original_bundle,
                cfg,
                original,
                phase="validation",
                evidence=f"{cfg.get('evidence_level', 'public')}_bootstrap_original_validation",
                checkpoint=checkpoint,
            )
    write_json(
        root / "bootstrap_model.json",
        {
            "scope": "uncalibrated_" + model + "_fixed_time_volatility_joint_innovation_bootstrap",
            "volatility_uncertainty": "fitted conditional path fixed; latent TVP/SV parameter uncertainty omitted",
            "baseline_features": "jointly resampled decimal monthly excess-return factors",
            "baseline_columns": baseline_columns,
            "RF": "fixed monthly observed RF proxy",
            "monthly_ar_cap": 0.95,
            "monthly_ar_clipped": sampler.monthly_ar_clipped,
            "daily_operator_model": model,
            "daily_ridge": daily_ridge,
            "maximum_daily_operator_spectral_norm": float(
                np.max(np.linalg.norm(sampler.operators, ord=2, axis=(1, 2)))
            ),
            "block_length": block_length,
            "neighboring_lengths_registered": [3, 12],
            "monthly_day_count_matching": "source innovation bundles cycled when target month has different trading-day count",
            "sampling_parameter_fit_end": str(end),
            "final_test_months_used": 0,
            "donor_accounting": "preserved by recompounding generated daily returns"
            if explicit_donor is None
            else "separate explicit donor monthly payoffs generated jointly with industry measurement layer",
            "state_and_release_structure": "original dates/month positions retained; releases/exogenous weights fixed",
            "missingness_model": missingness_audit,
            "requires_calibration": "S0-S7 size/coverage/power under this fitted model before formal claims",
            "outer_replica_exclusions": {
                "random_subspace_pricing_distribution": (
                    "observed-sample descriptive experiment; the registered RANDOM comparator "
                    "remains re-estimated in every outer replica"
                ),
                "additional_test_asset_families": (
                    "observed-sample robustness experiment; the registered primary test-asset "
                    "menu remains re-estimated in every outer replica"
                ),
            },
        },
    )
    resources = cfg.get("resources", {})
    protocol = BootstrapProtocol(
        n_replicates=replicates,
        seed=cfg["seed"],
        max_memory_gib=resources.get("memory_limit_gib"),
        wall_time_minutes=resources.get("wall_time_minutes"),
        workers=resources.get("workers", 1),
        blas_threads=resources.get("blas_threads", 1),
        min_free_disk_gib=resources.get("min_free_disk_gib"),
        method=bootstrap_options.get("method", "fitted_model_joint_innovations"),
        max_fail_fraction=bootstrap_options.get("max_failure_fraction", 0.05),
        artifact_retention=bootstrap_options.get("artifact_retention", "checkpoint"),
        replicate_start=bootstrap_options.get("replicate_start", 0),
    )
    result = full_pipeline_bootstrap(
        sampler, callback, root / "checkpoints", protocol, registered_context=context
    )
    result.update(
        phase="validation",
        test_months_accessed=0,
        original_metrics=extract_pipeline_metrics(original),
        calibration_status="uncalibrated_no_coverage_claim",
    )
    write_json(root / "public_bootstrap_summary.json", result)
    return result


@dataclass
class FullSimulationPipeline:
    """Picklable full-estimator callback with an explicit experiment output root."""

    output_root: Path
    resources: dict[str, Any]
    artifact_retention: str = "checkpoint"
    seed: int = 42
    first_replicate: int = 0

    def __call__(self, world: Any) -> dict[str, Any]:
        """Run one addressable replicate using the stored configuration.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return full_simulation_metrics(world, self.output_root, self.resources)

    def run_replicate(self, world, scenario, replicate):
        """Implement the `run_replicate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param world: Input argument used by this operation.
        :param scenario: Input argument used by this operation.
        :param replicate: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        from .simulation import SCENARIOS

        scenario_id = list(SCENARIOS).index(scenario)
        provenance = {
            "experiment": "monte_carlo",
            "seed": self.seed,
            "replicate": replicate,
            "dgp_stream": 10 + scenario_id,
            "adapter_stream": 100 + scenario_id,
            "adapter_seed": world.config.seed,
            "simulation_configuration": asdict(world.config),
        }
        return full_simulation_metrics(
            world,
            self.output_root,
            self.resources,
            artifact_retention=self.artifact_retention,
            keep_full=replicate == self.first_replicate,
            provenance=provenance,
            defer_retention=True,
        )

    def finalize_replicate(self, record):
        """Implement the `finalize_replicate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param record: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        destination = Path(record["result"]["pipeline_output_directory"])
        if not destination.exists() and self.artifact_retention == "checkpoint":
            return {"policy": "checkpoint", "status": "already_applied"}
        provenance = json.loads((destination / "replicate_provenance.json").read_text())
        return retain_pipeline_artifacts(
            destination,
            self.artifact_retention,
            keep_full=record["replicate"] == self.first_replicate,
            provenance=provenance,
        )


def full_simulation_metrics(
    world: Any,
    output_root: str | Path | None = None,
    resources: Mapping[str, Any] | None = None,
    *,
    artifact_retention: str = "checkpoint",
    keep_full: bool = False,
    provenance: Mapping[str, Any] | None = None,
    defer_retention: bool = False,
) -> dict[str, Any]:
    """Run operator/selection/beta/risk-price/SDF/complement pipeline on a world.

    Synthetic Test refers only to generated observations. Propagation-proxy
    truth and the ideal consumption-functional truth remain separate. Unknown
    risk-price/alpha population targets of the generated empirical projection
    are explicitly missing; conditional rejection is not calibrated coverage.
    """
    from ..cli import measured_simulation_metrics, synthetic_analysis_config, synthetic_bundle
    from .pipeline import run_analysis

    config = synthetic_analysis_config(world, quick=False)
    if resources is not None:
        config["resources"] = dict(resources)
    digest = hashlib.sha256(world.daily_returns.tobytes())
    digest.update(world.monthly_donor.tobytes())
    root = (
        (
            Path("artifacts") / "full_simulation_pipelines"
            if output_root is None
            else Path(output_root)
        )
        / world.config.scenario
        / digest.hexdigest()[:24]
    )
    with run_budget(config["resources"], root) as checkpoint:
        _, runtime_artifacts = run_analysis(
            synthetic_bundle(world),
            config,
            root,
            phase="test",
            test_mode="exploratory",
            evidence="synthetic_A_B_full_pipeline_test",
            checkpoint=checkpoint,
            return_runtime_artifacts=True,
        )
    np.savez_compressed(
        root / "synthetic_truth.npz",
        operators=world.true_operators,
        news=world.true_news,
        ideal_gradients=world.true_gradients,
        ideal_basis=world.truth_basis,
        positive_sdf=world.true_sdf,
        expected_asset_excess_returns=world.true_risk_premium,
        donor_gross=world.monthly_donor,
        test_gross=world.monthly_test,
    )
    write_json(root / "synthetic_truth_scope.json", world.metadata)
    result = measured_simulation_metrics(world)
    result.update(extract_pipeline_metrics(root, runtime_artifacts))
    p_value = result["new_price_joint_p_conditional"]
    channel_null = (
        world.config.scenario in {"S0", "S4", "S5", "S7"} or world.config.price_multiplier == 0
    )
    result.update(
        scope="full_generated_estimator_pipeline_on_linked_A_B_synthetic_world",
        economic_target="ideal functional and positive SDF, distinct from empirical propagation proxy",
        calibration_status="one_replica_no_coverage_or_power_claim",
        true_operator_channel_price_null=channel_null,
        zero_channel_rejection_conditional=int(p_value < 0.05)
        if channel_null and p_value is not None
        else None,
        risk_price_bias=None,
        risk_price_interval_coverage=None,
        complement_false_equivalence_pass=None,
        noninferiority_power=None,
        unavailable_truth_targets=[
            "population_lambda_of_measured_conditional_linear_projection_SDF",
            "population_risk_adjusted_alpha_of_estimated_mimicking_portfolios",
            "recursive_equilibrium_C_return_projection_oracle",
        ],
        inference_scope_warning="Conditional HAC/TOST cannot be used as full-generated-chain coverage; calibrate bootstrap separately",
    )
    write_json(root / "full_simulation_metrics.json", result)
    if not FULL_PIPELINE_STAGES.issubset(result.get("reestimated_stages", [])):
        raise ValueError(
            "Incomplete synthetic estimator stages; preserve full failed-replica trace"
        )
    metadata = dict(
        provenance
        or {"simulation_configuration": asdict(world.config), "rng": "supplied by caller"}
    )
    if defer_retention:
        write_json(root / "replicate_provenance.json", metadata)
    else:
        retain_pipeline_artifacts(
            root, artifact_retention, keep_full=keep_full, provenance=metadata
        )
    return result
