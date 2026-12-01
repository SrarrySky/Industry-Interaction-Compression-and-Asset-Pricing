"""Comparison-specific pricing audits, availability ledgers, and H3 closure.

The registered protocol requires exclusive common samples, distinct prediction
and SDF/Euler endpoints, numerical-identification diagnostics, and a joint H3
decision combining complete-news noninferiority with complement equivalence.
The module is deliberately read-only with respect to expensive upstream
estimation: it consumes saved :class:`~src.models.pricing.PricingResult`
objects (or their CSV/JSON export) and produces the canonical comparison files.

Nothing here can upgrade a conditional-on-saved-predictions interval into
full-pipeline inference.  ``calibration_status`` travels with every row.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..core.runtime import write_json
from ..models.pricing import pricing_loss
from .inference import paired_joint_mean_inference, paired_pricing_basic_inference

COMPARISON_IDS = (
    "core_pricing",
    "op_vs_base_pricing",
    "h3_fullnews_pricing",
    "representation_pricing",
    "core_euler",
    "h3_fullnews_euler",
    "full_menu_availability",
)

PAIRWISE_COMPARISONS = {
    "core_pricing": [("__OP__", "__BASE__"), ("FF3", "__BASE__")],
    "op_vs_base_pricing": [("__OP__", "__BASE__")],
    "h3_fullnews_pricing": [("__OP__", "__ALLNEWS__")],
    "core_euler": [("__OP__", "__BASE__")],
    "h3_fullnews_euler": [("__OP__", "__ALLNEWS__")],
}

REASON_FIELDS = {
    "beta_test_ok": "insufficient_beta_history",
    "beta_donor_ok": "insufficient_donor_beta_history",
    "donor_price_ok": "insufficient_donor_mean_history",
    "sdf_history_ok": "insufficient_sdf_history",
    "sdf_design_ok": "nonfinite_current_design",
}


@dataclass(frozen=True)
class ComparisonSample:
    """Structured record or service object for the ComparisonSample stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    comparison_id: str
    endpoint: str
    models: tuple[str, ...]
    months: pd.DatetimeIndex
    assets: pd.Index
    sample_id: str
    calendar_contiguous: bool
    n_runs: int
    longest_run: int
    coverage: float
    evaluation_start: str | None
    evaluation_end: str | None

    def as_dict(self) -> dict[str, Any]:
        """Return the structured result as a serialization-ready mapping.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        return {
            "comparison_id": self.comparison_id,
            "endpoint": self.endpoint,
            "models": list(self.models),
            "n_months": int(len(self.months)),
            "months": [str(value.date()) for value in self.months],
            "n_assets": int(len(self.assets)),
            "assets": [str(value) for value in self.assets],
            "sample_id": self.sample_id,
            "calendar_contiguous": bool(self.calendar_contiguous),
            "n_runs": int(self.n_runs),
            "longest_run": int(self.longest_run),
            "coverage": float(self.coverage),
            "evaluation_start": self.evaluation_start,
            "evaluation_end": self.evaluation_end,
        }


def _sample_id(payload: Any) -> str:
    """Implement the `_sample_id` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param payload: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))


def _draws_artifact_name(comparison_id: str, left: str, right: str) -> str:
    """Implement the `_draws_artifact_name` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param comparison_id: Input argument used by this operation.
    :param left: Input argument used by this operation.
    :param right: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    def component(value: str) -> str:
        """Implement the component step of the registered research protocol."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
        return (cleaned or "unnamed")[:80]

    return "__".join(component(value) for value in (comparison_id, left, right)) + ".npz"


def _periods(values: pd.Index) -> pd.PeriodIndex:
    """Implement the `_periods` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.PeriodIndex(pd.to_datetime(values), freq="M")


def _calendar_shape(values: pd.Index) -> tuple[bool, int, int]:
    """Implement the `_calendar_shape` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    periods = _periods(values).asfreq("M")
    if len(periods) < 2:
        return True, 1, len(periods)
    gaps = np.diff(periods.asi8)
    contiguous = bool(np.all(gaps == 1))
    breaks = np.r_[0, np.flatnonzero(gaps != 1) + 1, len(periods)]
    return contiguous, int(len(breaks) - 1), int(np.max(np.diff(breaks)))


def _restrict(index: pd.Index, start: Any, end: Any) -> pd.DatetimeIndex:
    """Implement the `_restrict` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param index: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    values = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().unique()
    if start is not None:
        values = values[values >= pd.Timestamp(start).to_period("M").to_timestamp("M")]
    if end is not None:
        values = values[values <= pd.Timestamp(end).to_period("M").to_timestamp("M")]
    return pd.DatetimeIndex(values)


def _weights_are_shared(
    results: Mapping[str, Any], models: Sequence[str]
) -> tuple[bool, str | None]:
    """Implement the `_weights_are_shared` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param models: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frames = []
    for model in models:
        weights = getattr(results[model], "evaluation_weight", None)
        if weights is None or not isinstance(weights, pd.DataFrame) or not len(weights):
            return False, None
        frames.append(weights)
    first = frames[0]
    if not first.columns.equals(first.index):
        return False, None
    if not np.isfinite(first.to_numpy(float)).all():
        return False, None
    for frame in frames[1:]:
        if not frame.columns.equals(first.columns) or not frame.index.equals(first.index):
            return False, None
        if not np.allclose(frame.to_numpy(float), first.to_numpy(float), rtol=1e-10, atol=1e-14):
            return False, None
    return True, None


def resolve_comparison(
    results: Mapping[str, Any],
    comparison_id: str,
    endpoint: str,
    models: Sequence[str],
    *,
    evaluation_start: Any = None,
    evaluation_end: Any = None,
    require_shared_weight: bool = False,
) -> ComparisonSample:
    """Align a declared model set on identical assets and legal realized months.

    Asset order is compared by *labels*, never by array shape.  A different asset
    order is rejected rather than silently paired by position.
    """
    if endpoint not in {"pricing", "euler"}:
        raise ValueError("endpoint must be pricing or euler")
    present = [model for model in models if model in results]
    if len(present) != len(models):
        missing = sorted(set(models) - set(present))
        raise KeyError(f"{comparison_id}: missing declared models {missing}")
    frame_name = "pricing_errors" if endpoint == "pricing" else "euler_moments"
    frames = {model: getattr(results[model], frame_name) for model in models}
    first = frames[models[0]]
    assets = pd.Index(first.columns)
    if assets.has_duplicates:
        raise ValueError(f"{comparison_id}: duplicate asset labels")
    for model, frame in frames.items():
        if pd.Index(frame.columns).has_duplicates:
            raise ValueError(f"{comparison_id}/{model}: duplicate asset labels")
        if set(frame.columns) != set(assets):
            missing = sorted(set(assets) - set(frame.columns))
            extra = sorted(set(frame.columns) - set(assets))
            raise ValueError(
                f"{comparison_id}/{model}: asset menu differs; missing={missing}, extra={extra}"
            )
        frames[model] = frame.reindex(columns=assets)
    if require_shared_weight:
        shared, _ = _weights_are_shared(results, models)
        if not shared:
            raise ValueError(f"{comparison_id}: Euler comparison requires one finite shared W0")
    # Compare actual payoffs where available; residual shape alone is insufficient.
    for field in ("realized_returns", "riskfree"):
        observed = [getattr(results[m], field, None) for m in models]
        if all(x is not None for x in observed):
            first_value = observed[0]
            for other in observed[1:]:
                if isinstance(first_value, pd.DataFrame):
                    other = other.reindex(columns=first_value.columns, index=first_value.index)
                else:
                    other = other.reindex(first_value.index)
                if not np.array_equal(first_value.to_numpy(), other.to_numpy(), equal_nan=True):
                    raise ValueError(f"{comparison_id}: realized returns or RF differ")
    index = frames[models[0]].index
    for frame in frames.values():
        if frame.index.has_duplicates:
            raise ValueError(f"{comparison_id}: duplicate realized months")
        if not frame.index.equals(index):
            raise ValueError(f"{comparison_id}: realized-month index differs across models")
    index = _restrict(index, evaluation_start, evaluation_end)
    mask = pd.Series(True, index=index)
    for frame in frames.values():
        aligned = frame.reindex(index)
        mask &= np.isfinite(aligned.to_numpy(float)).all(axis=1)
    months = pd.DatetimeIndex(index[mask.to_numpy()])
    contiguous, runs, longest = _calendar_shape(months) if len(months) else (True, 1, 0)
    payload = {
        "comparison_id": comparison_id,
        "endpoint": endpoint,
        "models": list(models),
        "months": [str(value) for value in months],
        "assets": [str(value) for value in assets],
    }
    evaluated = len(_restrict(frames[models[0]].index, evaluation_start, evaluation_end))
    return ComparisonSample(
        comparison_id=comparison_id,
        endpoint=endpoint,
        models=tuple(models),
        months=months,
        assets=assets,
        sample_id=_sample_id(payload),
        calendar_contiguous=contiguous,
        n_runs=runs,
        longest_run=longest,
        coverage=(len(months) / evaluated if evaluated else 0.0),
        evaluation_start=(
            str(pd.Timestamp(evaluation_start).date()) if evaluation_start is not None else None
        ),
        evaluation_end=(
            str(pd.Timestamp(evaluation_end).date()) if evaluation_end is not None else None
        ),
    )


def _diagnostic_row(result: Any, month: pd.Timestamp) -> pd.Series:
    """Implement the `_diagnostic_row` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param result: Input argument used by this operation.
    :param month: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    diagnostics = getattr(result, "diagnostics", None)
    if diagnostics is None or month not in diagnostics.index:
        return pd.Series(dtype=object)
    return diagnostics.loc[month]


def _blocking_reasons(row: pd.Series, endpoint: str) -> list[str]:
    """Implement the `_blocking_reasons` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param row: Input argument used by this operation.
    :param endpoint: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if row.empty:
        return ["no_diagnostics_row"]
    reasons: list[str] = []
    fields = (
        {
            "beta_test_ok": "insufficient_beta_history",
            "beta_donor_ok": "insufficient_donor_beta_history",
            "donor_price_ok": "insufficient_donor_mean_history",
        }
        if endpoint == "pricing"
        else {
            "sdf_history_ok": "insufficient_sdf_history",
            "sdf_design_ok": "nonfinite_current_design",
        }
    )
    for field, code in fields.items():
        value = row.get(field)
        if pd.isna(value) or not bool(value):
            reasons.append(code)
    if endpoint == "pricing":
        if row.get("n_assets_valid_prediction", 0) < row.get("n_assets_required", 0):
            reasons.append("incomplete_test_predictions")
        if row.get("n_assets_valid_return", 0) < row.get("n_assets_required", 0):
            reasons.append("missing_test_return")
    if endpoint == "distance" and not bool(row.get("w0_available", False)):
        reasons.append("missing_evaluation_weight")

    # Preserve order but remove duplicates.
    return list(dict.fromkeys(reasons))


def availability_ledger(
    results: Mapping[str, Any],
    *,
    route: str,
    comparison_id: str,
    endpoint: str,
    models: Sequence[str],
    months: pd.Index,
) -> pd.DataFrame:
    """Implement the `availability_ledger` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :param comparison_id: Input argument used by this operation.
    :param endpoint: Input argument used by this operation.
    :param models: Input argument used by this operation.
    :param months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rows: list[dict[str, Any]] = []
    for model in models:
        result = results[model]
        for month in pd.DatetimeIndex(months):
            diagnostic = _diagnostic_row(result, month)
            row = {
                "route": route,
                "comparison_id": comparison_id,
                "model": model,
                "realized_month": str(pd.Timestamp(month).date()),
                "origin_month": (
                    str(pd.Timestamp(diagnostic.get("origin_month")).date())
                    if not diagnostic.empty and pd.notna(diagnostic.get("origin_month"))
                    else None
                ),
                "endpoint": endpoint,
                "n_assets_required": (
                    int(diagnostic.get("n_assets_required"))
                    if not diagnostic.empty and pd.notna(diagnostic.get("n_assets_required"))
                    else None
                ),
                "n_assets_valid": (
                    int(diagnostic.get("n_assets_valid_prediction"))
                    if not diagnostic.empty
                    and pd.notna(diagnostic.get("n_assets_valid_prediction"))
                    else None
                ),
            }
            for field in (
                "known_at_max",
                "beta_fit_start",
                "sdf_fit_start",
                "fit_end",
                "n_factor_months",
                "beta_min_asset_n",
                "donor_price_assets",
                "sdf_train_n",
                "beta_test_ok",
                "beta_donor_ok",
                "donor_price_ok",
                "sdf_history_ok",
                "sdf_design_ok",
                "w0_available",
                "pricing_ok",
                "euler_ok",
                "fmb_status",
            ):
                value = diagnostic.get(field) if not diagnostic.empty else None
                row[field] = bool(value) if isinstance(value, (bool, np.bool_)) else value
            reasons = _blocking_reasons(diagnostic, endpoint)
            if endpoint == "pricing":
                legal = bool(row.get("pricing_ok"))
            elif endpoint == "euler":
                legal = bool(row.get("euler_ok"))
            else:
                legal = bool(row.get("euler_ok")) and bool(row.get("w0_available"))
            if not legal and not reasons:
                reasons.append("nonfinite_endpoint_output")
            row["status"] = "ok" if legal and not reasons else "blocked"
            row["first_block"] = reasons[0] if reasons else None
            row["reason_codes"] = ";".join(reasons) if reasons else None
            rows.append(row)
    return pd.DataFrame(rows)


def first_eligible_months(ledger: pd.DataFrame) -> pd.DataFrame:
    """Per model/endpoint timeline: candidate, eligible, success, evaluated."""
    columns = [
        "route",
        "comparison_id",
        "model",
        "endpoint",
        "first_candidate",
        "first_eligible",
        "first_success",
        "first_evaluated",
        "n_legal_months",
        "n_candidate_months",
        "status",
    ]
    if not len(ledger):
        return pd.DataFrame(columns=columns)
    rows = []
    for (comparison_id, model, endpoint), group in ledger.groupby(
        ["comparison_id", "model", "endpoint"], sort=True
    ):
        ordered = group.sort_values("realized_month")
        legal = ordered.loc[ordered["status"] == "ok"]
        codes = ordered["reason_codes"].fillna("")
        eligible = ordered.loc[
            ~codes.str.contains("insufficient.*history|missing_factor", regex=True)
        ]
        rows.append(
            {
                "route": ordered["route"].iloc[0],
                "comparison_id": comparison_id,
                "model": model,
                "endpoint": endpoint,
                "first_candidate": ordered["realized_month"].iloc[0],
                "first_eligible": (eligible["realized_month"].iloc[0] if len(eligible) else None),
                "first_success": legal["realized_month"].iloc[0] if len(legal) else None,
                "first_evaluated": legal["realized_month"].iloc[0] if len(legal) else None,
                "n_legal_months": int(len(legal)),
                "n_candidate_months": int(len(ordered)),
                "status": "available" if len(legal) else "unavailable",
            }
        )
    return pd.DataFrame(rows)


def _loss_bps(frame: pd.DataFrame) -> float:
    """Implement the `_loss_bps` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return float(pricing_loss(frame, require_complete=True))


def paired_loss_table(
    results: Mapping[str, Any],
    samples: Mapping[str, ComparisonSample],
    *,
    route: str,
    benchmark: str,
    tolerance: float,
    block_length: int,
    n_bootstrap: int,
    seed: int,
    draws_output: str | Path | None = None,
    interval_method: str = "basic_centered",
    allow_noncontiguous: bool = False,
) -> pd.DataFrame:
    """Implement the `paired_loss_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param samples: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :param benchmark: Input argument used by this operation.
    :param tolerance: Input argument used by this operation.
    :param block_length: Input argument used by this operation.
    :param n_bootstrap: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :param draws_output: Input argument used by this operation.
    :param interval_method: Input argument used by this operation.
    :param allow_noncontiguous: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if interval_method not in {"basic_centered", "joint_mean_norm_bounds"}:
        raise ValueError("Unknown pricing audit interval method")
    alias = {
        "__BASE__": benchmark,
        "__OP__": benchmark + "_OP",
        "__ALLNEWS__": benchmark + "_ALLNEWS",
    }
    rows: list[dict[str, Any]] = []
    comparisons = dict(PAIRWISE_COMPARISONS)
    for key, sample_value in samples.items():
        if key.startswith("representation_") and len(sample_value.models) == 2:
            comparisons[key] = [sample_value.models]
    for comparison_id, pairs in comparisons.items():
        if not comparison_id.endswith(("_pricing", "_euler")):
            continue
        sample = samples.get(comparison_id)
        if sample is None:
            continue
        for left_alias, right_alias in pairs:
            left, right = alias.get(left_alias, left_alias), alias.get(right_alias, right_alias)
            if left not in results or right not in results:
                continue
            field = "pricing_errors" if sample.endpoint == "pricing" else "euler_moments"
            left_frame = getattr(results[left], field).reindex(
                index=sample.months, columns=sample.assets
            )
            right_frame = getattr(results[right], field).reindex(
                index=sample.months, columns=sample.assets
            )
            if not len(sample.months):
                rows.append(
                    {
                        "route": route,
                        "comparison_id": comparison_id,
                        "left_model": left,
                        "right_model": right,
                        "endpoint": sample.endpoint,
                        "sample_id": sample.sample_id,
                        "n_months": 0,
                        "n_assets": int(len(sample.assets)),
                        "left_loss_bps_month": None,
                        "right_loss_bps_month": None,
                        "delta_bps_month": None,
                        "interval_method": "unavailable_empty_sample",
                        "calendar_contiguous": None,
                        "inference_scope": "unavailable",
                        "calibration_status": "unavailable",
                        "decision_status": "unavailable_sample",
                        "formal_decision": "unavailable_sample",
                    }
                )
                continue
            method = (
                paired_pricing_basic_inference
                if interval_method == "basic_centered"
                else paired_joint_mean_inference
            )
            inference = method(
                left_frame.to_numpy(float),
                right_frame.to_numpy(float),
                dates=sample.months,
                tolerance=tolerance if sample.endpoint == "pricing" else None,
                block_length=block_length,
                n_bootstrap=n_bootstrap,
                seed=seed,
                metric="pricing_loss" if sample.endpoint == "pricing" else "euler_distance",
                weight=None
                if sample.endpoint == "pricing"
                else results[left].evaluation_weight.to_numpy(),
                allow_noncontiguous=allow_noncontiguous,
            )
            factor = 1e4 if sample.endpoint == "pricing" else 1.0
            lower_bps = (
                None
                if inference["lower_one_sided"] is None
                else inference["lower_one_sided"] * factor
            )
            upper_bps = (
                None
                if inference["upper_one_sided"] is None
                else inference["upper_one_sided"] * factor
            )
            margin_bps = tolerance * factor if sample.endpoint == "pricing" else None
            if sample.endpoint != "pricing":
                decision = "descriptive_distance_no_registered_margin"
            elif upper_bps is not None and upper_bps < margin_bps:
                decision = "noninferior"
            elif lower_bps is not None and lower_bps > margin_bps:
                decision = "loss_exceeds_margin"
            elif inference["estimate_monthly_decimal"] * factor > margin_bps:
                decision = "point_exceeds_margin_interval_inconclusive"
            else:
                decision = "noninferiority_not_established"
            draws_artifact = None
            if draws_output is not None:
                from .inference import hac_long_run_covariance

                root = Path(draws_output)
                root.mkdir(parents=True, exist_ok=True)
                draws_artifact = _draws_artifact_name(comparison_id, left, right)
                joint = np.column_stack([left_frame.to_numpy(), right_frame.to_numpy()])
                np.savez_compressed(
                    root / draws_artifact,
                    bootstrap_differences=inference.get("bootstrap_draws", np.array([])),
                    joint_mean=joint.mean(axis=0),
                    joint_sample_covariance=(
                        np.atleast_2d(np.cov(joint, rowvar=False))
                        if len(joint) > 1
                        else np.empty((0, 0))
                    ),
                    hac_mean_covariance=(
                        hac_long_run_covariance(joint) / len(joint)
                        if sample.calendar_contiguous and len(joint) > 2
                        else np.empty((0, 0))
                    ),
                    months=sample.months.to_numpy(),
                    assets=sample.assets.astype(str).to_numpy(dtype=str),
                )
            bps_factor = 1e4 if sample.endpoint == "pricing" else None
            rows.append(
                {
                    "route": route,
                    "comparison_id": comparison_id,
                    "left_model": left,
                    "right_model": right,
                    "endpoint": sample.endpoint,
                    "sample_id": sample.sample_id,
                    "n_months": inference["n_months"],
                    "n_assets": inference["n_assets"],
                    "left_loss_bps_month": inference["left_loss_monthly_decimal"] * bps_factor
                    if bps_factor
                    else None,
                    "right_loss_bps_month": inference["right_loss_monthly_decimal"] * bps_factor
                    if bps_factor
                    else None,
                    "delta_bps_month": inference["estimate_bps_month"] if bps_factor else None,
                    "ci_lower_bps_month": (
                        None
                        if inference["ci_lower"] is None or bps_factor is None
                        else inference["ci_lower"] * bps_factor
                    ),
                    "ci_upper_bps_month": (
                        None
                        if inference["ci_upper"] is None or bps_factor is None
                        else inference["ci_upper"] * bps_factor
                    ),
                    "lower_one_sided_bps_month": lower_bps if bps_factor else None,
                    "upper_one_sided_bps_month": upper_bps if bps_factor else None,
                    "margin_bps_month": margin_bps,
                    "calendar_contiguous": inference["calendar_contiguous"],
                    "n_runs": inference["n_runs"],
                    "longest_run": inference["longest_run"],
                    "interval_method": inference["interval_method"],
                    "interval_status": inference["interval_status"],
                    "block_length": block_length,
                    "n_resamples": n_bootstrap,
                    "inference_scope": inference["inference_scope"],
                    "calibration_status": inference["calibration_status"],
                    "decision_status": decision,
                    "formal_decision": "unavailable_uncalibrated",
                    "p_value_boundary_centered": inference["p_value_boundary_centered"],
                    "draws_artifact": draws_artifact,
                    "left_loss": inference["left_loss_monthly_decimal"] * factor,
                    "right_loss": inference["right_loss_monthly_decimal"] * factor,
                    "delta": inference["estimate_monthly_decimal"] * factor,
                    "lower_one_sided": lower_bps,
                    "upper_one_sided": upper_bps,
                    "ci_lower": inference["ci_lower"] * factor
                    if inference["ci_lower"] is not None
                    else None,
                    "ci_upper": inference["ci_upper"] * factor
                    if inference["ci_upper"] is not None
                    else None,
                    "unit": "bps_per_month" if sample.endpoint == "pricing" else "euler_distance",
                }
            )
    return pd.DataFrame(rows)


def euler_component_table(
    results: Mapping[str, Any], sample: ComparisonSample | None, route: str
) -> pd.DataFrame:
    """Implement the `euler_component_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param sample: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if sample is None:
        return pd.DataFrame()
    rows = []
    weight = results[sample.models[0]].evaluation_weight
    labels = list(weight.columns)
    instruments = sorted(
        {
            str(label).split(":", 1)[1]
            for label in labels
            if ":" in str(label) and not str(label).startswith("rf:")
        }
    )
    for model in sample.models:
        frame = results[model].euler_moments.reindex(index=sample.months, columns=labels)
        average = frame.mean(axis=0)
        vector = np.asarray([average.get(column, np.nan) for column in labels], float)
        rows.append(
            {
                "route": route,
                "model": model,
                "component": "all",
                "instrument": "all",
                "n_months": int(len(sample.months)),
                "mean_moment": (float(np.nanmean(vector)) if np.isfinite(vector).any() else None),
                "distance": (
                    float(np.sqrt(max(0.0, vector @ weight.to_numpy() @ vector)))
                    if np.isfinite(vector).all()
                    else None
                ),
            }
        )
        for instrument in dict.fromkeys(["1", "q", *instruments]):
            columns = [
                label
                for label in labels
                if str(label).split(":", 1)[-1] == instrument
                or (instrument == "1" and str(label).startswith("rf:1"))
            ]
            if not columns:
                continue
            subset = frame[columns].to_numpy(float)
            rows.append(
                {
                    "route": route,
                    "model": model,
                    "component": "instrument_block",
                    "instrument": instrument,
                    "n_months": int(len(sample.months)),
                    "mean_moment": float(np.nanmean(subset)) if np.isfinite(subset).any() else None,
                    "distance": None,
                }
            )
    return pd.DataFrame(rows)


def influence_months(
    results: Mapping[str, Any], sample: ComparisonSample, left: str, right: str
) -> pd.DataFrame:
    """Implement the `influence_months` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param sample: Input argument used by this operation.
    :param left: Input argument used by this operation.
    :param right: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    left_frame = results[left].pricing_errors.reindex(index=sample.months, columns=sample.assets)
    right_frame = results[right].pricing_errors.reindex(index=sample.months, columns=sample.assets)
    full_left, full_right = _loss_bps(left_frame), _loss_bps(right_frame)
    rows = []
    for month in sample.months:
        keep = sample.months != month
        if keep.sum() < 3:
            continue
        lo = _loss_bps(left_frame.loc[keep])
        ro = _loss_bps(right_frame.loc[keep])
        rows.append(
            {
                "comparison_id": sample.comparison_id,
                "left_model": left,
                "right_model": right,
                "excluded_month": str(pd.Timestamp(month).date()),
                "left_loss_bps_month": lo,
                "right_loss_bps_month": ro,
                "delta_bps_month": lo - ro,
                "delta_change_bps_month": (lo - ro) - (full_left - full_right),
                "scope": "leave-one-out influence; never a replacement main estimate",
            }
        )
    return pd.DataFrame(rows)


def euler_influence_months(results, sample, left, right):
    """Paired leave-one-month-out mean and squared-distance influence."""
    if sample is None or len(sample.months) < 2:
        return pd.DataFrame()
    x = results[left].euler_moments.reindex(index=sample.months, columns=sample.assets).to_numpy()
    y = results[right].euler_moments.reindex(index=sample.months, columns=sample.assets).to_numpy()
    weight = results[left].evaluation_weight.to_numpy()
    means = [x.mean(0), y.mean(0)]
    squared = [float(v @ weight @ v) for v in means]
    leave = [(z.sum(0) - z) / (len(z) - 1) for z in (x, y)]
    loo_squared = [np.einsum("ti,ij,tj->t", z, weight, z) for z in leave]
    distances = [np.sqrt(np.maximum(v, 0)) for v in loo_squared]
    full_delta = np.sqrt(max(squared[0], 0)) - np.sqrt(max(squared[1], 0))
    return pd.DataFrame(
        dict(
            comparison_id=sample.comparison_id,
            sample_id=sample.sample_id,
            endpoint="euler",
            month=sample.months.astype(str),
            left_model=left,
            right_model=right,
            left_squared_distance=squared[0],
            right_squared_distance=squared[1],
            left_squared_distance_loo=loo_squared[0],
            right_squared_distance_loo=loo_squared[1],
            delta_distance_loo=distances[0] - distances[1],
            delta_distance_change=distances[0] - distances[1] - full_delta,
            left_mean_vector_change=np.linalg.norm(leave[0] - means[0], axis=1),
            right_mean_vector_change=np.linalg.norm(leave[1] - means[1], axis=1),
            scope="influence only; no deletion or parameter refitting",
        )
    )


def stability_monthly(results: Mapping[str, Any], route: str) -> pd.DataFrame:
    """Implement the `stability_monthly` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rows: list[dict[str, Any]] = []
    stages = {
        "beta_factor_design": "test_beta_factor_design",
        "donor_beta_design": "donor_beta_design",
        "donor_price_design": "donor_price_design",
        "sdf_design": "sdf_factor_design",
        "sdf_moment": "donor_sdf_moment_map",
        "sdf_augmented": "sdf_joint_moment_and_constraints",
        "test_exposure": "test_exposure",
        "fmb_design": "fmb_design",
    }
    for model, result in results.items():
        diagnostics = getattr(result, "diagnostics", None)
        if diagnostics is None:
            continue
        config = getattr(result, "config", None)
        ridge_by_stage = {
            "beta_factor_design": getattr(config, "beta_ridge", None),
            "donor_beta_design": getattr(config, "beta_ridge", None),
            "donor_price_design": getattr(config, "price_ridge", None),
            "sdf_design": getattr(config, "sdf_ridge", None),
            "sdf_moment": getattr(config, "sdf_ridge", None),
            "sdf_augmented": getattr(config, "sdf_ridge", None),
            "test_exposure": 0.0,
            "fmb_design": 0.0,
        }
        for month, row in diagnostics.iterrows():
            for prefix, stage in stages.items():
                ridge_field = (
                    "sdf_ridge"
                    if prefix.startswith("sdf")
                    else "price_ridge"
                    if prefix == "donor_price_design"
                    else "beta_ridge"
                    if prefix in {"beta_factor_design", "donor_beta_design"}
                    else None
                )
                rank = row.get(f"{prefix}_rank")
                if rank is None or (isinstance(rank, float) and not np.isfinite(rank)):
                    if not any(str(column).startswith(prefix) for column in diagnostics.columns):
                        continue
                if stage == "test_beta_factor_design":
                    status = "ok" if row.get("beta_test_ok") else "blocked"
                elif stage == "donor_beta_design":
                    status = "ok" if row.get("beta_donor_ok") else "blocked"
                elif stage == "donor_price_design":
                    status = "ok" if row.get("donor_price_ok") else "blocked"
                elif stage == "fmb_design":
                    status = (
                        "ok" if row.get("fmb_status") == "estimated" else str(row.get("fmb_status"))
                    )
                elif stage == "test_exposure":
                    status = "ok" if row.get("beta_test_ok") else "blocked"
                else:
                    status = "ok" if row.get("sdf_fit_status") == "fitted" else "unavailable"
                rows.append(
                    {
                        "route": route,
                        "model": model,
                        "month": str(pd.Timestamp(month).date()),
                        "estimator_stage": stage,
                        "matrix_name": prefix,
                        "n_rows": row.get(f"{prefix}_n_rows"),
                        "n_columns": row.get(f"{prefix}_n_columns"),
                        "rank": rank,
                        "column_nullity": row.get(f"{prefix}_column_nullity"),
                        "min_positive_singular": row.get(f"{prefix}_min_positive_singular"),
                        "full_column_rank": row.get(f"{prefix}_full_column_rank"),
                        "condition_positive_spectrum": row.get(
                            f"{prefix}_condition_positive_spectrum"
                        ),
                        "ridge": row.get(ridge_field, ridge_by_stage.get(prefix))
                        if ridge_field
                        else 0.0,
                        "effective_df": row.get(f"{prefix}_effective_df"),
                        "coefficient_norm": row.get("sdf_coefficient_norm")
                        if prefix.startswith("sdf")
                        else row.get("test_beta_coefficient_norm")
                        if prefix in {"beta_factor_design", "test_exposure"}
                        else row.get("donor_beta_coefficient_norm")
                        if prefix == "donor_beta_design"
                        else row.get("fmb_coefficient_norm")
                        if prefix == "fmb_design"
                        else row.get("donor_price_coefficient_norm"),
                        "output_scale": row.get("prediction_scale"),
                        "constraint_residual": row.get("sdf_rf_residual_max")
                        if prefix.startswith("sdf")
                        else None,
                        "solver_residual": row.get("sdf_kkt_residual")
                        if prefix.startswith("sdf")
                        else None,
                        "status": status,
                    }
                )
    return pd.DataFrame(rows)


def identification_monthly(results: Mapping[str, Any], route: str) -> pd.DataFrame:
    """Export one auditable identification row per model and origin month.

    The pricing endpoint has several distinct matrices.  A single condition
    number or the rank of a centred exposure matrix cannot stand in for all of
    them, so this table keeps donor-price, FMB, test exposure and SDF objects
    separate and records their actual dimensions, nullities and statuses.
    """
    rows: list[dict[str, Any]] = []
    for model, result in results.items():
        diagnostics = getattr(result, "diagnostics", None)
        if diagnostics is None or diagnostics.empty:
            continue
        factors = getattr(result, "factor_means", None)
        factor_count = int(factors.shape[1]) if isinstance(factors, pd.DataFrame) else None
        for month, diagnostic in diagnostics.iterrows():
            for endpoint, prefix, status in (
                ("donor_price", "donor_price_design", diagnostic.get("donor_price_ok")),
                ("test_exposure", "test_exposure", diagnostic.get("beta_test_ok")),
                ("fmb", "fmb_design", diagnostic.get("fmb_status")),
                ("sdf", "sdf_design", diagnostic.get("sdf_fit_status")),
                ("sdf_moment", "sdf_moment", diagnostic.get("sdf_history_ok")),
                ("sdf_augmented", "sdf_augmented", diagnostic.get("sdf_history_ok")),
            ):
                status_value = status
                if isinstance(status_value, (np.bool_, bool)):
                    status_value = "ok" if bool(status_value) else "blocked"
                rows.append(
                    {
                        "route": route,
                        "model": model,
                        "month": str(pd.Timestamp(month).date()),
                        "endpoint": endpoint,
                        "n_test_assets": diagnostic.get("n_assets_valid_prediction"),
                        "n_donor_assets": diagnostic.get("donor_price_assets"),
                        "n_factors": factor_count,
                        "n_rows": diagnostic.get(f"{prefix}_n_rows"),
                        "n_columns": diagnostic.get(f"{prefix}_n_columns"),
                        "rank": diagnostic.get(f"{prefix}_rank"),
                        "column_nullity": diagnostic.get(f"{prefix}_column_nullity"),
                        "condition_positive_spectrum": diagnostic.get(
                            f"{prefix}_condition_positive_spectrum"
                        ),
                        "ridge": diagnostic.get(
                            "price_ridge"
                            if endpoint == "donor_price"
                            else "beta_ridge"
                            if endpoint == "test_exposure"
                            else "sdf_ridge"
                        ),
                        "effective_df": diagnostic.get(f"{prefix}_effective_df"),
                        "parameter_count": diagnostic.get(
                            "sdf_parameters" if endpoint.startswith("sdf") else f"{prefix}_n_columns"
                        ),
                        "moment_count": diagnostic.get("sdf_moment_n_rows")
                        if endpoint.startswith("sdf")
                        else None,
                        "status": status_value,
                    }
                )
    return pd.DataFrame(rows)


def h3_fullnews_audit(
    results: Mapping[str, Any],
    samples: Mapping[str, ComparisonSample],
    pairs: pd.DataFrame,
    *,
    route: str,
    benchmark: str,
    tolerance: float,
) -> pd.DataFrame:
    """Implement the `h3_fullnews_audit` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param samples: Input argument used by this operation.
    :param pairs: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :param benchmark: Input argument used by this operation.
    :param tolerance: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    sample = samples.get("h3_fullnews_pricing")
    if sample is None:
        return pd.DataFrame()
    base, op, allnews = benchmark, benchmark + "_OP", benchmark + "_ALLNEWS"
    if allnews not in results:
        return pd.DataFrame(
            [
                {
                    "route": route,
                    "comparator": allnews,
                    "sample_id": sample.sample_id,
                    "status": "unavailable_missing_full_news_model",
                }
            ]
        )
    losses = {}
    for model in (base, op, allnews):
        if model not in results:
            continue
        frame = results[model].pricing_errors.reindex(index=sample.months, columns=sample.assets)
        losses[model] = (
            _loss_bps(frame)
            if len(sample.months) and np.isfinite(frame.to_numpy(float)).all()
            else None
        )
    delta_op_base = (
        losses[op] - losses[base]
        if losses.get(op) is not None and losses.get(base) is not None
        else None
    )
    delta_all_base = (
        losses[allnews] - losses[base]
        if losses.get(allnews) is not None and losses.get(base) is not None
        else None
    )
    delta_op_all = (
        losses[op] - losses[allnews]
        if losses.get(op) is not None and losses.get(allnews) is not None
        else None
    )
    match = pd.DataFrame()
    if len(pairs) and {"comparison_id", "left_model", "right_model"}.issubset(pairs.columns):
        match = pairs.loc[
            (pairs["comparison_id"] == "h3_fullnews_pricing")
            & (pairs["left_model"] == op)
            & (pairs["right_model"] == allnews)
        ]
    inference = match.iloc[0] if len(match) else None
    upper = None
    lower = None
    if inference is not None:
        candidate = inference.get("upper_one_sided_bps_month")
        upper = float(candidate) if candidate is not None and pd.notna(candidate) else None
        candidate = inference.get("lower_one_sided_bps_month")
        lower = float(candidate) if candidate is not None and pd.notna(candidate) else None
    margin = tolerance * 1e4
    if upper is not None and upper < margin:
        decision = "noninferior"
    elif lower is not None and lower > margin:
        decision = "loss_exceeds_margin"
    elif delta_op_all is not None and delta_op_all > margin:
        decision = "point_exceeds_margin_interval_inconclusive"
    else:
        decision = "noninferiority_not_established"
    return pd.DataFrame(
        [
            {
                "route": route,
                "comparison_id": "h3_fullnews_pricing",
                "comparator": allnews,
                "sample_id": sample.sample_id,
                "n_months": int(len(sample.months)),
                "n_assets": int(len(sample.assets)),
                "L_B_bps_month": losses.get(base),
                "L_OP_bps_month": losses.get(op),
                "L_ALLNEWS_bps_month": losses.get(allnews),
                "delta_op_base_bps_month": delta_op_base,
                "delta_all_base_bps_month": delta_all_base,
                "delta_op_all_bps_month": delta_op_all,
                "margin_bps_month": margin,
                "excess_over_margin_bps_month": (
                    None if delta_op_all is None else delta_op_all - margin
                ),
                "lower_one_sided_bps_month": lower,
                "upper_one_sided_bps_month": upper,
                "calendar_contiguous": sample.calendar_contiguous,
                "inference_scope": (
                    "conditional_on_saved_predictions_excludes_upstream_selection"
                    if inference is not None
                    else "unavailable"
                ),
                "calibration_status": "uncalibrated_no_coverage_claim",
                "formal_decision": "unavailable_uncalibrated",
                "pricing_component_status": decision,
                "complement_equivalence_status": "not_evaluated_in_this_module",
                "full_H3_status": "pricing_component_only_complement_pending",
                "comparator_identity_verified": bool(allnews in results),
                "unit": "bps_per_month; positive means left model worse",
            }
        ]
    )


def _representation_table(
    results: Mapping[str, Any], sample: ComparisonSample | None, route: str
) -> pd.DataFrame:
    """Implement the `_representation_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param sample: Input argument used by this operation.
    :param route: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if sample is None:
        return pd.DataFrame()
    rows = []
    for model in sample.models:
        frame = results[model].pricing_errors.reindex(index=sample.months, columns=sample.assets)
        if not len(sample.months):
            continue
        rows.append(
            {
                "route": route,
                "model": model,
                "sample_id": sample.sample_id,
                "n_months": int(len(sample.months)),
                "n_assets": int(len(sample.assets)),
                "pricing_loss_bps_month": _loss_bps(frame),
                "realized_forecast_rmse_bps_month": float(
                    1e4 * np.sqrt(np.mean(frame.to_numpy(float) ** 2))
                ),
                "descriptive_only": True,
            }
        )
    return pd.DataFrame(rows)


def _comparison_models(results: Mapping[str, Any], benchmark: str) -> dict[str, list[str]]:
    """Implement the `_comparison_models` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param results: Input argument used by this operation.
    :param benchmark: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    base, op, allnews = benchmark, benchmark + "_OP", benchmark + "_ALLNEWS"
    core = [model for model in ("FF3", base, op) if model in results]
    representation = [
        model
        for model in (
            base,
            op,
            benchmark + "_OPPCA",
            benchmark + "_WNEWS_PCA",
            benchmark + "_RANDOM",
            benchmark + "_DIRECTLIN",
            benchmark + "_DIRECTFIN",
            benchmark + "_LINEAR_K",
            benchmark + "_FINITE_K",
            benchmark + "_DIRECTRESP",
        )
        if model in results
    ]
    specs = {
        "core_pricing": core,
        "op_vs_base_pricing": [model for model in (base, op) if model in results],
        "h3_fullnews_pricing": [model for model in (op, allnews) if model in results],
        "representation_pricing": representation,
        "core_euler": [model for model in (base, op) if model in results],
        "h3_fullnews_euler": [model for model in (op, allnews) if model in results],
        "full_menu_availability": list(results),
    }
    return {key: value for key, value in specs.items() if len(value) >= 2}


def write_pricing_audit(
    output: str | Path,
    *,
    route: str,
    results: Mapping[str, Any],
    benchmark: str,
    evaluation_start: Any,
    evaluation_end: Any,
    tolerance: float = 0.0005,
    block_length: int = 12,
    n_bootstrap: int = 499,
    seed: int = 42,
    phase: str = "validation",
    run_id: str | None = None,
    calibration: dict | None = None,
    interval_method: str = "basic_centered",
    allow_noncontiguous: bool = False,
    return_pairs: bool = False,
    return_tables: bool = False,
) -> (
    dict[str, Any]
    | tuple[dict[str, Any], pd.DataFrame]
    | tuple[dict[str, Any], dict[str, pd.DataFrame]]
):
    """Write the canonical comparison files declared by the pricing protocol."""
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    completed_outputs = (
        destination / "audit_summary.json",
        destination / "comparison_manifest.json",
        destination / "paired_losses.csv",
        destination / "h3_fullnews_audit.csv",
    )
    if all(path.is_file() for path in completed_outputs):
        summary = json.loads((destination / "audit_summary.json").read_text(encoding="utf-8"))
        pairs = pd.read_csv(destination / "paired_losses.csv", engine="python")
        h3 = pd.read_csv(destination / "h3_fullnews_audit.csv", engine="python")
        if return_tables:
            return summary, {"paired_losses": pairs, "h3_fullnews_audit": h3}
        return (summary, pairs) if return_pairs else summary
    models_by_comparison = _comparison_models(results, benchmark)
    samples: dict[str, ComparisonSample] = {}
    unavailable: dict[str, str] = {}
    for comparison_id, models in models_by_comparison.items():
        if comparison_id == "full_menu_availability":
            endpoint = "pricing"
            require_weight = False
        elif comparison_id.endswith("_euler"):
            endpoint = "euler"
            require_weight = True
        else:
            endpoint = "pricing"
            require_weight = False
        try:
            samples[comparison_id] = resolve_comparison(
                results,
                comparison_id,
                endpoint,
                models,
                evaluation_start=evaluation_start,
                evaluation_end=evaluation_end,
                require_shared_weight=require_weight,
            )
        except (KeyError, ValueError) as error:
            unavailable[comparison_id] = str(error)
    op_name = benchmark + "_OP"
    for model in results:
        if model in {benchmark, op_name}:
            continue
        key = "representation_" + model + "_pricing"
        samples[key] = resolve_comparison(
            results,
            key,
            "pricing",
            [op_name, model],
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
        )
    samples_frame = pd.DataFrame([sample.as_dict() for sample in samples.values()])
    if len(samples_frame):
        samples_frame = samples_frame.drop(columns=["months", "assets"])
    samples_frame.to_csv(destination / "comparison_samples.csv", index=False)
    manifest = {
        "route": route,
        "phase": phase,
        "run_id": run_id,
        "benchmark_name": benchmark,
        "comparison_ids": COMPARISON_IDS,
        "samples": {key: sample.as_dict() for key, sample in samples.items()},
        "unavailable": unavailable,
        "models_by_comparison": models_by_comparison,
        "inference_scope": "conditional_on_saved_predictions_excludes_upstream_selection",
        "calibration_status": "uncalibrated_no_coverage_claim",
        "evaluation_range": [str(evaluation_start), str(evaluation_end)],
        "timeline_scope": "evaluation calendar only; not an earlier-history first-fit audit",
        "weights": {
            "block_length": block_length,
            "n_resamples": n_bootstrap,
            "seed": seed,
            "margin_bps_month": tolerance * 1e4,
            "interval_method": interval_method,
            "allow_noncontiguous": allow_noncontiguous,
        },
    }
    write_json(destination / "comparison_manifest.json", manifest)
    ledger_frames = []
    for comparison_id, sample in samples.items():
        ledger_frames.append(
            availability_ledger(
                results,
                route=route,
                comparison_id=comparison_id,
                endpoint=sample.endpoint,
                models=sample.models,
                months=_restrict(
                    results[sample.models[0]].pricing_errors.index, evaluation_start, evaluation_end
                ),
            )
        )
    for comparison_id, reason in unavailable.items():
        if comparison_id not in models_by_comparison:
            continue
        models = models_by_comparison[comparison_id]
        blocked = availability_ledger(
            results,
            route=route,
            comparison_id=comparison_id,
            endpoint="distance" if comparison_id.endswith("_euler") else "pricing",
            models=models,
            months=pd.period_range(evaluation_start, evaluation_end, freq="M").to_timestamp("M"),
        )
        blocked["status"] = "blocked"
        blocked["comparison_block"] = reason
        ledger_frames.append(blocked)
    ledger = pd.concat(ledger_frames, ignore_index=True) if ledger_frames else pd.DataFrame()
    ledger.to_csv(destination / "availability_ledger.csv", index=False)
    first = first_eligible_months(ledger)
    histories = []
    for model, fitted in results.items():
        history = getattr(fitted, "history_eligibility", None)
        if history is None or history.empty:
            continue
        histories.append(history.assign(model=model).reset_index(names="realized_month"))
        for ix, record in first[first.model == model].iterrows():
            if record.endpoint == "pricing":
                eligible = history.pricing_history_eligible
            else:
                eligible = history.sdf_history_eligible
                if record.endpoint == "distance":
                    eligible &= history.W0_history_eligible
            legal = history.index[eligible]
            first.loc[ix, "first_candidate"] = str(history.index[0].date())
            first.loc[ix, "first_eligible"] = str(legal[0].date()) if len(legal) else None
            first.loc[ix, "eligibility_scope"] = "full_calendar_necessary_history_counts"
            first.loc[ix, "success_scope"] = "actual_fits_in_declared_evaluation_calendar"
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(
            destination / "history_eligibility.csv", index=False
        )
    first.to_csv(destination / "first_eligible_months.csv", index=False)
    pairs_path = destination / "paired_losses.csv"
    if pairs_path.is_file():
        pairs = pd.read_csv(pairs_path, engine="python")
    else:
        pairs = paired_loss_table(
            results,
            samples,
            route=route,
            benchmark=benchmark,
            tolerance=tolerance,
            block_length=block_length,
            n_bootstrap=n_bootstrap,
            seed=seed,
            draws_output=destination / "paired_draws",
            interval_method=interval_method,
            allow_noncontiguous=allow_noncontiguous,
        )
    from ..core.protocol import calibration_permission

    for ix, row in pairs.iterrows():
        plan = (calibration or {}).get("plan", {})
        authorized = (
            row.endpoint == "pricing"
            and not allow_noncontiguous
            and calibration_permission(
                calibration,
                endpoint="pricing_loss",
                scope="conditional_on_saved_predictions_excludes_upstream_selection",
            )
            and row.n_months in plan.get("lengths", [])
            and row.n_assets == plan.get("assets")
            and block_length in plan.get("block_lengths", [])
            and calibration.get("interval_method") == interval_method
            and n_bootstrap == calibration.get("bootstrap_resamples")
            and row.get("interval_status") == "available"
        )
        if authorized:
            pairs.loc[ix, "formal_decision"] = row.decision_status
            pairs.loc[ix, "calibration_status"] = "passed_declared_residual_DGP_scope_only"
    pairs.to_csv(pairs_path, index=False)
    stability_path = destination / "stability_monthly.csv"
    stability = (
        pd.read_csv(stability_path, engine="python") if stability_path.is_file() else stability_monthly(results, route)
    )
    if not stability_path.is_file():
        stability.to_csv(stability_path, index=False)
    identification_path = destination / "identification.csv"
    identification = (
        pd.read_csv(identification_path, engine="python")
        if identification_path.is_file()
        else identification_monthly(results, route)
    )
    if not identification_path.is_file():
        identification.to_csv(identification_path, index=False)
    if len(ledger):
        ledger[
            [
                column
                for column in (
                    "route",
                    "comparison_id",
                    "model",
                    "realized_month",
                    "origin_month",
                    "endpoint",
                    "status",
                    "first_block",
                    "reason_codes",
                )
                if column in ledger.columns
            ]
        ].to_csv(destination / "input_gap_ledger.csv", index=False)
    if len(stability):
        stability.groupby(["route", "model", "estimator_stage", "matrix_name"]).agg(
            months=("month", "count"),
            minimum_rank=("rank", "min"),
            maximum_column_nullity=("column_nullity", "max"),
            maximum_condition=("condition_positive_spectrum", "max"),
            maximum_coefficient_norm=("coefficient_norm", "max"),
            maximum_solver_residual=("solver_residual", "max"),
        ).reset_index().to_csv(destination / "stability_summary.csv", index=False)
        stability[["route", "model", "month", "estimator_stage", "ridge", "effective_df"]].to_csv(
            destination / "regularization_paths.csv", index=False
        )
    euler_frames = []
    for comparison_id in ("core_euler", "h3_fullnews_euler"):
        euler_frames.append(euler_component_table(results, samples.get(comparison_id), route))
    populated = [frame for frame in euler_frames if len(frame)]
    if populated:
        pd.concat(populated, ignore_index=True).to_csv(
            destination / "euler_components.csv", index=False
        )
    influence_frames = []
    for comparison_id, comparator in (
        ("op_vs_base_pricing", benchmark),
        ("h3_fullnews_pricing", benchmark + "_ALLNEWS"),
    ):
        sample = samples.get(comparison_id)
        if sample is not None and len(sample.months) > 1:
            influence_frames.append(
                influence_months(results, sample, benchmark + "_OP", comparator).assign(
                    endpoint="pricing"
                )
            )
    for comparison_id, comparator in (
        ("core_euler", benchmark),
        ("h3_fullnews_euler", benchmark + "_ALLNEWS"),
    ):
        frame = euler_influence_months(
            results, samples.get(comparison_id), benchmark + "_OP", comparator
        )
        if len(frame):
            influence_frames.append(frame)
    if influence_frames:
        pd.concat(influence_frames, ignore_index=True).to_csv(
            destination / "influence_months.csv", index=False
        )
    h3_path = destination / "h3_fullnews_audit.csv"
    h3 = (
        pd.read_csv(h3_path, engine="python")
        if h3_path.is_file()
        else h3_fullnews_audit(
            results,
            samples,
            pairs,
            route=route,
            benchmark=benchmark,
            tolerance=tolerance,
        )
    )
    if len(h3):
        own = pairs[(pairs.comparison_id == "h3_fullnews_pricing")]
        if len(own) and own.iloc[0].get("formal_decision") != "unavailable_uncalibrated":
            h3["formal_decision"] = own.iloc[0].formal_decision
            h3["calibration_status"] = own.iloc[0].calibration_status
    h3.to_csv(h3_path, index=False)
    _representation_table(results, samples.get("representation_pricing"), route).to_csv(
        destination / "representation_results.csv", index=False
    )
    summary = {
        "route": route,
        "n_comparisons": len(samples),
        "unavailable": unavailable,
        "samples": {key: sample.sample_id for key, sample in samples.items()},
        "paired_rows": int(len(pairs)),
        "h3_status": None if h3.empty else h3.iloc[0].get("full_H3_status"),
        "notes": [
            "Full-menu intersections are coverage diagnostics only.",
            "Pricing and Euler samples are aligned separately.",
            "Intervals condition on saved predictions and exclude upstream selection.",
        ],
    }
    write_json(destination / "audit_summary.json", summary)
    if return_tables:
        return summary, {
            "paired_losses": pairs,
            "h3_fullnews_audit": h3,
        }
    return (summary, pairs) if return_pairs else summary


def load_saved_results(results_dir: str | Path) -> dict[str, SimpleNamespace]:
    """Load every saved ``PricingResult`` directory without re-estimating."""
    root = Path(results_dir) / "pricing"
    if not root.is_dir():
        raise FileNotFoundError(f"Saved pricing directory not found: {root}")
    loaded: dict[str, SimpleNamespace] = {}
    frames = (
        "predictions",
        "realized_returns",
        "riskfree",
        "pricing_errors",
        "euler_moments",
        "fmb_lambdas",
        "donor_lambdas",
        "sdf_parameters",
        "diagnostics",
        "factor_means",
        "evaluation_weight",
        "distance_components",
    )
    month_frames = {
        "predictions",
        "realized_returns",
        "riskfree",
        "pricing_errors",
        "euler_moments",
        "fmb_lambdas",
        "donor_lambdas",
        "sdf_parameters",
        "factor_means",
    }
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        payload: dict[str, Any] = {}
        for name in frames:
            path = directory / f"{name}.csv"
            if not path.is_file():
                continue
            frame = pd.read_csv(path, engine="python")
            index_column = frame.columns[0]
            if name == "diagnostics":
                frame[index_column] = pd.to_datetime(frame[index_column])
                frame = frame.set_index(index_column)
            elif name in month_frames:
                frame[index_column] = pd.to_datetime(frame[index_column], errors="coerce")
                frame = frame.set_index(index_column)
                frame.index.name = "month"
                frame = frame.apply(pd.to_numeric, errors="coerce")
            else:
                frame = frame.set_index(index_column)
            payload[name] = frame
        for name in ("sdf_values",):
            path = directory / f"{name}.csv"
            if path.is_file():
                series = pd.read_csv(path, engine="python")
                series[series.columns[0]] = pd.to_datetime(series[series.columns[0]])
                payload[name] = series.set_index(series.columns[0]).iloc[:, 0]
        summary_path = directory / "pricing_summary.json"
        if summary_path.is_file():
            content = json.loads(summary_path.read_text())
            payload["summary"] = content.get("summary", {})
            payload["config"] = SimpleNamespace(**content.get("config", {}))
        loaded[directory.name] = SimpleNamespace(**payload)
    return loaded
