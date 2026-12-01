"""Known-target dependent residual experiments, boundary size and interval coverage.

An empirical bootstrap draw is not an independent DGP repetition. This driver
keeps those counts separate and never promotes smoke repetitions to permission
for a formal claim. Failed fits remain in the attempted-repetition denominator.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import ensure_resume_contract
from ..core.runtime import replace_file_with_retry, write_json
from .inference import monte_carlo_rate, paired_joint_mean_inference, paired_pricing_basic_inference


@dataclass(frozen=True)
class CalibrationPlan:
    """Structured record or service object for the CalibrationPlan stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    lengths: tuple[int, ...] = (120, 48, 44, 180)
    assets: int = 25
    deltas_bps: tuple[float, ...] = (0.0, 4.5, 5.0, 5.5, 10.0)
    means_bps: tuple[float, ...] = (0.0, 1.0, 30.0)
    ar: float = 0.3
    cross_correlation: float = 0.5
    residual_volatility: float = 0.02
    repetitions: int = 1000
    resamples: int = 4999
    block_lengths: tuple[int, ...] = (6, 12, 18)
    margin_bps: float = 5.0
    seed: int = 42
    interval_method: str = "basic_centered"
    max_size: float = 0.075
    min_coverage: float = 0.925

    def validate(self):
        """Implement the `validate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        if self.repetitions < 1 or self.resamples < 19 or self.assets < 1:
            raise ValueError("Positive DGP counts, assets and >=19 bootstrap draws required")
        if abs(self.ar) >= 1 or not 0 <= self.cross_correlation < 1:
            raise ValueError("Stationary AR and valid cross-sectional correlation required")
        if self.interval_method not in {"basic_centered", "joint_mean_norm_bounds"}:
            raise ValueError("Unknown registered interval method")
        if any(n < 3 for n in self.lengths) or any(b < 1 for b in self.block_lengths):
            raise ValueError("Positive calendar and block lengths required")
        if not 0 < self.max_size < 0.5 or not 0.5 < self.min_coverage < 1:
            raise ValueError("Invalid Monte Carlo acceptance thresholds")


def generate_residuals(
    *,
    n,
    assets,
    left_mean,
    right_mean,
    rng,
    ar=0.3,
    correlation=0.5,
    volatility=0.02,
    heteroskedastic=False,
):
    """Implement the `generate_residuals` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param n: Input argument used by this operation.
    :param assets: Input argument used by this operation.
    :param left_mean: Input argument used by this operation.
    :param right_mean: Input argument used by this operation.
    :param rng: Input argument used by this operation.
    :param ar: Input argument used by this operation.
    :param correlation: Input argument used by this operation.
    :param volatility: Input argument used by this operation.
    :param heteroskedastic: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    burn = 300
    shared = rng.normal(size=(n + burn, 1))
    common = np.sqrt(correlation) * shared + np.sqrt(1 - correlation) * rng.normal(
        size=(n + burn, assets)
    )
    left_innovations = np.sqrt(0.8) * common + np.sqrt(0.2) * rng.normal(size=common.shape)
    right_innovations = np.sqrt(0.8) * common + np.sqrt(0.2) * rng.normal(size=common.shape)
    if heteroskedastic:
        scale = np.exp(0.3 * np.sin(np.arange(n + burn) / 17))[:, None]
        left_innovations *= scale
        right_innovations *= scale
    left, right = np.zeros_like(common), np.zeros_like(common)
    for t in range(1, len(common)):
        left[t] = ar * left[t - 1] + np.sqrt(1 - ar**2) * volatility * left_innovations[t]
        right[t] = ar * right[t - 1] + np.sqrt(1 - ar**2) * volatility * right_innovations[t]
    return left[burn:] + left_mean, right[burn:] + right_mean


def _run_calibration_case(case, design, plan, checkpoint_path=None):
    """Implement the `_run_calibration_case` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param case: Input argument used by this operation.
    :param design: Input argument used by this operation.
    :param plan: Input argument used by this operation.
    :param checkpoint_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    records = []
    saved = {}
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        old = pd.read_csv(checkpoint_path)
        saved = {int(row["replicate"]): row for row in old.to_dict("records") if row.get("status") == "ok"}
    n, base, delta, heteroskedastic, block = (
        design[k] for k in ("n", "base", "delta", "heteroskedastic", "block")
    )
    for repetition in range(plan.repetitions):
        if repetition in saved:
            records.append(saved[repetition])
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    plan.seed,
                    n,
                    int(base * 100),
                    int(delta * 100),
                    int(heteroskedastic),
                    repetition,
                    660,
                ]
            )
        )
        left, right = generate_residuals(
            n=n,
            assets=plan.assets,
            left_mean=(base + delta) / 1e4,
            right_mean=base / 1e4,
            rng=rng,
            ar=plan.ar,
            correlation=plan.cross_correlation,
            volatility=plan.residual_volatility,
            heteroskedastic=heteroskedastic,
        )
        row = dict(
            case=case,
            n_months=n,
            baseline_bps=base,
            true_delta_bps=delta,
            heteroskedastic=heteroskedastic,
            block_length=block,
            replicate=repetition,
        )
        try:
            method = (
                paired_pricing_basic_inference
                if plan.interval_method == "basic_centered"
                else paired_joint_mean_inference
            )
            inference = method(
                left,
                right,
                dates=pd.period_range("2000-01", periods=n, freq="M").to_timestamp("M"),
                block_length=block,
                tolerance=plan.margin_bps / 1e4,
                n_bootstrap=plan.resamples,
                seed=plan.seed + repetition,
            )
            available = inference["ci_lower"] is not None
            row.update(
                status="ok" if available else inference["interval_status"],
                covered=(inference["ci_lower"] <= delta / 1e4 <= inference["ci_upper"])
                if available
                else None,
                noninferiority_rejected=(
                    inference["upper_one_sided"] < plan.margin_bps / 1e4
                )
                if available
                else None,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            row.update(status="failed", error=str(exc))
        records.append(row)
        if checkpoint_path is not None:
            _write_case(Path(checkpoint_path), pd.DataFrame(records + [value for key, value in saved.items() if key > repetition]))
    return pd.DataFrame(records)


def _write_case(path, frame):
    """Implement the `_write_case` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param frame: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(temporary, index=False)
        replace_file_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _case_is_complete(path, repetitions):
    """Implement the `_case_is_complete` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param repetitions: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if not path.is_file():
        return False
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return False
    return bool(
        len(frame) == repetitions
        and {"replicate", "status"}.issubset(frame.columns)
        and set(frame["replicate"].astype(int)) == set(range(repetitions))
        and frame["status"].eq("ok").all()
    )


def calibration_cases(plan):
    """Return the registered full Cartesian design in stable case order."""
    return [
        dict(n=n, base=base, delta=delta, heteroskedastic=heteroskedastic, block=block)
        for n, base, delta, heteroskedastic, block in product(
            plan.lengths,
            plan.means_bps,
            plan.deltas_bps,
            (False, True),
            plan.block_lengths,
        )
    ]


def run_calibration(output, plan=CalibrationPlan(), *, workers=8):
    """Implement the `run_calibration` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :param plan: Input argument used by this operation.
    :param workers: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    plan.validate()
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    ensure_resume_contract(root, seed=plan.seed, data_inputs={})
    completed_manifest = root / "calibration_manifest.json"
    completed_summary = root / "calibration.csv"
    cases = calibration_cases(plan)
    if completed_manifest.is_file() and completed_summary.is_file():
        saved = json.loads(completed_manifest.read_text())
        summary = pd.read_csv(completed_summary)
        if (
            "failed" in summary
            and "attempted" in summary
            and summary["failed"].eq(0).all()
            and len(summary) == len(cases)
            and summary["attempted"].eq(plan.repetitions).all()
        ):
            return saved
    design = pd.DataFrame(
        [
            {
                "case": case,
                "n_months": item["n"],
                "baseline_bps": item["base"],
                "true_delta_bps": item["delta"],
                "heteroskedastic": item["heteroskedastic"],
                "block_length": item["block"],
            }
            for case, item in enumerate(cases, 1)
        ]
    )
    design.to_csv(root / "calibration_design.csv", index=False)
    write_json(
        root / "power_extension_contract.json",
        {
            "status": "post_run_analysis_not_executed",
            "pipeline_gate": False,
            "case_pattern": "case_*.csv",
            "design_file": "calibration_design.csv",
            "required_columns": [
                "case",
                "n_months",
                "baseline_bps",
                "true_delta_bps",
                "heteroskedastic",
                "block_length",
                "replicate",
                "status",
                "covered",
                "noninferiority_rejected",
            ],
            "outcome_for_future_power_analysis": "noninferiority_rejected",
            "truth_columns": ["true_delta_bps", "baseline_bps"],
            "note": "Power is an optional post-run analysis and is not evaluated by this pipeline.",
        },
    )
    pending = [
        (case, item)
        for case, item in enumerate(cases, 1)
        if not _case_is_complete(root / f"case_{case:04d}.csv", plan.repetitions)
    ]
    if workers == 1:
        for case, item in pending:
            _write_case(
                root / f"case_{case:04d}.csv",
                _run_calibration_case(case, item, plan, root / f"case_{case:04d}.csv"),
            )
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_run_calibration_case, case, item, plan, root / f"case_{case:04d}.csv"): (case, item)
                for case, item in pending
            }
            for future in as_completed(futures):
                case, _ = futures[future]
                _write_case(root / f"case_{case:04d}.csv", future.result())
    frame = pd.concat(
        [pd.read_csv(root / f"case_{case:04d}.csv") for case in range(1, len(cases) + 1)],
        ignore_index=True,
    )
    summaries = []
    for key, group in frame.groupby(
        ["case", "n_months", "baseline_bps", "true_delta_bps", "heteroskedastic", "block_length"]
    ):
        row = dict(
            zip(
                [
                    "case",
                    "n_months",
                    "baseline_bps",
                    "true_delta_bps",
                    "heteroskedastic",
                    "block_length",
                ],
                key,
            )
        )
        row.update(attempted=len(group), failed=int(group.status.ne("ok").sum()))
        for field in ("covered", "noninferiority_rejected"):
            outcomes = group[field].dropna().astype(bool)
            if len(outcomes):
                row.update(
                    {
                        field + "_" + k: v
                        for k, v in monte_carlo_rate(int(outcomes.sum()), len(outcomes)).items()
                    }
                )
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "calibration.csv", index=False)
    boundary = summary[summary.true_delta_bps >= plan.margin_bps]
    size_pass = bool(
        len(boundary)
        and boundary.get(
            "noninferiority_rejected_wilson_upper", pd.Series(np.nan, index=boundary.index)
        )
        .le(plan.max_size)
        .all()
    )
    coverage_pass = bool(
        len(summary)
        and summary.get("covered_wilson_lower", pd.Series(np.nan, index=summary.index))
        .ge(plan.min_coverage)
        .all()
    )
    complete = bool(
        summary.failed.eq(0).all() and plan.repetitions >= 1000 and plan.resamples >= 4999
    )
    manifest = dict(
        status="passed" if complete and size_pass and coverage_pass else "not_passed",
        endpoint="pricing_loss",
        inference_scope="conditional_on_saved_predictions_excludes_upstream_selection",
        independent_dgp_repetitions=plan.repetitions,
        bootstrap_resamples=plan.resamples,
        size_passed=size_pass,
        coverage_passed=coverage_pass,
        plan=asdict(plan),
        case_design="full_cartesian_product",
        case_count=len(cases),
        execution_workers=workers,
        interval_method=plan.interval_method,
        acceptance_rule="Wilson upper size <= max_size AND Wilson lower coverage >= min_coverage; every registered case; zero failed/unsupported repetitions; power excluded from the pipeline gate",
        generated_pipeline_calibration=False,
        limitations="This calibrates the declared residual processes only; no economic bridge or generated-chain permission. Power is reserved for optional post-run analysis.",
    )
    write_json(root / "calibration_manifest.json", manifest)
    return manifest


def calibrate_estimator(
    sampler,
    estimator,
    truth,
    *,
    output,
    scenarios,
    repetitions=1000,
    seed=42,
    required_stages=(),
    max_size=0.075,
    min_coverage=0.925,
):
    """Calibrate a declared generated estimator against an independent oracle.

    sampler(scenario,rng) creates a fresh world; truth(world) returns a scalar
    target and oracle numerical error; estimator(world,rng) returns estimate,
    lower, upper, rejection and reestimated_stages. An unavailable pseudo-truth
    raises an error rather than being replaced by an economic zero-price label.
    The caller controls nested-bootstrap budgets explicitly.
    """
    root = Path(output)
    ensure_resume_contract(root, seed=seed, data_inputs={})
    completed = root / "calibration_manifest.json"
    summary_path = root / "calibration.csv"
    replicates_path = root / "generated_calibration_replicates.csv"
    if completed.is_file() and summary_path.is_file() and replicates_path.is_file():
        saved_summary = pd.read_csv(summary_path)
        saved_replicates = pd.read_csv(replicates_path)
        expected = {(str(scenario), repetition) for scenario in scenarios for repetition in range(repetitions)}
        available = {
            (str(row["scenario"]), int(row["replicate"]))
            for row in saved_replicates.to_dict("records")
            if row.get("status") == "ok"
        }
        if (
            "failed" in saved_summary
            and saved_summary["failed"].eq(0).all()
            and expected.issubset(available)
        ):
            return saved_summary
    rows = []
    for scenario_id, scenario in enumerate(scenarios):
        for repetition in range(repetitions):
            checkpoint = root / f"{scenario_id:02d}_{repetition:05d}.json"
            if checkpoint.is_file():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                if saved.get("status") == "ok":
                    rows.append(saved)
                    continue
            row = dict(scenario=scenario, replicate=repetition, status="failed")
            try:
                world = sampler(
                    scenario,
                    np.random.default_rng(
                        np.random.SeedSequence([seed, scenario_id, repetition, 1])
                    ),
                )
                target = truth(world)
                if not {"value", "oracle_error", "target_id", "truth_source"}.issubset(target):
                    raise ValueError("An independently identified estimator target is required")
                fitted = estimator(
                    world,
                    np.random.default_rng(
                        np.random.SeedSequence([seed, scenario_id, repetition, 2])
                    ),
                )
                if not set(required_stages).issubset(fitted.get("reestimated_stages", [])):
                    raise ValueError("Generated-chain calibration omitted registered stages")
                values = [fitted.get(k) for k in ("estimate", "lower", "upper")]
                if not all(v is not None and np.isfinite(v) for v in values):
                    raise ValueError("No finite interval for the declared estimator target")
                reference, error = target["value"], target["oracle_error"]
                if not (
                    np.isfinite(reference)
                    and np.isfinite(error)
                    and error >= 0
                    and fitted["lower"] <= fitted["upper"]
                ):
                    raise ValueError("Invalid oracle target, numerical error or interval ordering")
                covered = (
                    fitted["lower"] <= reference - error and reference + error <= fitted["upper"]
                )
                row.update(
                    status="ok",
                    target_id=target["target_id"],
                    truth=reference,
                    oracle_error=error,
                    estimate=fitted["estimate"],
                    lower=fitted["lower"],
                    upper=fitted["upper"],
                    covered=covered,
                    rejected=bool(fitted.get("rejected", False)),
                    null_world=bool(target.get("null_world", False)),
                    squared_error=(fitted["estimate"] - reference) ** 2,
                    bias=fitted["estimate"] - reference,
                )
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                row["error"] = str(exc)
            rows.append(row)
            write_json(checkpoint, row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "generated_calibration_replicates.csv", index=False)
    summaries = []
    for scenario, group in frame.groupby("scenario"):
        good = group[group.status == "ok"]
        row = dict(
            scenario=scenario,
            attempted=len(group),
            effective=len(good),
            failed=int(group.status.ne("ok").sum()),
        )
        if len(good):
            row.update(bias=float(good.bias.mean()), rmse=float(np.sqrt(good.squared_error.mean())))
            row.update(
                {
                    "coverage_" + k: v
                    for k, v in monte_carlo_rate(int(good.covered.sum()), len(good)).items()
                }
            )
            null = good[good.null_world]
            alternative = good[~good.null_world]
            for label, subset in (("size", null), ("power", alternative)):
                if len(subset):
                    row.update(
                        {
                            label + "_" + k: v
                            for k, v in monte_carlo_rate(
                                int(subset.rejected.sum()), len(subset)
                            ).items()
                        }
                    )
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "calibration.csv", index=False)
    supported = bool(len(summary) and summary.failed.eq(0).all() and repetitions >= 1000)
    size_rows = (
        summary.dropna(subset=["size_wilson_upper"])
        if "size_wilson_upper" in summary
        else pd.DataFrame()
    )
    alternative_rows = (
        summary.dropna(subset=["power_rate"]) if "power_rate" in summary else pd.DataFrame()
    )
    size_pass = bool(len(size_rows) and size_rows.size_wilson_upper.le(max_size).all())
    coverage_pass = bool(
        "coverage_wilson_lower" in summary and summary.coverage_wilson_lower.ge(min_coverage).all()
    )
    write_json(
        root / "calibration_manifest.json",
        dict(
            status="passed"
            if supported and size_pass and coverage_pass and len(alternative_rows)
            else "not_passed",
            generated_pipeline_calibration=True,
            independent_dgp_repetitions=repetitions,
            required_stages=list(required_stages),
            failures_retained=True,
            target_ids=sorted(frame.target_id.dropna().unique()) if "target_id" in frame else [],
            null_and_alternative_covered=bool(len(size_rows) and len(alternative_rows)),
            minimum_repetitions_per_dgp=repetitions,
            size_controls_passed=size_pass,
            coverage_controls_passed=coverage_pass,
            acceptance=dict(max_size=max_size, min_coverage=min_coverage),
        ),
    )
    return pd.DataFrame(summaries)
