"""Level-two re-estimation, conditional on a verified new upstream run.

A fitted conditional log-return model and common calendar-position dependent
wild multipliers generate donor/test returns jointly. Factors, states, missing
masks, source basis and selection are fixed. Every replicate refits beta, donor
risk prices, SDFs and enabled past-only tuning. This is a model-dependent
sensitivity, never a calibrated full-generated-chain interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import digest, ensure_resume_contract, frame_digest
from ..core.runtime import write_json
from ..models.pricing import PricingConfig, evaluate_pricing, pricing_loss
from .pricing_audit import resolve_comparison


def _read(path):
    """Implement the `_read` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = pd.read_csv(path, index_col=0)
    x.index = pd.PeriodIndex(x.index, freq="M")
    if x.index.has_duplicates or not x.index.is_monotonic_increasing:
        raise ValueError("Bootstrap inputs need unique chronological months")
    return x


def verified_inputs(root):
    """Implement the `verified_inputs` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param root: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(root)
    run = json.loads((root / "run_manifest.json").read_text())
    if run.get("status") != "completed":
        raise ValueError("Use a completed upstream run")
    relative = [
        "configuration.json",
        "summary.json",
        "pricing_audit/paired_losses.csv",
        "pricing_audit/comparison_manifest.json",
    ]
    relative += [
        "pricing_inputs/" + n + ".csv"
        for n in ("donor_excess", "test_excess", "rf", "origin_state")
    ]
    relative += [p.relative_to(root).as_posix() for p in (root / "factor_inputs").glob("*.csv")]
    for name in relative:
        path = root / name
        if not path.is_file():
            raise ValueError("Source-run input is absent or changed: " + name)
    return run


def _conditional_model(returns, predictors, *, ridge=0.01):
    """Implement the `_conditional_model` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param returns: Input argument used by this operation.
    :param predictors: Input argument used by this operation.
    :param ridge: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = predictors.to_numpy(float)
    xmean = np.nanmean(x, axis=0)
    xsd = np.nanstd(x, axis=0)
    finite_factor = np.isfinite(x).all(1)
    scaled = (np.where(np.isfinite(x), x, xmean) - xmean) / np.maximum(xsd, 1e-12)
    y = returns.to_numpy(float)
    observed = np.isfinite(y)
    if (y[observed] <= -1).any():
        raise ValueError("Conditional log-return model needs positive gross returns")
    fitted, residual = np.zeros_like(y), np.zeros_like(y)
    for j in range(y.shape[1]):
        mask = observed[:, j] & finite_factor
        if mask.sum() < 12:
            raise ValueError("Too few jointly observed months in the downstream sampler")
        xx, yy = scaled[mask], np.log1p(y[mask, j])
        xm, ym = xx.mean(0), yy.mean()
        xc, yc = xx - xm, yy - ym
        # Dual solve handles complete news when p exceeds monthly history.
        slopes = xc.T @ np.linalg.solve(xc @ xc.T + ridge * len(xc) * np.eye(len(xc)), yc)
        mean = ym + (scaled - xm) @ slopes
        fitted[:, j] = mean
        residual[mask, j] = np.log1p(y[mask, j]) - mean[mask]
    return fitted, residual, observed


def run_downstream_bootstrap(source, output, *, repetitions=500, block_length=12, seed=42):
    """Implement the `run_downstream_bootstrap` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param source: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param repetitions: Input argument used by this operation.
    :param block_length: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if repetitions < 1 or block_length < 1:
        raise ValueError("Positive replicate count and dependence block length required")
    root, target = Path(source), Path(output)
    source_run = verified_inputs(root)
    config = json.loads((root / "configuration.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    points = pd.read_csv(root / "pricing_audit/paired_losses.csv").set_index("comparison_id")
    source_samples = json.loads((root / "pricing_audit/comparison_manifest.json").read_text())[
        "samples"
    ]
    phase = summary["phase"]
    start, end = (config["splits"][phase + "_start"], config["splits"][phase + "_end"])
    benchmark = config.get("benchmarks", {}).get("name", "FF5_MOM")
    names = [benchmark, benchmark + "_OP", benchmark + "_ALLNEWS"]
    factors = {name: _read(root / "factor_inputs" / (name + ".csv")) for name in names}
    donor = _read(root / "pricing_inputs/donor_excess.csv")
    test = _read(root / "pricing_inputs/test_excess.csv")
    rf = _read(root / "pricing_inputs/rf.csv").iloc[:, 0]
    state = _read(root / "pricing_inputs/origin_state.csv").iloc[:, 0]
    dates = pd.period_range(min(donor.index.min(), test.index.min()), pd.Period(end, "M"), freq="M")
    donor, test, rf = donor.reindex(dates), test.reindex(dates), rf.reindex(dates)
    if not np.isfinite(rf).all():
        raise ValueError("Frozen RF must cover the full bootstrap calendar")
    total = pd.concat({"donor": donor.add(rf, axis=0), "test": test.add(rf, axis=0)}, axis=1)
    mean, residual, observed = _conditional_model(total, factors[names[-1]].reindex(dates))
    ensure_resume_contract(
        target,
        seed=seed,
        data_inputs={
            "returns": frame_digest(total),
        },
    )
    target.mkdir(parents=True, exist_ok=True)
    completed_manifest = target / "run_manifest.json"
    completed_replicates = target / "replicates.csv"
    if completed_manifest.is_file() and completed_replicates.is_file():
        saved = json.loads(completed_manifest.read_text())
        if saved.get("status") == "completed":
            return pd.read_csv(completed_replicates)
    plan = dict(
        source_run_id=source_run["run_id"],
        repetitions=repetitions,
        seed=seed,
        block_length=block_length,
        method="conditional_log_returns_common_calendar_dependent_wild",
        phase=phase,
        sampler_fit_calendar=[str(dates[0]), str(dates[-1])],
        inference_scope="downstream_refit_conditional_on_upstream_factors_states_and_selection",
        reestimated_stages=["betas", "risk_prices", "sdf", "past_donor_tuning", "evaluation"],
        fixed_stages=[
            "operators",
            "news",
            "scale",
            "gradients",
            "directions",
            "dimension_selection",
        ],
        calibration_status="uncalibrated",
        formal_decision_authorized=False,
        observed_mask_sha256=digest(observed.tolist()),
        missing_return_policy="conditional residual zero only in sampler fit; original mask reapplied",
    )
    write_json(target / "run_manifest.json", {**plan, "status": "running"})
    rows = []
    pc = PricingConfig(**config["pricing"])
    for rep in range(repetitions):
        checkpoint = target / f"replicate_{rep:05d}.json"
        if checkpoint.is_file():
            try:
                saved = json.loads(checkpoint.read_text())
            except (OSError, ValueError, TypeError):
                saved = None
            if isinstance(saved, dict) and saved.get("status") == "ok":
                rows.append(saved)
                continue
        row = dict(replicate=rep, status="failed")
        try:
            rng = np.random.default_rng(np.random.SeedSequence([seed, rep, 551]))
            rho = np.exp(-1 / block_length)
            multipliers = np.zeros(len(dates))
            multipliers[0] = rng.normal()
            for t in range(1, len(dates)):
                multipliers[t] = rho * multipliers[t - 1] + np.sqrt(1 - rho * rho) * rng.normal()
            generated = np.expm1(mean + residual * multipliers[:, None])
            generated[~observed] = np.nan
            sample = pd.DataFrame(generated, index=dates, columns=total.columns)
            fitted = {}
            for name in names:
                fitted[name] = evaluate_pricing(
                    sample["donor"].sub(rf, axis=0),
                    sample["test"].sub(rf, axis=0),
                    factors[name],
                    rf,
                    state=state if pc.conditional or pc.evaluation_conditional else None,
                    evaluation_start=start,
                    evaluation_end=end,
                    traditional_columns=list(factors[benchmark]),
                    config=pc,
                )
            for comparison, left, right in (
                ("op_vs_base_pricing", names[1], names[0]),
                ("h3_fullnews_pricing", names[1], names[2]),
            ):
                shared = resolve_comparison(fitted, comparison, "pricing", [left, right])
                if not len(shared.months):
                    raise ValueError("No complete replicate sample for " + comparison)
                expected = source_samples[comparison]
                if (
                    shared.months.strftime("%Y-%m-%d").tolist() != expected["months"]
                    or shared.assets.astype(str).tolist() != expected["assets"]
                ):
                    raise ValueError(
                        "Replicate endpoint support differs from its declared source comparison"
                    )
                delta = pricing_loss(fitted[left].pricing_errors.loc[shared.months]) - pricing_loss(
                    fitted[right].pricing_errors.loc[shared.months]
                )
                row[comparison + "_delta_bps"] = delta
                row[comparison + "_n_months"] = len(shared.months)
                row[comparison + "_sample_id"] = shared.sample_id
            row["status"] = "ok"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row["error"] = str(exc)
        rows.append(row)
        write_json(checkpoint, row)
    frame = pd.DataFrame(rows)
    frame.to_csv(target / "replicates.csv", index=False)
    interval_rows = []
    for comparison in ("op_vs_base_pricing", "h3_fullnews_pricing"):
        key = comparison + "_delta_bps"
        valid = (
            frame.loc[frame.status == "ok", key].dropna()
            if key in frame
            else pd.Series(dtype=float)
        )
        point = float(points.loc[comparison, "delta_bps_month"])
        available = len(valid) >= 0.95 * repetitions and len(valid) >= 19
        interval_rows.append(
            dict(
                comparison_id=comparison,
                estimate_bps_month=point,
                ci_lower=2 * point - valid.quantile(0.975) if available else None,
                ci_upper=2 * point - valid.quantile(0.025) if available else None,
                effective_repetitions=len(valid),
                attempted_repetitions=repetitions,
                method="basic_conditional_fitted_log_return_dependent_wild",
                inference_scope=plan["inference_scope"],
                calibration_status="uncalibrated",
                formal_decision_authorized=False,
                interval_available=available,
            )
        )
    pd.DataFrame(interval_rows).to_csv(target / "intervals.csv", index=False)
    write_json(
        target / "run_manifest.json",
        {
            **plan,
            "status": "completed" if frame.status.eq("ok").all() else "incomplete_retryable",
            "attempted": len(frame),
            "failed": int(frame.status.ne("ok").sum()),
            "effective": int(frame.status.eq("ok").sum()),
        },
    )
    return frame
