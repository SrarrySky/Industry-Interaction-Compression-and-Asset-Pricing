"""Low-degree-of-freedom, frozen economic bridge and omitted-message tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import digest, ensure_resume_contract, frame_digest
from ..core.runtime import write_json
from ..datasets.fundamentals import aggregate_messages
from .inference import hac_mean


def fit_bridge(target, full_message, *, controls=None, min_obs=24):
    """One economic direction plus predeclared controls, never p free loadings."""
    y = pd.Series(target, dtype=float, name="target")
    x = pd.DataFrame({"message": full_message}, index=y.index)
    if controls is not None:
        x = x.join(controls.add_prefix("control:"))
    both = pd.concat([y, x], axis=1).dropna()
    if len(both) < max(min_obs, x.shape[1] + 3):
        raise ValueError("Insufficient economic training observations")
    design = np.column_stack([np.ones(len(both)), both.iloc[:, 1:].to_numpy()])
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Bridge training design is rank deficient")
    coefficient = np.linalg.lstsq(design, both.target, rcond=None)[0]
    error = both.target.to_numpy() - design @ coefficient
    bread = np.linalg.inv(design.T @ design / len(design))
    score = design * error[:, None]
    from .inference import hac_long_run_covariance

    covariance = bread @ hac_long_run_covariance(score) @ bread / len(design)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    return {
        "intercept": float(coefficient[0]),
        "kappa": float(coefficient[1]),
        "coefficients": coefficient.tolist(),
        "columns": ["intercept", *x.columns],
        "kappa_lower": float(coefficient[1] - 1.96 * se[1]),
        "kappa_upper": float(coefficient[1] + 1.96 * se[1]),
        "n_train": len(both),
        "fit_end": str(both.index.max()),
        "scope": "conditional_HAC_bridge_excludes_generated_message_uncertainty",
    }


def evaluate_bridge(
    targets,
    messages,
    *,
    train_end,
    evaluation_start,
    evaluation_end,
    output,
    frequency="Q",
    min_obs=24,
    controls=None,
):
    """Implement the `evaluate_bridge` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param targets: Input argument used by this operation.
    :param messages: Input argument used by this operation.
    :param train_end: Input argument used by this operation.
    :param evaluation_start: Input argument used by this operation.
    :param evaluation_end: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param frequency: Input argument used by this operation.
    :param min_obs: Input argument used by this operation.
    :param controls: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(output)
    ensure_resume_contract(
        root,
        seed=None,
        data_inputs={
            "targets": frame_digest(targets),
        },
    )
    completed = [
        root / "mechanism_results.csv",
        root / "fundamental_targets.csv",
        root / "economic_bridge_messages.csv",
        root / "omitted_message_results.csv",
        root / "bad_state_validation.csv",
        root / "bridge_manifest.json",
    ]
    if all(path.is_file() for path in completed):
        return pd.read_csv(root / "mechanism_results.csv")
    messages = aggregate_messages(messages, frequency=frequency)
    if not {"published_at", "asof", "real_time"}.issubset(targets):
        raise ValueError("Bridge targets require publication, vintage and real-time provenance")
    if pd.Period(train_end, frequency) >= pd.Period(evaluation_start, frequency):
        raise ValueError("Bridge evaluation must follow its frozen training period")
    if targets.target.nunique() != 1 or not targets.frequency.eq(frequency).all():
        raise ValueError("One target and one frequency per mechanism experiment")
    targets = targets.copy()
    targets.index = pd.PeriodIndex(targets.period, freq=frequency)
    if targets.index.has_duplicates:
        raise ValueError("Select a single declared vintage before bridge evaluation")
    joined = messages.join(targets[["innovation"]])
    if controls is not None:
        if controls.index.has_duplicates:
            raise ValueError("Controls must have one origin-known row per target period")
        joined = joined.join(controls.add_prefix("control:"))
    freeze_at = pd.Period(train_end, frequency).end_time.tz_localize("UTC")
    available_at_freeze = (
        pd.to_datetime(targets.published_at, utc=True, format="mixed") <= freeze_at
    ) & (pd.to_datetime(targets["asof"], utc=True, format="mixed") <= freeze_at)
    train = joined.loc[:train_end].reindex(targets.index[available_at_freeze]).dropna()
    train = train.loc[:train_end]
    manifest_path = root / "bridge_manifest.json"
    saved_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    fit = (
        saved_manifest["fit"]
        if saved_manifest is not None and "fit" in saved_manifest
        else fit_bridge(train.innovation, train.linear_full, controls=controls, min_obs=min_obs)
    )
    kappa = fit["kappa"]
    evaluation = joined.loc[evaluation_start:evaluation_end].dropna()
    if len(evaluation) < 3:
        raise ValueError("No supported economic evaluation calendar")
    rows = []
    control_names = [c for c in fit["columns"] if c.startswith("control:")]
    baseline = pd.Series(fit["intercept"], index=evaluation.index)
    if control_names:
        baseline += evaluation[control_names].to_numpy() @ np.asarray(fit["coefficients"])[2:]
    control_train = np.column_stack([np.ones(len(train)), train[control_names].to_numpy()])
    control_coef = np.linalg.lstsq(control_train, train.innovation.to_numpy(), rcond=None)[0]
    control_eval = np.column_stack([np.ones(len(evaluation)), evaluation[control_names].to_numpy()])
    controls_only = pd.Series(control_eval @ control_coef, index=evaluation.index)
    for name in ("linear_full", "linear_k", "finite_full", "finite_k"):
        forecast = baseline + kappa * evaluation[name]
        error = evaluation.innovation - forecast
        covariance = hac_mean((evaluation[name] * evaluation.innovation).to_numpy())
        rows.append(
            dict(
                message=name,
                kappa=kappa,
                n_observations=len(error),
                loss=float(np.mean(error**2)),
                controls_only_loss=float(np.mean((evaluation.innovation - controls_only) ** 2)),
                loss_delta_vs_controls=float(
                    np.mean(error**2 - (evaluation.innovation - controls_only) ** 2)
                ),
                units="squared_declared_target_innovation",
                covariance=float(covariance.estimate[0]),
                covariance_lower=float(covariance.lower[0]),
                covariance_upper=float(covariance.upper[0]),
                inference_scope=fit["scope"],
                calibration_status="uncalibrated",
                sample_id=digest([str(v) for v in evaluation.index]),
            )
        )
    omission = evaluation.linear_full - evaluation.linear_k
    if saved_manifest is not None and "omitted_diagnostic" in saved_manifest:
        omission_fit = saved_manifest["omitted_diagnostic"]
    elif np.linalg.norm(omission.to_numpy()) < 1e-12:
        omission_fit = {
            "status": "structurally_zero_observed_omitted_message",
            "formal_equivalence": False,
        }
    else:
        omission_fit = fit_bridge(
            evaluation.innovation - baseline - kappa * evaluation.linear_k, omission, min_obs=3
        )
    write_json(
        manifest_path,
        dict(
            fit=fit,
            omitted_diagnostic=omission_fit,
            frequency=frequency,
            real_time=bool(targets.real_time.map(lambda v: str(v).lower() == "true").all()),
            frozen_at=str(freeze_at),
            training_release_rule="both publication and selected vintage available by freeze",
            split=dict(
                train_end=train_end,
                evaluation_start=evaluation_start,
                evaluation_end=evaluation_end,
            ),
            mechanism_gate="requires_calibrated_out_of_sample_evidence",
        ),
    )
    if not (root / "mechanism_results.csv").is_file():
        pd.DataFrame(rows).to_csv(root / "mechanism_results.csv", index=False)
    if not (root / "fundamental_targets.csv").is_file():
        targets.to_csv(root / "fundamental_targets.csv", index=False)
    realization = evaluation.copy()
    realization["economic_message"] = kappa * evaluation.linear_full
    realization["omitted_economic_message"] = kappa * omission
    realization["frozen_full_forecast"] = baseline + kappa * evaluation.linear_full
    realization["frozen_retained_forecast"] = baseline + kappa * evaluation.linear_k
    realization["omission_paired_squared_loss_delta"] = (
        evaluation.innovation - realization.frozen_retained_forecast
    ) ** 2 - (evaluation.innovation - realization.frozen_full_forecast) ** 2
    if not (root / "economic_bridge_messages.csv").is_file():
        realization.to_csv(root / "economic_bridge_messages.csv", index_label="period")
    paired = hac_mean(realization.omission_paired_squared_loss_delta.to_numpy())
    omitted_table = pd.DataFrame(
        [
            dict(
                endpoint="retained_minus_full_squared_bridge_error",
                n_observations=len(evaluation),
                estimate=float(paired.estimate[0]),
                lower=float(paired.lower[0]),
                upper=float(paired.upper[0]),
                inference_scope=fit["scope"],
                formal_equivalence=False,
                tolerance="requires_economic_preregistration",
            )
        ]
    )
    if not (root / "omitted_message_results.csv").is_file():
        omitted_table.to_csv(root / "omitted_message_results.csv", index=False)
    # Bad states are realized independent economic outcomes. The threshold is
    # fixed on economic Train; no test-month threshold optimization is allowed.
    threshold = float(train.innovation.quantile(0.1))
    state_rows = []
    for state, mask in (
        ("bad_realized_consumption_news", evaluation.innovation <= threshold),
        ("other_realized_news", evaluation.innovation > threshold),
    ):
        for name in ("linear_full", "linear_k"):
            yy, xx = evaluation.loc[mask, "innovation"], evaluation.loc[mask, name]
            state_rows.append(
                dict(
                    state=state,
                    message=name,
                    n_observations=int(mask.sum()),
                    train_threshold=threshold,
                    covariance=float(np.cov(xx, yy, ddof=0)[0, 1]) if len(xx) > 2 else None,
                    scope="realized_bad_state_association_not_ex_ante_state_or_causality",
                )
            )
    if not (root / "bad_state_validation.csv").is_file():
        pd.DataFrame(state_rows).to_csv(root / "bad_state_validation.csv", index=False)
    return pd.DataFrame(rows)
