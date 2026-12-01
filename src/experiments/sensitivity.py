"""Controlled downstream procedures and past-only donor tuning.

One parameter changes at a time. Upstream representations remain fixed, while
every downstream fit and comparison sample is rebuilt. Validation choices are
always labeled exploratory. No current test payoff participates in tuning.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import ensure_resume_contract, frame_digest
from ..core.runtime import write_json
from ..models.pricing import PricingConfig, evaluate_pricing, pricing_loss
from .pricing_audit import load_saved_results, write_pricing_audit


def procedure_grid(config):
    """Implement the `procedure_grid` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    yield "registered_baseline", config
    for field in ("beta_ridge", "price_ridge", "sdf_ridge"):
        for value in (1e-4, 1e-3, 1e-2, 1e-1):
            if value != getattr(config, field):
                yield f"{field}_{value:g}", replace(config, **{field: value})
    for window in (24, 120):
        yield (
            f"beta_window_{window}",
            replace(
                config, beta_window=window, beta_min_obs=min(config.beta_min_obs, int(0.8 * window))
            ),
        )
    # Fit structure changes, but every model retains the SAME conditional evaluation moments.
    yield (
        "unconditional_fit_common_conditional_evaluation",
        replace(config, conditional=False, evaluation_conditional=True),
    )
    yield "nested_past_donor_price_and_sdf", replace(config, tune_price=True, tune_sdf=True)


def tune_donor_procedure(
    donor,
    factors,
    rf,
    *,
    origin,
    state=None,
    config=None,
    grid=(1e-4, 1e-3, 1e-2, 0.1),
    objective="pricing",
    holdout=24,
    traditional_columns=None,
):
    """Nested time holdout strictly before the prediction origin; no test argument."""
    config = replace(config or PricingConfig(), tune_price=False, tune_sdf=False)
    if objective not in {"pricing", "sdf"}:
        raise ValueError("Tuning objective must be pricing or sdf")
    cutoff = pd.Period(origin, "M")
    months = pd.PeriodIndex(donor.index, freq="M")
    past = donor.loc[months < cutoff]
    if len(past) < config.sdf_min_obs + config.beta_min_obs + holdout:
        return config, dict(status="not_tunable", reason="insufficient_past_donor_history")
    dates = pd.PeriodIndex(past.index, freq="M")
    start, end = str(dates[-holdout]), str(dates[-1])
    rows, fits = [], {}
    for value in grid:
        variant = replace(
            config, **{("price_ridge" if objective == "pricing" else "sdf_ridge"): value}
        )
        fitted = evaluate_pricing(
            past,
            past,
            factors.loc[:end],
            rf.loc[:end],
            state=state.loc[:end] if state is not None else None,
            evaluation_start=start,
            evaluation_end=end,
            config=variant,
            traditional_columns=traditional_columns,
        )
        fits[value] = fitted
    frames = {
        key: value.pricing_errors if objective == "pricing" else value.euler_moments
        for key, value in fits.items()
    }
    common = next(iter(frames.values())).index
    for frame in frames.values():
        common = common.intersection(frame.index[np.isfinite(frame).all(axis=1)])
    if len(common) < min(12, holdout):
        return config, dict(status="not_tunable", reason="insufficient_common_inner_calendar")
    for value, fitted in fits.items():
        if objective == "pricing":
            loss = pricing_loss(fitted.pricing_errors.loc[common])
        else:
            mean = fitted.euler_moments.loc[common].mean().to_numpy()
            weight = fitted.evaluation_weight.to_numpy()
            loss = (
                float(np.sqrt(max(0, mean @ weight @ mean))) if np.isfinite(weight).all() else None
            )
        rows.append(dict(ridge=value, loss=loss, n_common_months=len(common)))
    finite = [r for r in rows if r["loss"] is not None and np.isfinite(r["loss"])]
    if not finite:
        return config, dict(status="not_tunable", reason="no_legal_inner_holdout", scores=rows)
    best = min(finite, key=lambda x: (x["loss"], -x["ridge"]))
    chosen = replace(
        config, **{("price_ridge" if objective == "pricing" else "sdf_ridge"): best["ridge"]}
    )
    return chosen, dict(
        status="tuned_past_donor_only",
        fit_end=end,
        scores=rows,
        selected=best,
        validation_months=common.astype(str).tolist(),
    )


def run_sensitivity(
    donor,
    test,
    factors_by_model,
    rf,
    state,
    *,
    benchmark,
    start,
    end,
    output,
    config=None,
    resamples=4999,
    seed=42,
):
    """Implement the `run_sensitivity` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param donor: Input argument used by this operation.
    :param test: Input argument used by this operation.
    :param factors_by_model: Input argument used by this operation.
    :param rf: Input argument used by this operation.
    :param state: Input argument used by this operation.
    :param benchmark: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param config: Input argument used by this operation.
    :param resamples: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(output)
    ensure_resume_contract(
        root,
        seed=seed,
        data_inputs={
            "donor": frame_digest(donor),
            "test": frame_digest(test),
            "rf": frame_digest(rf),
        },
    )
    if (root / "manifest.json").is_file() and (root / "regularization_paths.csv").is_file():
        return pd.read_csv(root / "regularization_paths.csv")
    paths_file = root / "regularization_paths.csv"
    if paths_file.is_file():
        previous = pd.read_csv(paths_file)
        rows = previous.to_dict("records")
        completed_procedures = set(previous.get("procedure", pd.Series(dtype=str)).astype(str))
    else:
        rows, completed_procedures = [], set()
    for label, variant in procedure_grid(config or PricingConfig()):
        destination = root / label
        audit_outputs = (
            destination / "pricing_audit" / "audit_summary.json",
            destination / "pricing_audit" / "paired_losses.csv",
            destination / "pricing_audit" / "comparison_manifest.json",
        )
        if label in completed_procedures and all(path.is_file() for path in audit_outputs):
            continue
        results = {}
        saved = load_saved_results(destination) if (destination / "pricing").is_dir() else {}
        for model, factors in factors_by_model.items():
            result = saved.get(model)
            required = ("pricing_errors", "euler_moments", "summary", "evaluation_weight")
            if result is None or not all(hasattr(result, field) for field in required):
                result = evaluate_pricing(
                    donor,
                    test,
                    factors,
                    rf,
                    state=state if variant.conditional or variant.evaluation_conditional else None,
                    config=variant,
                    evaluation_start=start,
                    evaluation_end=end,
                    traditional_columns=[c for c in factors_by_model[benchmark] if c in factors],
                )
                result.save(destination / "pricing" / model)
            results[model] = result
        write_pricing_audit(
            destination / "pricing_audit",
            route="procedure_sensitivity",
            results=results,
            benchmark=benchmark,
            evaluation_start=start,
            evaluation_end=end,
            n_bootstrap=resamples,
            seed=seed,
        )
        rows = [row for row in rows if str(row.get("procedure")) != label]
        rows.append(dict(procedure=label, **asdict(variant)))
        pd.DataFrame(rows).to_csv(paths_file, index=False)
    pd.DataFrame(rows).to_csv(paths_file, index=False)
    write_json(
        root / "manifest.json",
        dict(
            status="executed_exploratory_procedures",
            selection_scope="no test-based tuning",
            representations=list(factors_by_model),
        ),
    )
    return pd.DataFrame(rows)
