"""Reproducible Train/Validation pipeline. Final Test is a separately logged run."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, subspace_angles

from ..core.runtime import file_hash, run_budget, write_json
from ..datasets.data import compound_daily_returns, excess_returns
from ..models.dimension_search import (
    budget_report,
    configuration_cap,
    dimension_manifest,
    first_order_structural_space,
    gradient_spectrum,
    orthogonal_residual_fraction,
    resolve_candidates,
)
from ..models.operators import (
    Directions,
    NewsPath,
    OperatorPath,
    Scale,
    adjacent_pairs,
    coefficient_news,
    covariance_scale,
    finite_function_errors,
    fit_monthly_operators,
    fixed_complement,
    learn_directions,
    propagation_value_gradient,
    retention_loss,
    select_ridge,
    unvec,
)
from ..models.pricing import PricingConfig, build_pricing_shared_cache, evaluate_pricing
from ..models.representation import (
    eigen_gap,
    projection_distance,
    response_components,
    weighted_overlap_from_sensitivities,
)
from .inference import (
    alpha_hac,
    equivalence_tost,
    hac_mean,
    moving_block_indices,
    wald_test,
)
from .pricing_audit import write_pricing_audit


def _analysis_input_hashes(bundle, config) -> dict[str, str]:
    """Implement the `_analysis_input_hashes` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param bundle: Input argument used by this operation.
    :param config: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from ..core.protocol import frame_digest

    inputs = {
        "industry_daily": frame_digest(bundle.industry_daily),
        "test_returns": frame_digest(bundle.size_bm_monthly),
        "factors": frame_digest(bundle.factors_monthly),
    }
    for name in (
        "donor_monthly",
        "aggregation_weights_monthly",
        "test_industry_monthly",
        "factors_daily",
        "demand_weights_monthly",
    ):
        value = getattr(bundle, name, None)
        if value is not None:
            inputs[name] = frame_digest(value)
    if getattr(bundle, "momentum_monthly", None) is not None:
        inputs["momentum_returns"] = frame_digest(bundle.momentum_monthly)
    economic_input = config.get("economic", {}).get("independent_messages")
    if economic_input:
        inputs["independent_economic_messages"] = file_hash(Path(economic_input))
    for label, contract in config.get("external_benchmarks", {}).items():
        inputs["external:" + label] = file_hash(Path(contract["file"]))
    return inputs


def ratio_bound(components, block_length, repetitions, rng, kind="sensitivity", dates=None):
    """Conditional-on-training Validation block upper bound; calibration pending."""
    x = np.asarray(components, float)
    if dates is not None:
        periods = pd.PeriodIndex(dates, freq="M")
        if len(periods) != len(x) or periods.has_duplicates:
            raise ValueError("Ratio components require unique aligned monthly labels")
        if not np.all(np.diff(periods.asi8) == 1):
            return float("nan")
    if len(x) < max(24, block_length * 2):
        return float("nan")
    # Generate the same addressed blocks in the same order, then aggregate all
    # ratios in one bounded array operation.  This is numerically the same
    # statistic as the former Python loop and does not share draws across k.
    indices = np.vstack(
        [moving_block_indices(len(x), block_length, rng) for _ in range(repetitions)]
    )
    sampled = x[indices].sum(axis=1)
    valid = sampled[:, 1] > 1e-24
    draws = sampled[valid, 0] / sampled[valid, 1]
    if kind == "functional":
        draws = np.sqrt(draws)
    denominator = x[:, 1].sum()
    if not len(draws) or denominator <= 1e-24:
        return float("nan")
    estimate = x[:, 0].sum() / denominator
    estimate = np.sqrt(estimate) if kind == "functional" else estimate
    return float(2 * estimate - np.quantile(draws, 0.05, method="linear"))


def _dimension_decision(selection, sensitivity_tolerance, functional_tolerance):
    """Separate gate passage from the dimension used by downstream diagnostics.

    A failed gate remains a failed gate.  Its fallback is the candidate with the
    smallest normalized Euclidean distance to the two-dimensional acceptance
    region; ties go to the smaller dimension.
    """
    if sensitivity_tolerance <= 0 or functional_tolerance <= 0:
        raise ValueError("Dimension-selection tolerances must be positive")
    passing = [row["k"] for row in selection if row["passes_provisional_validation"]]
    selected_k = min(passing) if passing else None
    if selected_k is not None:
        return selected_k, None, selected_k, "selected_passing_candidate"

    eligible = []
    for row in selection:
        sensitivity = row["sensitivity_upper_conditional"]
        functional = row["functional_rms_relative"]
        if not (np.isfinite(sensitivity) and np.isfinite(functional)):
            continue
        sensitivity_excess = max(0.0, sensitivity / sensitivity_tolerance - 1.0)
        functional_excess = max(0.0, functional / functional_tolerance - 1.0)
        distance = float(np.hypot(sensitivity_excess, functional_excess))
        eligible.append((distance, row["k"]))
    if not eligible:
        raise ValueError("No candidate has finite Validation metrics for fallback selection")
    _, fallback_k = min(eligible)
    return None, fallback_k, fallback_k, "nearest_candidate_fallback"


def _month_bounds(config, phase):
    """Implement the `_month_bounds` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :param phase: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    s = config["splits"]
    return (
        (s["validation_start"], s["validation_end"])
        if phase == "validation"
        else (s["test_start"], s["test_end"])
    )


def _annual_directions(
    gradients, index, scale, train_basis, k, start, return_audit=False, abs_tol=0.0, rel_tol=1e-8
):
    """120 past months; orientations aligned without using current-year news."""
    fixed = train_basis[:, :k]
    bases = np.repeat(fixed[None], len(index), axis=0)
    previous = fixed
    audit_rows = []
    for year in sorted(set(index.year)):
        if year < pd.Period(start, "M").year:
            continue
        boundary = pd.Period(f"{year}-01", "M")
        history = (index < boundary) & (index >= boundary - 120)
        if history.sum() < 24:
            audit_rows.append(
                dict(year=year, observations=int(history.sum()), status="insufficient_history")
            )
            continue
        singular = gradient_spectrum(gradients[history], scale)
        numerical_rank = int(np.sum(singular > max(abs_tol, singular[0] * rel_tol)))
        limit = min(120, gradients.shape[1], int(history.sum()), numerical_rank)
        audit_rows.append(
            dict(
                year=year,
                observations=int(history.sum()),
                numerical_rank=numerical_rank,
                execution_limit=limit,
                requested_k=k,
                status="updated" if k <= limit else "fixed_basis_retained_rank_limit",
            )
        )
        if k > limit:
            continue
        local = learn_directions(
            gradients[history], scale, k, abs_tol=abs_tol, rel_tol=rel_tol
        ).basis
        rotation, _ = orthogonal_procrustes(local, previous)
        local = local @ rotation
        bases[index.year == year] = local
        previous = local
    return (bases, audit_rows) if return_audit else bases


def apply_industry_missing_policy(daily, config):
    """Apply only an explicitly registered daily-industry missing-data policy."""
    if not isinstance(daily, pd.DataFrame) or not isinstance(daily.index, pd.DatetimeIndex):
        raise TypeError("Industry returns require a DataFrame with DatetimeIndex")
    missing = daily.isna()
    actual = [
        {"date": str(date.date()), "column": str(column)}
        for date, row in missing.iterrows()
        for column in daily.columns[row.to_numpy()]
    ]
    rule = config.get("data_quality", {}).get("industry_daily_missing", {})
    policy = rule.get("policy", "error")
    if policy not in {"error", "drop_rows"}:
        raise ValueError("industry_daily_missing.policy must be error or drop_rows")
    expected = rule.get("expected_locations")
    if expected is not None:
        normalized = [
            {"date": str(record["date"]), "column": str(record["column"])} for record in expected
        ]
        if actual != normalized:
            raise ValueError(
                "Industry missing locations differ from the registered configuration: "
                f"expected={normalized}, actual={actual}"
            )
    if actual and policy == "error":
        raise ValueError(
            "Industry returns contain missing observations; register explicit locations "
            "and a missing-data policy"
        )
    dropped_dates = sorted({record["date"] for record in actual}) if actual else []
    result = daily.dropna(axis=0, how="any") if policy == "drop_rows" else daily.copy()
    if result.empty:
        raise ValueError("Industry missing-data policy removed every observation")
    audit = {
        "policy": policy,
        "expected_locations": expected,
        "actual_locations": actual,
        "missing_cells": len(actual),
        "dropped_dates": dropped_dates,
        "input_rows": len(daily),
        "output_rows": len(result),
    }
    result.attrs["trading_calendar"] = list(daily.attrs.get("trading_calendar", daily.index))
    return result, audit


def evaluation_asset_family(bundle, family, daily):
    """Resolve declared held-out families without crossing the donor boundary."""
    if family == "momentum":
        return getattr(bundle, "momentum_monthly", None)
    if family != "industry":
        raise ValueError(f"Unregistered evaluation asset family: {family}")
    total = getattr(bundle, "test_industry_monthly", None)
    if total is None:
        if getattr(bundle, "separation_manifest", None) is not None:
            raise ValueError("Separated industry evaluation requires test-only industries")
        total = compound_daily_returns(daily)
    return total


def run_analysis(
    bundle,
    config,
    output,
    phase="validation",
    test_mode=None,
    evidence="P_public_overlapping_portfolios",
    checkpoint=None,
    return_runtime_artifacts=False,
):
    """Core computation reusable inside full bootstrap, with no downloaded state."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint or (lambda stage: None)
    from dataclasses import asdict, replace

    from ..core.protocol import ensure_resume_contract, finish_run, frame_digest, start_run

    config = json.loads(json.dumps(config))
    config["pricing"] = asdict(PricingConfig(**config["pricing"]))
    artifact_mode = config.get("resources", {}).get("artifact_mode", "full")
    if artifact_mode not in {"full", "metrics_only"}:
        raise ValueError("resources.artifact_mode must be full or metrics_only")
    metrics_only = artifact_mode == "metrics_only"
    input_hashes = _analysis_input_hashes(bundle, config)
    ensure_resume_contract(output, seed=config.get("seed"), data_inputs=input_hashes)
    completed_manifest = output / "run_manifest.json"
    completed_summary = output / "summary.json"
    if not return_runtime_artifacts and completed_manifest.is_file() and completed_summary.is_file():
        saved_run = json.loads(completed_manifest.read_text())
        if saved_run.get("status") == "completed":
            return json.loads(completed_summary.read_text())
    if config["operator"].get("factor_control") and getattr(bundle, "factors_daily", None) is None:
        raise ValueError(
            "Factor-controlled operators require actual daily factors; monthly factors cannot substitute"
        )
    run = start_run(
        output,
        config,
        bundle.manifest,
        phase=phase,
        inputs=input_hashes,
    )
    s = config["splits"]
    fcfg = config["functional"]
    dcfg = config["directions"]
    start, end = _month_bounds(config, phase)
    final_date = str(pd.Period(end, "M").end_time.date())
    daily, data_quality = apply_industry_missing_policy(
        bundle.industry_daily.loc[:final_date], config
    )
    write_json(output / "data_quality_audit.json", data_quality)
    checkpoint("data")
    operator_checkpoint = output / "operator_path.npz"
    restored_operator = False
    stored = None
    required_operator_fields = {
        "matrices", "states", "centre", "industry_scale", "intercepts",
        "news", "predictions", "gradients", "omega", "omega_sqrt",
        "omega_invsqrt", "basis", "eigenvalues", "months", "path_months",
        "news_reference_matrices", "news_origin_states",
    }
    if operator_checkpoint.is_file():
        try:
            stored = np.load(operator_checkpoint, allow_pickle=False)
            restored_operator = required_operator_fields.issubset(stored.files)
        except (OSError, ValueError, EOFError):
            stored = None
            restored_operator = False
    lam, ridge_scores = None, []
    if not restored_operator:
        lam, ridge_scores = select_ridge(
            daily,
            s["train_start"],
            s["train_end"],
            config["operator"]["window"],
            config["operator"]["ridge_grid"],
            centre=config["operator"].get("fixed_centre"),
            scale=config["operator"].get("fixed_scale"),
        )
    elif (output / "ridge_selection.csv").is_file():
        ridge_scores = pd.read_csv(output / "ridge_selection.csv", engine="python").to_dict("records")
    factor_controls = None
    if config["operator"].get("factor_control"):
        factor_controls = bundle.factors_daily
        selected_controls = config["operator"].get(
            "factor_control_columns", [c for c in factor_controls if c != "RF"]
        )
        factor_controls = factor_controls[selected_controls]
    if restored_operator:
        diagnostics = (
            pd.read_csv(output / "operator_diagnostics.csv", engine="python")
            if (output / "operator_diagnostics.csv").is_file()
            else pd.DataFrame(index=range(len(stored["matrices"])))
        )
        filtered = stored["filtered_covariance"] if "filtered_covariance" in stored else np.empty(0)
        predicted = stored["predicted_covariance"] if "predicted_covariance" in stored else np.empty(0)
        path = OperatorPath(
            pd.PeriodIndex(stored["path_months"].astype(str), freq="M"),
            stored["matrices"], stored["states"], stored["intercepts"],
            stored["centre"], stored["industry_scale"], diagnostics,
            filtered if filtered.size else None, predicted if predicted.size else None,
        )
        news = NewsPath(
            pd.PeriodIndex(stored["months"].astype(str), freq="M"),
            stored["predictions"] + stored["news"], stored["predictions"],
            stored["news"], stored["delta"], stored["news_reference_matrices"],
            stored["news_origin_states"],
        )
    else:
        path = fit_monthly_operators(
            daily,
            s["train_end"],
            config["operator"]["window"],
            lam,
            config["operator"]["method"],
            s["train_start"],
            fixed_centre=config["operator"].get("fixed_centre"),
            fixed_scale=config["operator"].get("fixed_scale"),
            process_variance=config["operator"].get("process_variance", 1e-5),
            observation_variance=config["operator"].get("observation_variance", 1.0),
            controls=factor_controls,
        )
        news = coefficient_news(
            path, config["operator"]["news_history"], config["operator"]["news_shrink_to_rw"]
        )
    idx = news.index
    train = (idx >= s["train_start"]) & (idx <= s["train_end"])
    validation = (idx >= s["validation_start"]) & (idx <= s["validation_end"])
    evaluation = (idx >= start) & (idx <= end)
    if train.sum() < 24 or validation.sum() < 24:
        raise ValueError("Insufficient effective Train/Validation checkpoints")
    weights = np.ones(daily.shape[1]) / daily.shape[1]
    sw = getattr(bundle, "aggregation_weights_monthly", None)
    rule = fcfg.get("weights", "equal")
    if rule == "donor_prior_month_cap":
        if sw is None:
            raise ValueError("Registered capital weights require point-in-time donor weights")
        weights = sw.reindex(idx - 1).to_numpy()
        if weights.shape != (len(idx), daily.shape[1]) or not np.isfinite(weights).all():
            raise ValueError("Missing point-in-time donor aggregation weights")
    elif rule == "demand":
        demand = getattr(bundle, "demand_weights_monthly", None)
        if demand is None:
            raise ValueError("Demand functional requires release-audited demand weights")
        weights = demand.reindex(idx - 1).to_numpy(float)
        if not np.isfinite(weights).all():
            raise ValueError("Missing origin-known demand weights")
    elif rule != "equal":
        raise ValueError(f"Unknown functional weight rule: {rule}")
    wrows = np.repeat(weights[None], len(idx), axis=0) if weights.ndim == 1 else weights
    scale = (
        Scale(stored["omega"], stored["omega_sqrt"], stored["omega_invsqrt"])
        if restored_operator
        else covariance_scale(news.news[train], dcfg["eta"], dcfg["kappa"])
    )
    h_and_g = [
        propagation_value_gradient(a, y, w, fcfg["horizon"], fcfg["discount"])
        for a, y, w in zip(news.reference_matrices, news.states, wrows, strict=True)
    ]
    gradients = np.array([v[1] for v in h_and_g])
    finite_full = []
    for a0, y, u, w, (h0, gradient) in zip(
        news.reference_matrices,
        news.states,
        news.news,
        wrows,
        h_and_g,
        strict=True,
    ):
        h1, _ = propagation_value_gradient(
            a0 + unvec(u, len(y)), y, w, fcfg["horizon"], fcfg["discount"]
        )
        finite_full.append(h1 - h0)
    finite_reference = {
        "baseline": np.array([value[0] for value in h_and_g]),
        "full": np.asarray(finite_full),
        "linear": np.einsum("tp,tp->t", gradients, news.news),
    }
    finite_reference["curvature"] = finite_reference["full"] - finite_reference["linear"]
    sens = gradients @ scale.sqrt
    branch = str(config.get("branch", config.get("evidence_level", "P")))
    candidate_spec = dcfg["candidates"]
    cap = configuration_cap(
        candidate_spec,
        fallback=int(dcfg.get("configuration_cap", 0)) or None,
    )
    manifest = dimension_manifest(
        branch,
        gradients[train],
        scale,
        cap,
        abs_tol=float(dcfg.get("rank_abs_tolerance", 0.0)),
        rel_tol=float(dcfg.get("rank_rel_tolerance", 1e-8)),
    )
    candidate_grid = resolve_candidates(candidate_spec, manifest.execution_limit, fallback_cap=cap)
    n_industries = int(daily.shape[1])
    reference_rows = [
        dict(reference="industry_count", k=n_industries),
        dict(
            reference="same_parameter_fraction_as_12_over_144",
            k=int(np.ceil(manifest.n_parameters * 12 / 144)),
        ),
        dict(reference="configuration_cap", k=cap),
        dict(reference="actual_numerical_rank", k=manifest.numerical_rank),
        dict(reference="execution_limit", k=manifest.execution_limit),
    ]
    # These are predeclared geometric reference locations, not extra model
    # candidates.  They make the P-49 relative-budget comparison visible while
    # preserving the complete integer search curve.
    for ratio in (0.25, 0.5, 1.0, 2.0, 3.0):
        reference_rows.append(
            dict(reference=f"k_over_n_{ratio:g}", k=int(np.ceil(ratio * n_industries)))
        )
    pd.DataFrame(reference_rows).to_csv(output / "dimension_budget_references.csv", index=False)
    pd.DataFrame(reference_rows).assign(
        branch=branch,
        n_industries=n_industries,
        n_parameters=manifest.n_parameters,
        execution_limit=manifest.execution_limit,
    ).to_csv(output / "dimension_reference_markers.csv", index=False)
    dimension_reference_markers = reference_rows
    # Learn the extra omitted sensitivity directions for the frozen complement;
    # the selected search grid itself is still capped by the declared budget.
    learned = (
        Directions(
            stored["basis"], stored["eigenvalues"],
            int(stored["basis"].shape[1]), int(stored["basis"].shape[1]),
        )
        if restored_operator
        else learn_directions(
            gradients[train],
            scale,
            min(manifest.numerical_rank, max(candidate_grid) + 3),
            abs_tol=dcfg.get("rank_abs_tolerance", 0.0),
            rel_tol=dcfg.get("rank_rel_tolerance", 1e-8),
        )
    )
    spectrum = gradient_spectrum(gradients[train], scale)
    if not metrics_only:
        np.savez_compressed(
            output / "dimension_spectrum.npz",
            singular_values=spectrum,
            rank_threshold=np.array([manifest.rank_threshold]),
            execution_limit=np.array([manifest.execution_limit]),
        )
    pd.DataFrame([manifest.as_dict()]).to_csv(output / "branch_dimension_manifest.csv", index=False)
    checkpoint("operators_and_directions")
    if not metrics_only:
        np.savez_compressed(
            output / "operator_path.npz",
            industry_daily_values=daily.to_numpy(float),
            industry_daily_dates=daily.index.to_numpy(dtype="datetime64[ns]"),
            industry_names=np.asarray(daily.columns, dtype="U80"),
            trading_calendar=np.asarray(
                daily.attrs.get("trading_calendar", daily.index), dtype="datetime64[ns]"
            ),
            matrices=path.matrices,
            states=path.states,
            centre=path.centre,
            industry_scale=path.scale,
            intercepts=path.intercepts,
            news=news.news,
            delta=news.delta,
            predictions=news.predictions,
            gradients=gradients,
            omega=scale.covariance,
            omega_sqrt=scale.sqrt,
            omega_invsqrt=scale.invsqrt,
            basis=learned.basis,
            eigenvalues=learned.eigenvalues,
            months=idx.astype(str).to_numpy(dtype="U7"),
            path_months=path.index.astype(str).to_numpy(dtype="U7"),
            news_reference_matrices=news.reference_matrices,
            news_origin_states=news.states,
            filtered_covariance=(
                path.filtered_covariance
                if path.filtered_covariance is not None
                else np.empty((0,))
            ),
            predicted_covariance=(
                path.predicted_covariance
                if path.predicted_covariance is not None
                else np.empty((0,))
            ),
            operator_months=path.index.astype(str).to_numpy(dtype="U7"),
        )
        path.diagnostics.to_csv(output / "operator_diagnostics.csv", index=False)
        pd.DataFrame(ridge_scores).to_csv(output / "ridge_selection.csv", index=False)
    retention = []
    selection = []
    n_industries = int(daily.shape[1])
    whitened_news = news.news @ scale.invsqrt
    compressed_whitened = np.zeros_like(whitened_news)
    sensitivity_scores = sens @ learned.basis[:, : max(candidate_grid)]
    sensitivity_total = np.sum(sens**2, axis=1)
    sensitivity_retained = np.cumsum(sensitivity_scores**2, axis=1)
    previous_k = 0
    for k in candidate_grid:
        basis = learned.basis[:, :k]
        added = learned.basis[:, previous_k:k]
        compressed_whitened += (whitened_news @ added) @ added.T
        previous_k = k
        compressed_news = compressed_whitened @ scale.sqrt
        finite_path = output / f"functional_k{k}.csv"
        if not metrics_only and finite_path.is_file():
            finite = pd.read_csv(finite_path, index_col=0, engine="python")
            finite.index = pd.PeriodIndex(finite.index, freq="M")
        else:
            finite = finite_function_errors(
                news,
                scale,
                basis,
                weights,
                fcfg["horizon"],
                fcfg["discount"],
                reference=finite_reference,
                compressed_news=compressed_news,
            )
            if not metrics_only:
                finite.to_csv(finite_path, index_label="realized_month")
        residual_energy = np.maximum(sensitivity_total - sensitivity_retained[:, k - 1], 0.0)
        sens_components = np.column_stack([residual_energy, sensitivity_total])
        func_components = np.column_stack(
            [(finite.full - finite.retained).to_numpy() ** 2, finite.full.to_numpy() ** 2]
        )
        bound_rng = np.random.default_rng([int(config["seed"]), int(k)])
        upper = ratio_bound(
            sens_components[validation],
            dcfg["block_length"],
            dcfg["selection_repetitions"],
            bound_rng,
            dates=idx[validation],
        )
        denom = func_components[validation, 1].sum()
        func_loss = (
            np.sqrt(func_components[validation, 0].sum() / denom) if denom > 1e-24 else np.nan
        )
        selected_ok = (
            np.isfinite(upper)
            and upper <= dcfg["sensitivity_tolerance"]
            and np.isfinite(func_loss)
            and func_loss <= dcfg["functional_tolerance"]
        )
        distance_to_acceptance = None
        if np.isfinite(upper) and np.isfinite(func_loss):
            sensitivity_excess = max(0.0, upper / dcfg["sensitivity_tolerance"] - 1.0)
            functional_excess = max(0.0, func_loss / dcfg["functional_tolerance"] - 1.0)
            distance_to_acceptance = float(np.hypot(sensitivity_excess, functional_excess))
        selection.append(
            dict(
                **budget_report(k, n_industries, manifest.n_parameters),
                sensitivity_loss=(
                    residual_energy[validation].sum() / sensitivity_total[validation].sum()
                ),
                sensitivity_upper_conditional=upper,
                functional_rms_relative=func_loss,
                distance_to_acceptance=distance_to_acceptance,
                passes_provisional_validation=selected_ok,
                reaches_execution_limit=bool(k == manifest.execution_limit),
                within_numerical_rank=bool(k <= manifest.numerical_rank),
            )
        )
        for name, mask in [
            ("Train", train),
            ("Validation", validation),
            ("Final Test", evaluation),
        ]:
            if name == "Final Test" and phase == "validation":
                continue
            retention.append(
                dict(
                    k=k,
                    period=name,
                    method="fixed Train",
                    retention=1 - residual_energy[mask].sum() / sensitivity_total[mask].sum(),
                )
            )
    selected_k, fallback_k, downstream_k, dimension_decision = _dimension_decision(
        selection,
        dcfg["sensitivity_tolerance"],
        dcfg["functional_tolerance"],
    )
    passing = [r["k"] for r in selection if r["passes_provisional_validation"]]
    pd.DataFrame(
        [
            {
                **manifest.as_dict(),
                "executed_candidates": json.dumps(candidate_grid),
                "integer_grid_complete": candidate_grid
                == list(range(1, manifest.execution_limit + 1)),
                "singular_values": json.dumps(spectrum.tolist()),
                "passing_dimensions_provisional": json.dumps(passing),
                "selected_k": selected_k,
                "fallback_k": fallback_k,
                "dimension_decision": dimension_decision,
                "first_order_structural_bound": n_industries
                if np.allclose(wrows, wrows[0])
                else None,
                "calibration_status": "uncalibrated_conditional_selection",
            }
        ]
    ).to_csv(output / "branch_dimension_manifest.csv", index=False)
    # Keep this compatibility name for existing exporters; it now equals the
    # explicitly recorded downstream dimension rather than always using max(k).
    diagnostic_k = downstream_k
    if phase == "test" and test_mode == "confirmatory" and selected_k is None:
        raise ValueError(
            "No candidate passed Validation: confirmatory stable compression unavailable"
        )
    basis = learned.basis[:, :diagnostic_k]
    uwhite = news.news @ scale.invsqrt
    comp = fixed_complement(learned.basis, uwhite[train], diagnostic_k)
    identity_finite = finite_function_errors(
        news,
        scale,
        np.eye(manifest.n_parameters),
        weights,
        fcfg["horizon"],
        fcfg["discount"],
        reference=finite_reference,
        compressed_news=news.news,
    )
    identity_scale = float(np.max(np.abs(identity_finite["full"].to_numpy()), initial=0.0))
    identity_audit = {
        "branch": branch,
        "n_parameters": manifest.n_parameters,
        "max_abs_reconstruction_error": float(
            np.max(np.abs((identity_finite["full"] - identity_finite["retained"]).to_numpy()))
        ),
        "max_abs_linear_curvature_closure": float(
            np.max(
                np.abs(
                    (
                        identity_finite["full"]
                        - identity_finite["linear"]
                        - identity_finite["curvature"]
                    ).to_numpy()
                )
            )
        ),
        "function_scale": identity_scale,
        "relative_reconstruction_error": (
            float(
                np.max(np.abs((identity_finite["full"] - identity_finite["retained"]).to_numpy()))
                / identity_scale
            )
            if identity_scale > 1e-24
            else None
        ),
        "scope": (
            "full identity projection in the fitted coefficient coordinate; "
            "an implementation check, not a learned low-dimensional solution"
        ),
    }
    write_json(output / "identity_projection_audit.json", identity_audit)

    factor_scales = {}

    def standardized_frame(values, prefix):
        """Implement the `standardized_frame` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param values: Input argument used by this operation.
        :param prefix: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        sd = values[train].std(0, ddof=1)
        if (sd <= 1e-14).any():
            raise ValueError(f"Degenerate {prefix} factor")
        factor_scales[prefix] = sd.tolist()
        return pd.DataFrame(
            values / sd, index=idx, columns=[f"{prefix}{j + 1}" for j in range(values.shape[1])]
        )

    op = standardized_frame(uwhite @ basis, "OP")
    compf = standardized_frame(uwhite @ comp, "COMP") if comp.shape[1] else pd.DataFrame(index=idx)
    if not metrics_only:
        op.to_csv(output / "operator_factors.csv", index_label="realized_month")
        compf.to_csv(output / "complement_factors.csv", index_label="realized_month")
    # Overall innovation PCA remains in fixed unwhitened coefficient units.
    _, op_singular, op_vt = np.linalg.svd(
        news.news[train] - news.news[train].mean(0), full_matrices=False
    )
    op_pca_rank = int(np.sum(op_singular > max(1e-14, op_singular[0] * 1e-8)))
    op_pca_dimension = min(diagnostic_k, op_pca_rank)
    op_pca = standardized_frame(news.news @ op_vt[:op_pca_dimension].T, "OPPCA")
    # Same whitened information as OP, different target: centered whitened-news PCA.
    whitened_history = uwhite[train]
    whitened_centered = whitened_history - whitened_history.mean(axis=0)
    _, white_singular, whitened_vt = np.linalg.svd(whitened_centered, full_matrices=False)
    white_rank = int(np.sum(white_singular > max(1e-14, white_singular[0] * 1e-8)))
    white_dimension = min(diagnostic_k, white_rank)
    wnews_pca = standardized_frame(uwhite @ whitened_vt[:white_dimension].T, "WNEWS_PCA")
    write_json(
        output / "representation_rank_manifest.json",
        dict(
            requested_k=diagnostic_k,
            operator_pca_rank=op_pca_rank,
            operator_pca_dimension=op_pca_dimension,
            whitened_pca_rank=white_rank,
            whitened_pca_dimension=white_dimension,
            matching_status="matched"
            if min(op_pca_dimension, white_dimension) == diagnostic_k
            else "unmatched_rank_limit",
        ),
    )
    # Direct function messages: one linear and one finite scalar, both realized-month.
    function_messages = pd.DataFrame(
        {
            "full": finite_reference["full"],
            "linear": finite_reference["linear"],
            "curvature": finite_reference["curvature"],
        },
        index=news.index,
    )
    direct_linear = standardized_frame(function_messages[["linear"]].to_numpy(float), "DIRECTLIN")
    direct_finite = standardized_frame(function_messages[["full"]].to_numpy(float), "DIRECTFIN")
    # Predetermined industry response components; order is the frozen industry order.
    responses = np.array(
        [
            response_components(a, y, fcfg["horizon"], fcfg["discount"])
            for a, y in zip(news.reference_matrices, news.states, strict=True)
        ]
    )
    direct_dimension = min(diagnostic_k, responses.shape[1])
    # Realized response CHANGES use the same origin state and coefficient news.
    responses = np.array(
        [
            response_components(
                a + u.reshape(a.shape, order="F"), y, fcfg["horizon"], fcfg["discount"]
            )
            - response_components(a, y, fcfg["horizon"], fcfg["discount"])
            for a, y, u in zip(news.reference_matrices, news.states, news.news, strict=True)
        ]
    )
    _, response_singular, response_vt = np.linalg.svd(responses[train], full_matrices=False)
    response_rank = int(np.sum(response_singular > response_singular[0] * 1e-8))
    direct_dimension = min(diagnostic_k, response_rank, responses.shape[1])
    # First independent columns in frozen industry order; Train-only rank
    # filtering does not select responses using validation/test pricing losses.
    response_columns = []
    for column in range(responses.shape[1]):
        candidate = responses[train][:, response_columns + [column]]
        singular = np.linalg.svd(candidate, compute_uv=False)
        if np.sum(singular > max(1e-14, singular[0] * 1e-8)) > len(response_columns):
            response_columns.append(column)
        if len(response_columns) == direct_dimension:
            break
    direct_dimension = len(response_columns)
    direct_responses = standardized_frame(responses[:, response_columns], "DIRECTRESP")
    write_json(
        output / "direct_response_manifest.json",
        dict(
            requested_k=diagnostic_k,
            actual_dimension=direct_dimension,
            industry_indices=response_columns,
            selection="first Train-independent columns in frozen industry order",
        ),
    )
    compressed_news = ((uwhite @ basis) @ basis.T) @ scale.sqrt
    selected_finite = finite_function_errors(
        news,
        scale,
        basis,
        weights,
        fcfg["horizon"],
        fcfg["discount"],
        reference=finite_reference,
        compressed_news=compressed_news,
    )
    linear_k = np.einsum("tp,tp->t", gradients, compressed_news)
    compressed_linear = standardized_frame(linear_k[:, None], "LINEAR_K")
    compressed_finite = standardized_frame(selected_finite[["retained"]].to_numpy(), "FINITE_K")
    first_order = np.array(
        [
            propagation_value_gradient(a, y, w, 1, fcfg["discount"])[1]
            for a, y, w in zip(news.reference_matrices, news.states, wrows, strict=True)
        ]
    )
    first_order_message = standardized_frame(
        np.einsum("tp,tp->t", first_order, news.news)[:, None], "FIRSTORDER"
    )
    pd.DataFrame(
        {
            "run_id": run["run_id"],
            "origin_month": (idx - 1).astype(str),
            "gradient_asof": (idx - 1).astype(str),
            "news_asof": idx.astype(str),
            "unit_id": "Train-standardized_industry_returns",
            "realized_month": idx.astype(str),
            "k": int(diagnostic_k),
            "linear_full": function_messages["linear"].to_numpy(float),
            "linear_k": linear_k,
            "finite_full": function_messages["full"].to_numpy(float),
            "finite_k": selected_finite["retained"].to_numpy(float),
            "curvature_full": function_messages["curvature"].to_numpy(float),
            "curvature_k": selected_finite["retained"].to_numpy(float) - linear_k,
            "direct_response_dimension": int(direct_dimension),
            "horizon": int(fcfg["horizon"]),
            "discount": float(fcfg["discount"]),
            "units": "function_level_change; generated at realized month from origin-known state",
        }
    ).to_csv(output / "economic_messages.csv", index_label="message_row")
    daily_market = getattr(bundle, "donor_market_daily", None)
    if daily_market is None:
        daily_market = daily.mean(axis=1)
    else:
        daily_market = daily_market.reindex(daily.index)
        if daily_market.isna().any():
            raise ValueError("Donor market return is missing on retained operator dates")
    q_daily = np.log(daily_market.rolling(22).std().clip(lower=1e-10))
    q = q_daily.groupby(q_daily.index.to_period("M")).last()
    tq = q.loc[s["train_start"] : s["train_end"]]
    q = (q - tq.mean()) / tq.std()
    donors = getattr(bundle, "donor_monthly", None)
    if donors is None:
        donors = compound_daily_returns(daily)
    rf = bundle.factors_monthly["RF"]
    donor_excess = excess_returns(donors, rf)
    test_excess = excess_returns(bundle.size_bm_monthly, rf)
    if not metrics_only:
        pricing_inputs = output / "pricing_inputs"
        pricing_inputs.mkdir(parents=True, exist_ok=True)
        for input_name, values in (
            ("donor_excess", donor_excess),
            ("test_excess", test_excess),
            ("rf", rf),
            ("origin_state", q),
        ):
            values.to_csv(pricing_inputs / (input_name + ".csv"), index_label="month")
    ff = bundle.factors_monthly.drop(columns="RF")
    ff3 = ff[["Mkt-RF", "SMB", "HML"]]
    benchmark_cfg = config.get("benchmarks", {})
    benchmark_columns = benchmark_cfg.get("factors", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])
    missing_benchmarks = set(benchmark_columns) - set(ff.columns)
    if missing_benchmarks:
        raise ValueError(f"Configured benchmark factors are missing: {sorted(missing_benchmarks)}")
    benchmark = ff[benchmark_columns]
    benchmark_name = benchmark_cfg.get("name", "FF5_MOM")
    if not benchmark_name or not str(benchmark_name).replace("_", "").isalnum():
        raise ValueError("benchmarks.name must be a nonempty alphanumeric/underscore label")
    pconfig = PricingConfig(**config["pricing"])
    models = {
        "MARKET": ff[["Mkt-RF"]],
        "FF3": ff3,
        benchmark_name: benchmark,
        benchmark_name + "_OP": benchmark.join(op),
        benchmark_name + "_OPPCA": benchmark.join(op_pca),
        benchmark_name + "_WNEWS_PCA": benchmark.join(wnews_pca),
        benchmark_name + "_DIRECTLIN": benchmark.join(direct_linear),
        benchmark_name + "_DIRECTFIN": benchmark.join(direct_finite),
        benchmark_name + "_LINEAR_K": benchmark.join(compressed_linear),
        benchmark_name + "_FINITE_K": benchmark.join(compressed_finite),
        benchmark_name + "_FIRSTORDER": benchmark.join(first_order_message),
        benchmark_name + "_DIRECTRESP": benchmark.join(direct_responses),
        benchmark_name + "_OP_COMP": benchmark.join(op).join(compf),
    }
    origin_q = q.reindex(idx - 1).set_axis(idx)
    state_expansion = op.copy()
    for column in op:
        state_expansion[f"{column}:q"] = op[column] * origin_q
        state_expansion[f"{column}:q2"] = op[column] * (
            origin_q**2 - float(np.mean(origin_q[train] ** 2))
        )
    models[benchmark_name + "_STATE_BASIS"] = benchmark.join(state_expansion)
    economic_input = config.get("economic", {}).get("independent_messages")
    b9_provenance = None
    if economic_input:
        independent = pd.read_csv(economic_input, engine="python")
        required = {"realized_month", "published_at", "economic_message", "source", "unit"}
        if not required.issubset(independent):
            raise ValueError("B9 requires independent source, release, units and economic_message")
        independent.index = pd.PeriodIndex(independent.realized_month, freq="M")
        if independent.index.has_duplicates:
            raise ValueError("B9 must contain one independent message per realized month")
        releases = pd.to_datetime(independent.published_at, utc=True, format="mixed")
        if releases.isna().any():
            raise ValueError("B9 requires a finite published_at timestamp for every message")
        # A message can be released in an earlier month than the realized
        # outcome.  Requiring the release month to equal realized_month would
        # incorrectly reject legitimate point-in-time data.  The only legal
        # restriction is that the release is available by the realized month
        # end, while the predictor cutoff must precede the realized month.
        realized_start = independent.index.to_timestamp(how="start").tz_localize("UTC")
        realized_end = independent.index.to_timestamp(how="end").tz_localize("UTC")
        if (releases.to_numpy() > realized_end.to_numpy()).any():
            raise ValueError("B9 message was published after its realized month")
        cutoff_column = next(
            (c for c in ("forecast_cutoff", "origin_at", "fit_end") if c in independent), None
        )
        if cutoff_column is None:
            raise ValueError("B9 requires the past-only forecast_cutoff/origin_at/fit_end")
        cutoffs = (
            pd.to_datetime(independent[cutoff_column], utc=True, format="mixed")
        )
        if cutoffs.isna().any() or (
            cutoffs.to_numpy() >= realized_start.to_numpy()
        ).any():
            raise ValueError("B9 economic message predictor used current/future information")
        realized = independent.economic_message.reindex(idx).to_numpy(float)
        available = realized[train][np.isfinite(realized[train])]
        sd = np.std(available, ddof=1) if len(available) > 1 else np.nan
        if not np.isfinite(sd) or sd <= 1e-14:
            raise ValueError("B9 has no independent training signal")
        models[benchmark_name + "_ECONOMIC"] = benchmark.join(
            pd.DataFrame({"ECONOMIC": realized / sd}, index=idx)
        )
        b9_provenance = independent.assign(
            realized_month=independent.index.astype(str),
            published_at=releases.astype(str),
            forecast_cutoff=cutoffs.astype(str),
            standardized_message=independent.economic_message.astype(float) / sd,
        )[
            [
                "realized_month",
                "published_at",
                "forecast_cutoff",
                "source",
                "unit",
                "standardized_message",
            ]
        ]
        b9_provenance.to_csv(output / "B9_economic_input_audit.csv", index=False)
        write_json(
            output / "B9_status.json",
            {
                "status": "executed",
                "executed": True,
                "economic_mechanism_authorized": False,
                "source_file": str(Path(economic_input).resolve()),
                "release_rule": "published_at <= realized_month_end; predictor cutoff < realized_month",
                "standardization": "Train finite-message standard deviation only",
                "n_messages": int(len(b9_provenance)),
                "first_realized_month": str(independent.index.min()),
                "last_realized_month": str(independent.index.max()),
            },
        )
    # Pure random direction comparator seed fixed before Test; distribution saved below.
    # Independent seeded stream; results cannot depend on other modules' RNG use.
    random_rng = np.random.default_rng([int(config["seed"]), 9001])
    random_repetitions = int(dcfg.get("random_pricing_repetitions", 0))
    distribution_size = max(100, random_repetitions)
    random_bases = [
        np.linalg.qr(random_rng.normal(size=(basis.shape[0], diagnostic_k)))[0]
        for _ in range(distribution_size)
    ]
    random_basis = random_bases[0]
    randomf = standardized_frame(uwhite @ random_basis, "RAND")
    models[benchmark_name + "_RANDOM"] = benchmark.join(randomf)
    random_losses = [retention_loss(sens[validation], vb) for vb in random_bases]
    write_json(
        output / "random_direction_audit.json",
        {
            "seed": config["seed"],
            "stream_address": [int(config["seed"]), 9001],
            "n_subspaces": distribution_size,
            "validation_function_losses": random_losses,
            "pricing_repetitions_requested": random_repetitions,
            "pricing_status": "executed" if random_repetitions else "not_executed",
            "scope": (
                "independent random-subspace distribution; empirical quantiles are not a "
                "permutation p-value or an unconditional significance level"
            ),
        },
    )
    # Baseline APIs are native past-donor methods, not final Test refits.
    from ..models.baselines import (
        connectedness_summary,
        generalized_fevd,
        rolling_factor_scores,
        sequential_spanning,
        shrunk_return_sdf,
    )

    supplement_config = config.get("supplement", {})
    pricing_audit_block_length = int(
        supplement_config.get("pricing_audit_block_length", dcfg["block_length"])
    )
    pca_window = int(supplement_config.get("pca_window", 120))
    pca_min_obs = int(supplement_config.get("pca_min_obs", 96))
    for method in ["return_pca", "rp_pca"]:
        scores = rolling_factor_scores(
            donor_excess,
            k=min(diagnostic_k, donor_excess.shape[1]),
            window=pca_window,
            min_obs=pca_min_obs,
            method=method,
        )
        scores = scores.scores
        scores.index = scores.index.to_period("M")
        models[benchmark_name + "_" + method.upper()] = benchmark.join(scores, rsuffix="_" + method)
    # Complete uncompressed news model has its own fixed regularization; it is
    # not engineered to collapse to the retained model after inspecting Test.
    highdim = standardized_frame(uwhite, "ALLNEWS")
    models[benchmark_name + "_ALLNEWS"] = benchmark.join(highdim)
    connected = []
    network_rows = []
    innovation_covariances = []
    pair_targets = adjacent_pairs(daily)
    scaled_daily = (daily.to_numpy() - path.centre) / path.scale
    for period, a, c in zip(path.index, path.matrices, path.intercepts):
        positions = np.flatnonzero(daily.index.to_period("M") <= period)
        pos = positions[-1]
        selected_pairs = pair_targets[pair_targets <= pos][-config["operator"]["window"] :]
        residual = scaled_daily[selected_pairs] - scaled_daily[selected_pairs - 1] @ a.T - c
        covariance = np.cov(residual, rowvar=False) + 1e-8 * np.eye(len(a))
        innovation_covariances.append(covariance)
        dy = connectedness_summary(generalized_fevd(a, covariance, horizon=22))
        connected.append(float(dy["total_percent"]))
        network_rows.append(
            dict(
                month=str(period),
                measure="DY",
                total_percent=dy["total_percent"],
                from_others=dy["from_others_percent"],
                to_others=dy["to_others_percent"],
                net=dy["net_to_others_percent"],
            )
        )
    level = pd.Series(connected, index=path.index, name="DY_total_connectedness")
    # Scalar connectedness change is a descriptive generated update, not DNI.
    dy_change = level.diff().reindex(idx)
    dy_train = dy_change.loc[s["train_start"] : s["train_end"]]
    dy_change = dy_change / dy_train.std()
    models[benchmark_name + "_DY_CHANGE"] = benchmark.join(dy_change)
    from ..models.frequency_network import band_summary, frequency_fevd

    frequency_levels = []
    for period, a, covariance in zip(
        path.index, path.matrices, innovation_covariances, strict=True
    ):
        bands = frequency_fevd(a, covariance, horizon=22, n_fft=128)
        row = {"month": period}
        for band in ("short", "long"):
            measure = band_summary(bands[band])
            row[band] = measure["frequency_weighted_total_percent"]
            network_rows.append(
                dict(month=str(period), measure="finite_VMA_frequency_" + band, **measure)
            )
        frequency_levels.append(row)
    pd.DataFrame(network_rows).to_csv(output / "network_connectedness.csv", index=False)
    freq = pd.DataFrame(frequency_levels).set_index("month").diff().reindex(idx)
    freq /= freq.loc[s["train_start"] : s["train_end"]].std()
    freq.columns = ["FREQ_CHANGE_" + c.upper() for c in freq.columns]
    models[benchmark_name + "_FREQ_CHANGE"] = benchmark.join(freq)
    vol_change = q.diff().rename("VOL_CHANGE")
    vol_change /= vol_change.loc[s["train_start"] : s["train_end"]].std()
    models[benchmark_name + "_VOL_CHANGE"] = benchmark.join(vol_change)
    penalty_by_model = {}
    if config.get("pricing_controls", {}).get("common_coordinate_penalty", False):
        from ..models.penalties import common_penalty

        # f = M'v; all transforms are learned/frozen in Train.
        transforms = {
            benchmark_name + "_OP": basis / np.asarray(factor_scales["OP"]),
            benchmark_name + "_OPPCA": scale.sqrt
            @ op_vt[:op_pca_dimension].T
            / np.asarray(factor_scales["OPPCA"]),
            benchmark_name + "_WNEWS_PCA": whitened_vt[:white_dimension].T
            / np.asarray(factor_scales["WNEWS_PCA"]),
            benchmark_name + "_RANDOM": random_basis / np.asarray(factor_scales["RAND"]),
            benchmark_name + "_ALLNEWS": np.eye(len(basis)) / np.asarray(factor_scales["ALLNEWS"]),
        }
        base_scale = benchmark.loc[s["train_start"] : s["train_end"]].std(ddof=1).to_numpy()
        for name, transform in transforms.items():
            k_common = transform.shape[1]
            matrix = np.zeros((len(base_scale) + len(transform), len(base_scale) + k_common))
            matrix[: len(base_scale), : len(base_scale)] = np.diag(base_scale)
            matrix[len(base_scale) :, len(base_scale) :] = transform
            new_name = name + "_COMMON_PENALTY"
            models[new_name] = models[name]
            penalty_by_model[new_name] = common_penalty(matrix).tolist()
        write_json(
            output / "penalty_coordinate_manifest.json",
            dict(
                coordinates="common Train benchmark units and whitened news",
                models=list(penalty_by_model),
            ),
        )
    external_audit = []
    from ..models.external_benchmarks import load_external_benchmark

    for label, contract in config.get("external_benchmarks", {}).items():
        if not str(label).replace("_", "").isalnum():
            raise ValueError("External benchmark labels must be alphanumeric/underscore")
        external = load_external_benchmark(contract, latest_month=end)
        models[benchmark_name + "_" + label] = benchmark.join(external)
        models[benchmark_name + "_OP_" + label] = benchmark.join(op).join(external)
        left_span = sequential_spanning(op, external)
        right_span = sequential_spanning(external, op)
        for direction, pair in (("OP_on_external", left_span), ("external_on_OP", right_span)):
            for field, values in zip(("residuals", "coefficients"), pair, strict=True):
                values.to_csv(output / f"spanning_{label}_{direction}_{field}.csv")
        external_audit.append(dict(label=label, **contract))
    write_json(output / "external_benchmark_contracts.json", external_audit)
    results = {}
    summaries = []
    write_json(output / "factor_training_scales.json", factor_scales)
    # Calendar alignment, test payoffs, instruments and the fixed pre-Test W0
    # do not depend on the candidate factor model.  Reuse them only within this
    # pipeline replica; all resampled inputs still receive a fresh cache.
    pricing_cache = build_pricing_shared_cache(
        donor_excess,
        test_excess,
        benchmark,
        rf,
        state=q if pconfig.conditional or pconfig.evaluation_conditional else None,
        evaluation_start=start,
        evaluation_end=end,
        config=pconfig,
    )
    from .pricing_audit import load_saved_results
    legacy_pricing = load_saved_results(output) if (output / "pricing").is_dir() else {}
    legacy_pricing = {
        name: result for name, result in legacy_pricing.items()
        if (output / "pricing" / name / "pricing_summary.json").is_file()
        and all(hasattr(result, field) for field in (
            "predictions", "pricing_errors", "euler_moments", "diagnostics",
            "evaluation_weight", "summary",
        ))
    }
    pricing_items = []
    for name, factors in list(models.items()):
        if not metrics_only:
            factor_path = output / "factor_inputs" / (name + ".csv")
            factor_path.parent.mkdir(parents=True, exist_ok=True)
            if factor_path.is_file():
                saved_factors = pd.read_csv(factor_path, index_col=0, engine="python")
                saved_factors.index = pd.PeriodIndex(saved_factors.index, freq="M")
                factors = saved_factors.apply(pd.to_numeric, errors="coerce")
                models[name] = factors
            else:
                factors.to_csv(factor_path, index_label="realized_month")
        checkpoint("pricing_" + name)
        pricing_items.append((name, factors))

    def fit_pricing_model(item):
        """Implement the `fit_pricing_model` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param item: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        name, factors = item
        if name in legacy_pricing:
            return name, legacy_pricing[name]
        traditional = [c for c in benchmark if c in factors]
        result = evaluate_pricing(
            donor_excess,
            test_excess,
            factors,
            rf,
            state=q if pconfig.conditional or pconfig.evaluation_conditional else None,
            evaluation_start=start,
            evaluation_end=end,
            traditional_columns=traditional,
            config=(
                replace(pconfig, factor_penalty=penalty_by_model[name])
                if name in penalty_by_model
                else replace(pconfig, conditional=False)
                if name.endswith("_STATE_BASIS")
                else pconfig
            ),
            shared_cache=pricing_cache,
            retain_parameter_histories=not metrics_only,
        )
        if not metrics_only:
            result.save(output / "pricing" / name)
        return name, result

    pricing_workers = max(1, int(config.get("resources", {}).get("workers", 1)))
    if pricing_workers == 1:
        fitted_pricing = [fit_pricing_model(item) for item in pricing_items]
    else:
        with ThreadPoolExecutor(max_workers=pricing_workers) as executor:
            fitted_pricing = list(executor.map(fit_pricing_model, pricing_items))
    for name, result in fitted_pricing:
        results[name] = result
        summaries.append(dict(model=name, **result.summary))
    random_errors = {0: results[benchmark_name + "_RANDOM"].pricing_errors}
    random_rows = [
        {
            "repetition": j,
            "validation_function_loss": float(random_losses[j]),
            "pricing_loss_bps_month": None,
            "n_months": None,
            "status": "not_executed",
        }
        for j in range(distribution_size)
    ]
    random_rows[0].update(
        pricing_loss_bps_month=results[benchmark_name + "_RANDOM"].summary[
            "pricing_loss_bps_month"
        ],
        n_months=results[benchmark_name + "_RANDOM"].summary["pricing_n_common_months"],
        status="ok",
    )
    # Random-pricing repetitions are expensive and historically were only
    # written as one aggregate file after the whole batch finished.  Reuse a
    # complete prior distribution when it matches the requested repetition
    # count; otherwise each completed repetition is checkpointed below.
    random_distribution_path = output / "random_pricing_distribution.csv"
    random_common_path = output / "random_pricing_common_panel.json"
    cached_random = False
    if random_repetitions > 0 and random_distribution_path.is_file() and random_common_path.is_file():
        try:
            cached = pd.read_csv(random_distribution_path)
            cached = cached[cached["repetition"].between(0, random_repetitions - 1)]
            cached_ok = len(cached) == random_repetitions and (cached["status"] == "ok").all()
            if cached_ok:
                for row in cached.to_dict("records"):
                    random_rows[int(row["repetition"])] = row
                cached_random = True
        except (OSError, ValueError, KeyError, pd.errors.ParserError):
            cached_random = False

    def fit_random_pricing(j):
        """Implement the `fit_random_pricing` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param j: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        factor = standardized_frame(uwhite @ random_bases[j], f"RAND{j}")
        frame = benchmark.join(factor)
        try:
            trial = evaluate_pricing(
                donor_excess,
                test_excess,
                frame,
                rf,
                state=q if pconfig.conditional or pconfig.evaluation_conditional else None,
                evaluation_start=start,
                evaluation_end=end,
                traditional_columns=list(benchmark.columns),
                config=pconfig,
                shared_cache=pricing_cache,
                retain_parameter_histories=not metrics_only,
            )
            return j, trial.pricing_errors, {
                "pricing_loss_bps_month": trial.summary["pricing_loss_bps_month"],
                "n_months": trial.summary["pricing_n_common_months"],
                "status": "ok",
            }
        except ValueError as error:
            return j, None, {"status": f"failed: {error}"}

    if not cached_random:
        random_indices = []
        checkpoint_dir = output / "random_pricing_checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for j in range(1, min(random_repetitions, distribution_size)):
            error_path = checkpoint_dir / f"rep_{j:04d}.csv"
            meta_path = checkpoint_dir / f"rep_{j:04d}.json"
            if error_path.is_file() and meta_path.is_file():
                try:
                    errors = pd.read_csv(error_path, index_col=0, engine="python")
                    errors.index = pd.PeriodIndex(errors.index, freq="M")
                    update = json.loads(meta_path.read_text(encoding="utf-8"))
                    random_errors[j] = errors
                    random_rows[j].update(update)
                    continue
                except (OSError, ValueError, KeyError, json.JSONDecodeError, pd.errors.ParserError):
                    pass
            random_indices.append(j)

        def checkpoint_random_result(j, errors, update):
            """Implement the `checkpoint_random_result` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param j: Input argument used by this operation.
            :param errors: Input argument used by this operation.
            :param update: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            if errors is not None:
                errors.to_csv(checkpoint_dir / f"rep_{j:04d}.csv")
                (checkpoint_dir / f"rep_{j:04d}.json").write_text(
                    json.dumps(update, sort_keys=True), encoding="utf-8"
                )
            return j, errors, update

        def fit_and_checkpoint(j):
            """Implement the `fit_and_checkpoint` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param j: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            result = fit_random_pricing(j)
            return checkpoint_random_result(*result)

        if pricing_workers == 1:
            fitted_random = [fit_and_checkpoint(j) for j in random_indices]
        else:
            with ThreadPoolExecutor(max_workers=pricing_workers) as executor:
                fitted_random = list(executor.map(fit_and_checkpoint, random_indices))
        for j, errors, update in fitted_random:
            if errors is not None:
                random_errors[j] = errors
            random_rows[j].update(update)
    else:
        random_errors = {0: results[benchmark_name + "_RANDOM"].pricing_errors}
    from ..models.pricing import pricing_loss

    op_errors = results[benchmark_name + "_OP"].pricing_errors
    if cached_random:
        random_common = json.loads(random_common_path.read_text(encoding="utf-8"))
        random_calendar = pd.PeriodIndex(random_common.get("months", []), freq="M")
        random_values = []
        for row in random_rows:
            if row.get("common_panel_loss_bps_month") is not None:
                random_values.append(float(row["common_panel_loss_bps_month"]))
        op_common_loss = random_common.get("op_loss_bps_month")
    else:
        random_calendar = op_errors.index[np.isfinite(op_errors).all(axis=1)]
        for errors in random_errors.values():
            random_calendar = random_calendar.intersection(
                errors.index[np.isfinite(errors).all(axis=1)]
            )
        random_values = []
        for j, errors in random_errors.items():
            loss = pricing_loss(errors.loc[random_calendar]) if len(random_calendar) else None
            random_rows[j].update(common_panel_loss_bps_month=loss, common_panel_months=len(random_calendar))
            if loss is not None:
                random_values.append(loss)
        op_common_loss = pricing_loss(op_errors.loc[random_calendar]) if len(random_calendar) else None
    write_json(
        output / "random_pricing_common_panel.json",
        dict(
            months=random_calendar.astype(str).tolist(),
            assets=op_errors.columns.tolist(),
            successful_subspaces=len(random_errors),
            requested_subspaces=random_repetitions,
            op_loss_bps_month=op_common_loss,
            random_loss_quantiles=(
                dict(
                    zip(
                        ("q05", "q50", "q95"),
                        np.quantile(random_values, [0.05, 0.5, 0.95]).tolist(),
                        strict=True,
                    )
                )
                if random_values
                else None
            ),
            op_empirical_percentile=(
                float(np.mean(np.asarray(random_values) <= op_common_loss))
                if random_values and op_common_loss is not None
                else None
            ),
            scope="descriptive common-panel distribution, not a permutation p-value",
        ),
    )
    pd.DataFrame(random_rows).to_csv(output / "random_pricing_distribution.csv", index=False)
    if config.get("benchmarks", {}).get("kns_l2", True):
        from ..models.kns import comparable_kns_result, sequential_kns_l2

        checkpoint("native_kns_l2")
        native_kns = sequential_kns_l2(
            donor_excess,
            test_excess,
            benchmark["Mkt-RF"],
            rf,
            window=int(supplement_config.get("kns_window", pconfig.sdf_window)),
            min_obs=int(supplement_config.get("kns_min_obs", pconfig.sdf_min_obs)),
            evaluation_start=start,
            evaluation_end=end,
            input_kind="donor_characteristic_portfolios"
            if getattr(bundle, "donor_monthly", None) is not None
            else "input_matched_variant",
        )
        if not metrics_only:
            native_kns.save(output / "native_kns")
        kns = comparable_kns_result(
            native_kns,
            results[benchmark_name],
            test_excess,
            rf,
            config=pconfig,
            state=q
            if (
                pconfig.conditional
                if pconfig.evaluation_conditional is None
                else pconfig.evaluation_conditional
            )
            else None,
        )
        if not metrics_only:
            kns.save(output / "pricing/KNS_L2")
        results["KNS_L2"] = kns
        summaries.append(dict(model="KNS_L2", **kns.summary))
    checkpoint("ridge_return_sdf")
    ridge_return = shrunk_return_sdf(
        donor_excess,
        test_excess,
        rf,
        state=q if pconfig.conditional or pconfig.evaluation_conditional else None,
        evaluation_start=start,
        evaluation_end=end,
        config=pconfig,
        shared_cache=pricing_cache,
        retain_parameter_histories=not metrics_only,
    )
    if not metrics_only:
        ridge_return.save(output / "pricing" / "RIDGE_RETURN_SDF")
    results["RIDGE_RETURN_SDF"] = ridge_return
    summaries.append(dict(model="RIDGE_RETURN_SDF", **ridge_return.summary))
    # Across all methods, identical legal evaluation months for every paired comparison.
    common = set(results[benchmark_name].pricing_errors.dropna().index)
    for r in results.values():
        common &= set(r.pricing_errors.dropna().index)
    from ..models.pricing import pricing_loss

    common = sorted(common)
    euler_common = set(results[benchmark_name].euler_moments.dropna().index)
    for r in results.values():
        euler_common &= set(r.euler_moments.dropna().index)
    euler_common = sorted(euler_common)
    for record in summaries:
        record["matched_pricing_months"] = len(common)
        record["matched_pricing_loss_bps_month"] = (
            pricing_loss(results[record["model"]].pricing_errors.loc[common]) if common else None
        )
        record["matched_euler_months"] = len(euler_common)
        rr = results[record["model"]]
        avg = rr.euler_moments.loc[euler_common].mean().to_numpy()
        record["matched_euler_distance"] = (
            float(np.sqrt(max(0, avg @ rr.evaluation_weight.to_numpy() @ avg)))
            if euler_common
            else None
        )
    model_comparison = pd.DataFrame(summaries).drop(
        columns=["pricing_asset_counts", "riskfree_euler_mean"]
    )
    model_comparison.to_csv(output / "model_comparison.csv", index=False)
    audit_summary, audit_tables = write_pricing_audit(
        output / "pricing_audit",
        route=branch,
        results=results,
        benchmark=benchmark_name,
        evaluation_start=start,
        evaluation_end=end,
        tolerance=config["inference"]["pricing_noninferiority_bps"] / 10000,
        block_length=pricing_audit_block_length,
        n_bootstrap=int(
            config["inference"].get(
                "pricing_audit_resamples",
                config["inference"].get("conditional_repetitions", 499),
            )
        ),
        seed=int(config["seed"]),
        phase=phase,
        run_id=run["run_id"],
        interval_method=config["inference"].get("pricing_interval_method", "basic_centered"),
        allow_noncontiguous=bool(
            config.get("supplement", {}).get("allow_noncontiguous_calendar", False)
        ),
        calibration=json.loads(Path(config["inference"]["calibration_file"]).read_text())
        if config["inference"].get("calibration_file")
        else None,
        return_tables=True,
    )
    paired_table = audit_tables["paired_losses"]
    family_records = []
    for family in config.get("pricing_assets", {}).get("additional_families", []):
        total = evaluation_asset_family(bundle, family, daily)
        if total is None or total.empty:
            family_records.append(dict(family=family, status="input_unavailable"))
            continue
        destination = output / "pricing_families" / family
        family_results = {}
        family_excess = excess_returns(total, rf)
        family_cache = build_pricing_shared_cache(
            donor_excess,
            family_excess,
            benchmark,
            rf,
            state=q if pconfig.conditional or pconfig.evaluation_conditional else None,
            evaluation_start=start,
            evaluation_end=end,
            config=pconfig,
        )
        for name, factors in models.items():
            cfg = (
                replace(pconfig, factor_penalty=penalty_by_model[name])
                if name in penalty_by_model
                else replace(pconfig, conditional=False)
                if name.endswith("_STATE_BASIS")
                else pconfig
            )
            fitted = evaluate_pricing(
                donor_excess,
                family_excess,
                factors,
                rf,
                state=q if cfg.conditional or cfg.evaluation_conditional else None,
                evaluation_start=start,
                evaluation_end=end,
                traditional_columns=[c for c in benchmark if c in factors],
                config=cfg,
                shared_cache=family_cache,
                retain_parameter_histories=not metrics_only,
            )
            fitted.save(destination / "pricing" / name)
            family_results[name] = fitted
        write_pricing_audit(
            destination / "pricing_audit",
            route=branch + ":" + family,
            results=family_results,
            benchmark=benchmark_name,
            evaluation_start=start,
            evaluation_end=end,
            n_bootstrap=int(config["inference"].get("pricing_audit_resamples", 4999)),
            block_length=pricing_audit_block_length,
            seed=int(config["seed"]),
            phase=phase,
            run_id=run["run_id"],
            allow_noncontiguous=bool(
                config.get("supplement", {}).get("allow_noncontiguous_calendar", False)
            ),
        )
        family_records.append(
            dict(
                family=family,
                status="executed",
                n_assets=total.shape[1],
                input_sha256=frame_digest(total),
                scope=(
                    "test-only separated assets"
                    if getattr(bundle, "separation_manifest", None) is not None
                    else "public potentially overlapping assets"
                ),
                methods=list(family_results),
                native_return_sdf_comparators="primary family only",
            )
        )
    write_json(output / "pricing_asset_families.json", family_records)
    aug = results[benchmark_name + "_OP"]
    pricing_visual = []
    inference = {}
    canonical = paired_table.loc[paired_table.comparison_id == "op_vs_base_pricing"]
    for _, record in canonical.iterrows():
        pricing_visual.append(
            dict(
                model=record.left_model,
                metric="pricing_rmse_increment",
                estimate=-record.delta_bps_month,
                lower=-record.ci_upper_bps_month if pd.notna(record.ci_upper_bps_month) else None,
                upper=-record.ci_lower_bps_month if pd.notna(record.ci_lower_bps_month) else None,
                sample_id=record.sample_id,
                inference_scope=record.inference_scope,
            )
        )
    # Compatibility keys are generated from the new comparison samples and basic bounds.
    for _, record in paired_table[paired_table.endpoint == "pricing"].iterrows():
        value = dict(
            difference_monthly_decimal=record.delta_bps_month / 1e4,
            upper_one_sided=record.upper_one_sided_bps_month / 1e4
            if pd.notna(record.upper_one_sided_bps_month)
            else None,
            tolerance_monthly_decimal=config["inference"]["pricing_noninferiority_bps"] / 1e4,
            noninferior=record.decision_status == "noninferior",
            sample_id=record.sample_id,
            scope=record.inference_scope,
            formal_decision="unavailable_uncalibrated",
        )
        if record.comparison_id == "h3_fullnews_pricing":
            inference["retained_vs_" + benchmark_name + "_ALLNEWS"] = value
        if record.comparison_id == "op_vs_base_pricing":
            inference[record.left_model] = value
    span = sequential_spanning(op, benchmark, window=120, min_obs=96)
    for name, frame in zip(["residuals", "coefficients"], span):
        frame.to_csv(output / f"spanning_{name}.csv", index_label="month")
    riskprices = []
    legal = aug.fmb_lambdas.dropna()
    if len(legal) >= 24:
        hac = hac_mean(legal.to_numpy())
        names = list(legal.columns)
        opcols = [j for j, n in enumerate(names) if str(n).startswith("OP")]
        inference["new_price_joint"] = wald_test(
            hac.estimate[opcols], hac.covariance[np.ix_(opcols, opcols)]
        )
        for j, n in enumerate(names):
            riskprices.append(
                dict(
                    factor=n,
                    estimate=hac.estimate[j],
                    lower=hac.lower[j],
                    upper=hac.upper[j],
                    scope="conditional HAC; uncalibrated generated factors",
                )
            )
    # Complement equivalence concerns donor mimicking RETURNS, not raw news means.
    from ..models.baselines import freeze_mimicking_risk_budget, sequential_mimicking_portfolios

    complement_visual = []
    if compf.shape[1]:
        complement_window = int(supplement_config.get("complement_window", 60))
        complement_min_obs = int(supplement_config.get("complement_min_obs", 48))
        complement_leverage = float(
            supplement_config.get("complement_max_gross_leverage", 3.0)
        )
        complement_correlation = float(
            supplement_config.get("complement_minimum_correlation", 0.10)
        )
        try:
            risk_budget = freeze_mimicking_risk_budget(
                donor_excess,
                compf,
                s["train_end"],
                window=complement_window,
                min_obs=complement_min_obs,
                max_gross_leverage=complement_leverage,
                minimum_correlation=complement_correlation,
            )
            mimic = sequential_mimicking_portfolios(
                donor_excess,
                compf,
                window=complement_window,
                min_obs=complement_min_obs,
                max_gross_leverage=complement_leverage,
                minimum_correlation=complement_correlation,
                risk_budget=risk_budget,
            )
            budget_status = "Train frozen annual 10% risk target"
        except ValueError as error:
            # Failure is part of the registered evidence, never a pass for H3.
            mimic = sequential_mimicking_portfolios(
                donor_excess,
                compf,
                window=complement_window,
                min_obs=complement_min_obs,
                max_gross_leverage=complement_leverage,
                minimum_correlation=complement_correlation,
            )
            budget_status = f"exploratory time-varying risk scale; Train budget failed: {error}"
        if not metrics_only:
            mimic.save(output / "complement_mimicking")
        mr = mimic.gross_returns
        mr.index = mr.index.to_period("M")
        if isinstance(mr, tuple):
            mr = mr[0]
        if not metrics_only:
            mr.to_csv(output / "complement_mimicking_returns.csv", index_label="month")
        from .inference import simultaneous_alpha_blocks

        paired_mimic = mr.join(benchmark, how="inner").loc[start:end].dropna()
        maxstat = simultaneous_alpha_blocks(
            paired_mimic[list(mr.columns)].to_numpy(),
            paired_mimic[list(benchmark.columns)].to_numpy(),
            dates=paired_mimic.index,
            tolerance=config["inference"]["alpha_equivalence_bps"] / 1e4,
            block_length=int(
                supplement_config.get("complement_block_length", dcfg["block_length"])
            ),
            n_bootstrap=config["inference"].get("pricing_audit_resamples", 4999),
            seed=config["seed"],
            minimum_months=int(
                supplement_config.get("complement_min_inference_months", 24)
            ),
            allow_noncontiguous=bool(
                supplement_config.get("complement_allow_noncontiguous_calendar", False)
            ),
        )
        maxstat["risk_budget_status"] = budget_status
        maxstat["directions"] = list(mr.columns)
        draws = maxstat.pop("draws", None)
        if draws is not None and not metrics_only:
            np.savez_compressed(
                output / "complement_alpha_draws.npz",
                draws=draws,
                months=paired_mimic.index.astype(str).to_numpy(dtype="U7"),
            )
        write_json(output / "complement_maxstat.json", maxstat)
        complement_estimates = []
        complement_errors = []
        complement_names = []
        for column in mr:
            aligned = pd.concat([mr[column], benchmark], axis=1).loc[start:end].dropna()
            if len(aligned) < 24:
                continue
            al = alpha_hac(aligned.iloc[:, 0], aligned.iloc[:, 1:])
            complement_names.append(column)
            complement_estimates.append(np.asarray(al["alpha"]).item())
            complement_errors.append(np.asarray(al["standard_error"]).item())
        if complement_names:
            equiv = equivalence_tost(
                complement_estimates,
                complement_errors,
                tolerance=config["inference"]["alpha_equivalence_bps"] / 10000,
                alpha=0.05 * len(complement_names) / compf.shape[1],
            )
            equiv["planned_directions"] = list(compf.columns)
            equiv["unavailable_directions"] = list(set(compf.columns) - set(complement_names))
            equiv["risk_budget_status"] = budget_status
            if equiv["unavailable_directions"] or budget_status.startswith("exploratory"):
                equiv["all_equivalent_simultaneous"] = False
                equiv["status"] = "inconclusive_missing_direction_or_failed_frozen_risk_budget"
            inference["complement_simultaneous"] = equiv
            for j, column in enumerate(complement_names):
                complement_visual.append(
                    dict(
                        direction=column,
                        alpha_bps=complement_estimates[j] * 10000,
                        lower=equiv["simultaneous_lower"][j] * 10000,
                        upper=equiv["simultaneous_upper"][j] * 10000,
                    )
                )
        else:
            inference["complement_simultaneous"] = dict(
                planned_directions=list(compf.columns),
                unavailable_directions=list(compf.columns),
                all_equivalent_simultaneous=False,
                status="inconclusive_no_eligible_frozen_complement",
                risk_budget_status=budget_status,
            )
    stable = []
    local_rank = max(1, min(diagnostic_k, int(evaluation.sum()), basis.shape[1]))
    local = learn_directions(gradients[evaluation], scale, local_rank)
    comparable_geometry = local.actual_rank == diagnostic_k
    angles = np.rad2deg(subspace_angles(basis, local.basis)) if comparable_geometry else None
    finite = finite_function_errors(
        news, scale, basis, weights, fcfg["horizon"], fcfg["discount"]
    ).loc[start:end]
    denom = np.sum(finite.full.to_numpy() ** 2)
    stable.extend(
        [
            dict(
                period=phase,
                method="fixed Train",
                metric="functional_loss",
                value=np.sqrt(np.sum((finite.full - finite.retained) ** 2) / denom)
                if denom > 1e-24
                else None,
            ),
            dict(
                period=phase,
                method="fixed Train",
                metric="angle",
                value=float(max(angles)) if angles is not None else None,
                status="same_dimension" if comparable_geometry else "target_rank_insufficient",
            ),
            dict(
                period=phase,
                method="fixed Train",
                metric="eigengap",
                value=eigen_gap(learned.eigenvalues, diagnostic_k),
            ),
            dict(
                period=phase,
                method="fixed Train",
                metric="projection_distance",
                value=projection_distance(basis, local.basis) if comparable_geometry else None,
            ),
        ]
    )
    annual, annual_rank_audit = _annual_directions(
        gradients,
        idx,
        scale,
        learned.basis,
        diagnostic_k,
        s["validation_start"],
        return_audit=True,
        abs_tol=dcfg.get("rank_abs_tolerance", 0.0),
        rel_tol=dcfg.get("rank_rel_tolerance", 1e-8),
    )
    pd.DataFrame(annual_rank_audit).to_csv(output / "annual_update_rank_manifest.csv", index=False)
    annual_loss = np.sum(
        [
            np.linalg.norm(v - (b @ (b.T @ v))) ** 2
            for v, b in zip(sens[evaluation], annual[evaluation])
        ]
    ) / np.sum(sens[evaluation] ** 2)
    annual_finite = finite_function_errors(
        news, scale, annual, weights, fcfg["horizon"], fcfg["discount"]
    ).loc[start:end]
    annual_finite.to_csv(output / "annual_update_functional.csv", index_label="month")
    stable.append(
        dict(
            period=phase,
            method="annual update",
            metric="functional_loss",
            value=np.sqrt(np.sum((annual_finite.full - annual_finite.retained) ** 2) / denom)
            if denom > 1e-24
            else None,
        )
    )
    write_json(
        output / "annual_update_audit.json",
        {
            "sensitivity_loss": annual_loss,
            "window_months": 120,
            "start": s["validation_start"],
            "scope": "past-only annual local sensitivity comparison",
        },
    )
    horizons = []
    g1 = (
        np.array(
            [
                propagation_value_gradient(a, y, w, 1, fcfg["discount"])[1]
                for a, y, w in zip(news.reference_matrices, news.states, wrows)
            ]
        )
        @ scale.sqrt
    )
    for h in dict.fromkeys([1, fcfg["horizon"], *fcfg["audit_horizons"]]):
        gh = (
            np.array(
                [
                    propagation_value_gradient(a, y, w, h, fcfg["discount"])[1]
                    for a, y, w in zip(news.reference_matrices, news.states, wrows)
                ]
            )
            @ scale.sqrt
        )
        denominator = np.sum(gh[evaluation] ** 2)
        horizons.append(
            dict(
                horizon=h,
                kappa=np.sqrt(np.sum((gh[evaluation] - g1[evaluation]) ** 2) / denominator),
                method="signed propagation",
            )
        )
    fixed_weights = bool(np.allclose(wrows, wrows[0]))
    if fixed_weights:
        structural_basis = first_order_structural_space(scale.sqrt, wrows[0])
        structural_dimension = int(structural_basis.shape[1])
        rho_perp = orthogonal_residual_fraction(g1[evaluation], structural_basis)
    else:
        structural_dimension = None
        rho_perp = None
    mechanistic = []
    for item in horizons:
        item["rho_perp"] = (
            float(
                orthogonal_residual_fraction(
                    (
                        np.array(
                            [
                                propagation_value_gradient(
                                    a, y, w, item["horizon"], fcfg["discount"]
                                )[1]
                                for a, y, w in zip(news.reference_matrices, news.states, wrows)
                            ]
                        )
                        @ scale.sqrt
                    )[evaluation],
                    structural_basis,
                )
            )
            if fixed_weights
            else None
        )
        item["structural_dimension"] = structural_dimension
        mechanistic.append(
            {
                "branch": branch,
                "horizon": item["horizon"],
                "kappa_H": item["kappa"],
                "rho_perp_H": item["rho_perp"],
                "structural_dimension": structural_dimension,
                "structural_scope": (
                    "fixed-weight first-order space Range{Omega^{1/2}(I_N (x) omega)}"
                    if fixed_weights
                    else "time-varying weights: fixed N bound not applicable"
                ),
                "effective_months": int(evaluation.sum()),
            }
        )
    pd.DataFrame(mechanistic).to_csv(output / "functional_mechanics.csv", index=False)
    from .functional_audit import full_grid_audit, innovation_spectrum, predictability_audit

    spectrum_audit = innovation_spectrum(
        news.news[train], output=output / "operator_innovation_spectrum.csv"
    )
    write_json(output / "operator_spectrum_audit.json", spectrum_audit)
    write_json(
        output / "news_predictability_audit.json",
        predictability_audit(news.news, train=train, evaluation=evaluation),
    )
    if config.get("functional", {}).get("full_mechanical_audit", True):
        weight_menu = {"equal": np.ones(n_industries) / n_industries}
        for label, table in (
            ("donor_cap", sw),
            ("demand", getattr(bundle, "demand_weights_monthly", None)),
        ):
            if table is not None:
                aligned = table.reindex(idx - 1).to_numpy(float)
                if np.isfinite(aligned).all():
                    weight_menu[label] = aligned
        full_grid_audit(
            news,
            scale,
            weights,
            train=train,
            evaluation=evaluation,
            horizons=[1, fcfg["horizon"], *fcfg["audit_horizons"]],
            discount=fcfg["discount"],
            cap=cap,
            output=output / "functional_audit",
            abs_tol=dcfg.get("rank_abs_tolerance", 0),
            rel_tol=dcfg.get("rank_rel_tolerance", 1e-8),
            additional_weights=weight_menu,
        )
    overlap = None
    if local.basis.shape[1] == basis.shape[1]:
        overlap = weighted_overlap_from_sensitivities(basis, local.basis, sens[evaluation])
    spectra = []
    for obj, eigen in [
        ("operator", op_singular**2 / train.sum()),
        ("sensitivity", learned.eigenvalues),
    ]:
        for j, v in enumerate(eigen):
            spectra.append(
                dict(
                    object=obj, rank=j + 1, share=v / eigen.sum(), period="Train", method="primary"
                )
            )
    payload = dict(
        metadata=dict(
            evidence_kind=evidence,
            stage=phase,
            claim_scope="Descriptive feasibility; calibration and independent S evidence pending",
            selected_k=selected_k,
            fallback_k=fallback_k,
            downstream_k=downstream_k,
            dimension_decision=dimension_decision,
            diagnostic_k=diagnostic_k,
            branch=branch,
            execution_limit=manifest.execution_limit,
            numerical_rank=manifest.numerical_rank,
            candidate_grid=candidate_grid,
        ),
        spectra=spectra,
        retention=retention,
        stability=stable,
        pricing=pricing_visual,
        risk_prices=riskprices,
        complement=complement_visual,
        horizons=horizons,
        dimension_reference_markers=dimension_reference_markers,
        structural=mechanistic,
        overlap=overlap,
        identity_projection=identity_audit,
        pricing_audit=audit_summary,
    )
    write_json(output / "visual_payload.json", payload)
    write_json(output / "conditional_inference.json", inference)
    summary = dict(
        evidence_level=evidence,
        branch=branch,
        phase=phase,
        selected_k=selected_k,
        fallback_k=fallback_k,
        downstream_k=downstream_k,
        dimension_decision=dimension_decision,
        diagnostic_k=diagnostic_k,
        selection=selection,
        candidate_grid={
            "configured": candidate_spec,
            "executed": candidate_grid,
            "execution_limit": manifest.execution_limit,
            "reached_execution_limit": bool(candidate_grid[-1] == manifest.execution_limit),
            "configuration_cap": manifest.configuration_cap,
        },
        branch_dimension_manifest=manifest.as_dict(),
        identity_projection_audit=identity_audit,
        structural_audit={
            "fixed_weights": fixed_weights,
            "first_order_structural_dimension": structural_dimension,
            "rho_perp": rho_perp,
            "weighted_overlap": overlap,
        },
        pricing_audit=audit_summary,
        ridge=lam,
        h1_status="provisional_conditional_validation" if passing else "no_candidate_passed",
        inference_status="uncalibrated_generated_factor_uncertainty",
        effective_train_months=int(train.sum()),
        effective_validation_months=int(validation.sum()),
        test_months_accessed=0 if phase == "validation" else int(evaluation.sum()),
        baselines_not_executed=[
            "faithful DNI",
            "faithful Dynamic Network Risk",
            "IPCA",
            "CIV",
            "KNS original full data/table replication beyond verified L2 core",
            "three-stage weak-factor inference",
        ],
        reestimated_stages=[
            "operators",
            "news",
            "scale",
            "gradients",
            "directions",
            "dimension_selection",
            "betas",
            "risk_prices",
            "sdf",
            "complements",
            "evaluation",
        ],
        data_quality=data_quality,
    )
    write_json(output / "summary.json", summary)
    from ..core.protocol import append_usage_ledger, claim_permissions

    permissions = claim_permissions(
        representation=False,  # provisional selection does not supply calibrated H1 inference
        separated=getattr(bundle, "separation_manifest", None) is not None,
    )
    pd.DataFrame(
        [
            dict(
                claim_id=key,
                authorized=value,
                run_id=run["run_id"],
                evidence_file="summary.json",
                claim_scope=permissions["scope"],
            )
            for key, value in permissions.items()
            if isinstance(value, bool)
        ]
    ).to_csv(output / "claim_ledger.csv", index=False)
    append_usage_ledger(
        output / "data_usage.jsonl",
        market=branch,
        months=idx[evaluation],
        endpoint="pricing_and_representation",
        action="validate" if phase == "validation" else "evaluate",
        run_id=run["run_id"],
        purpose=test_mode or phase,
    )
    h3_file = output / "pricing_audit/h3_fullnews_audit.csv"
    h3 = audit_tables["h3_fullnews_audit"].copy()
    if h3_file.is_file():
        comp_status = inference.get("complement_simultaneous", {})
        if len(h3):
            complement_status = comp_status.get("status", "conditional_uncalibrated")
            complement_pass = bool(comp_status.get("all_equivalent_simultaneous", False))
            pricing_status = str(h3.iloc[0].get("pricing_component_status", "unavailable"))
            pricing_pass = pricing_status == "noninferior"
            if pricing_pass and complement_pass:
                conditional_joint = "conditional_joint_pass_uncalibrated"
            elif pricing_status in {
                "loss_exceeds_margin",
                "point_exceeds_margin_interval_inconclusive",
            } or comp_status.get("all_equivalent_simultaneous") is False:
                conditional_joint = "conditional_joint_not_established"
            else:
                conditional_joint = "conditional_joint_inconclusive"
            h3["complement_equivalence_status"] = complement_status
            h3["complement_equivalence_conditional_pass"] = complement_pass
            h3["pricing_noninferiority_conditional_pass"] = pricing_pass
            h3["conditional_joint_decision"] = conditional_joint
            h3["full_H3_status"] = (
                "computed_joint_components_unavailable_for_formal_claim_without_"
                "generated_pipeline_calibration"
            )
            h3.to_csv(h3_file, index=False)
    evidence_rows = []
    for name in (
        "branch_dimension_manifest.csv",
        "dimension_spectrum.npz",
        "dimension_budget_references.csv",
        "dimension_reference_markers.csv",
        "identity_projection_audit.json",
        "functional_mechanics.csv",
        "economic_messages.csv",
        "B9_economic_input_audit.csv",
        "operator_path.npz",
        "model_comparison.csv",
        "pricing_audit/paired_losses.csv",
        "pricing_audit/availability_ledger.csv",
        "pricing_audit/h3_fullnews_audit.csv",
        "pricing_audit/stability_monthly.csv",
        "pricing_audit/identification.csv",
        "pricing_audit/input_gap_ledger.csv",
        "random_pricing_distribution.csv",
    ):
        path = output / name
        evidence_rows.append(
            {
                "artifact": name,
                "implemented": "yes",
                "executed": "yes" if path.is_file() else "no",
                "written_to_paper": "not_claimed_in_this_run",
                "run_id": run["run_id"],
            }
        )
    for row in evidence_rows:
        if row["artifact"] == "random_pricing_distribution.csv":
            row["executed"] = (
                "yes"
                if random_repetitions > 0
                and all(v["status"] == "ok" for v in random_rows[:random_repetitions])
                else "partial_single_comparator_only"
                if random_repetitions == 0
                else "partial_failures"
            )
    pd.DataFrame(evidence_rows).to_csv(output / "evidence_status.csv", index=False)
    # Model family identities preserve exact factor counts and matching status.
    model_contract = []
    aliases = {
        benchmark_name: "B0",
        benchmark_name + "_OP": "B1",
        benchmark_name + "_DIRECTLIN": "B2",
        benchmark_name + "_LINEAR_K": "B3",
        benchmark_name + "_DIRECTFIN": "B4",
        benchmark_name + "_FINITE_K": "B5",
        benchmark_name + "_STATE_BASIS": "B6",
        benchmark_name + "_FIRSTORDER": "B7",
        benchmark_name + "_ALLNEWS": "B8",
        benchmark_name + "_ECONOMIC": "B9",
    }
    for name, frame in models.items():
        model_contract.append(
            dict(
                model=name,
                menu_id=aliases.get(name, "representation_control"),
                factor_count=frame.shape[1],
                actual_additional_dimension=max(0, frame.shape[1] - benchmark.shape[1]),
                dimension_matched=(frame.shape[1] - benchmark.shape[1]) == diagnostic_k,
                run_id=run["run_id"],
                diagnostic_dimension=diagnostic_k,
            )
        )
    pd.DataFrame(model_contract).to_csv(output / "model_contract.csv", index=False)
    if benchmark_name + "_ECONOMIC" not in models:
        write_json(
            output / "B9_status.json",
            dict(
                status="requires_independent_fundamental_input",
                executed=False,
                economic_mechanism_authorized=False,
            ),
        )
    write_json(output / "configuration.json", config)
    from ..models.baselines import BASELINE_REGISTRY

    write_json(
        output / "baseline_registry.json",
        {
            "declared_methods": BASELINE_REGISTRY,
            "executed_models": list(results),
            "external_contracts": external_audit,
            "original_method_replication": "no upgrade from an input contract alone; requires reference outputs and reproduction error",
        },
    )
    write_json(output / "input_manifest.json", bundle.manifest)
    finish_run(output, run)
    if return_runtime_artifacts:
        return summary, {
            "summary": summary,
            "model_comparison": model_comparison,
            "paired_losses": paired_table,
            "inference": inference,
            "payload": payload,
        }
    return summary


def run_public(bundle, config, output, phase="validation", test_mode=None, freeze=None):
    """Implement the `run_public` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param bundle: Input argument used by this operation.
    :param config: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param phase: Input argument used by this operation.
    :param test_mode: Input argument used by this operation.
    :param freeze: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = Path(output)
    from ..core.protocol import ensure_resume_contract

    if phase == "test" and test_mode not in {"exploratory", "confirmatory"}:
        raise ValueError("Final Test requires explicit exploratory or confirmatory evidence label")
    if phase == "test" and test_mode == "confirmatory" and not freeze:
        raise ValueError("Confirmation requires registered configuration/data/calibration freeze")
    ensure_resume_contract(
        output,
        seed=config.get("seed"),
        data_inputs=_analysis_input_hashes(bundle, config),
    )
    manifest_path = output / "run_manifest.json"
    summary_path = output / "summary.json"
    if manifest_path.is_file() and summary_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") == "completed":
            return json.loads(summary_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    if phase == "test":
        usage = config.get("protocol", {}).get("usage_ledger")
        if test_mode == "confirmatory":
            frozen = json.loads(Path(freeze).read_text())
            from ..core.protocol import (
                assert_unused_evaluation,
                digest,
                validate_generated_calibration,
            )

            if not frozen["calibration_passed"]:
                raise ValueError("Frozen calibration gate mismatch")
            if frozen.get("input_manifest_sha256") != digest(bundle.manifest):
                raise ValueError("Data snapshot changed after protocol freeze")
            calibration = Path(freeze).parent / frozen["calibration_relative_path"]
            validate_generated_calibration(json.loads(calibration.read_text()), config)
            usage = frozen.get("usage_ledger")
            if usage is None:
                raise ValueError("Cross-task data-use ledger is missing from protocol freeze")
            assert_unused_evaluation(
                usage,
                market=config.get("branch", "P"),
                months=pd.period_range(
                    config["splits"]["test_start"], config["splits"]["test_end"], freq="M"
                ),
            )
        if usage:
            from uuid import uuid4

            from ..core.protocol import append_usage_ledger
            from ..core.runtime import output_lock

            # Reserve the use before fitting. A failed Test run is still a use;
            # its outcome cannot retrospectively restore an untouched window.
            with output_lock(Path(usage).parent):
                if test_mode == "confirmatory":
                    assert_unused_evaluation(
                        usage,
                        market=config.get("branch", "P"),
                        months=pd.period_range(
                            config["splits"]["test_start"], config["splits"]["test_end"], freq="M"
                        ),
                    )
                append_usage_ledger(
                    usage,
                    market=config.get("branch", "P"),
                    months=pd.period_range(
                        config["splits"]["test_start"], config["splits"]["test_end"], freq="M"
                    ),
                    endpoint="all_registered_endpoints",
                    action="access",
                    run_id=str(uuid4()),
                    purpose="Test reservation before fitting: " + test_mode,
                )
        with open(output.parent / "test_access_log.jsonl", "a") as stream:
            from datetime import datetime, timezone

            stream.write(
                json.dumps(
                    dict(
                        mode=test_mode,
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                )
                + "\n"
            )
    with run_budget(config["resources"], output) as checkpoint:
        evidence = config.get("evidence_level", "P_public_overlapping_portfolios")
        if evidence.startswith("S_") and not getattr(bundle, "separation_manifest", None):
            raise ValueError(
                "Separated evidence requires audited permanent-ID membership and input manifest"
            )
        try:
            return run_analysis(
                bundle, config, output, phase, test_mode, evidence=evidence, checkpoint=checkpoint
            )
        except BaseException as error:
            manifest_path = output / "run_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                manifest.update(
                    status="failed", failure_type=type(error).__name__, failure_reason=str(error)
                )
                write_json(manifest_path, manifest)
            raise
