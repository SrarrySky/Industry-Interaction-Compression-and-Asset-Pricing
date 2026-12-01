"""Common-coordinate cross-market transfer (``common_refit``).

The legacy :func:`src.equities.china.cross_market_transfer` keeps the United
States scale and basis fixed while reading China's *local* news and weights.
That mixes coordinate systems. This module refits source and target RAW returns
in one frozen US coordinate, then relearns the source common-function basis and
selects its dimension on source Validation. Fitted local operators are never
substituted for this refit. Affine transport is a separate invariance test.

The report keeps the two joint end points (``L_sens`` and ``L_func``), the
target-sensitivity weighted overlap, local mass, projection distance and the
training eigengap, as required by the registered data and transfer contract.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from ..core.runtime import file_hash, write_json
from ..datasets.ashare import COMMON_INDUSTRIES
from ..models.operators import (
    NewsPath,
    OperatorPath,
    Scale,
    finite_function_errors,
    finite_function_reference,
    learn_directions,
    propagation_value_gradient,
    retention_loss,
    vec,
)
from ..models.representation import (
    coordinate_map,
    eigen_gap,
    projection_distance,
    transform_covariance,
    transform_gradient,
    transform_news,
    weighted_overlap,
    whitened_basis_map,
)


def coordinate_invariance_audit(seed: int = 42, n: int = 4) -> dict[str, float]:
    """Synthetic regression for the coordinate contract.

    Pure-linear scale changes are used for function and gradient invariance.
    A separate non-zero shift checks the affine recursion; the plan explicitly
    warns that an absolute shifted state cannot be inserted into a propagation
    function that omits the intercept.
    """
    from ..models.representation import symmetric_sqrt

    rng = np.random.default_rng(seed)
    target_scale = 0.5 + rng.random(n)
    common_scale = 0.7 + rng.random(n)
    centre = rng.normal(size=n)
    linear = coordinate_map(centre, target_scale, centre, common_scale)
    affine = coordinate_map(centre + rng.normal(size=n), target_scale, centre, common_scale)
    matrix = rng.normal(size=(n, n)) * 0.15
    intercept = rng.normal(size=n) * 0.01
    state = rng.normal(size=n)
    weights = rng.random(n) + 0.1
    perturb = rng.normal(size=(n, n)) * 1e-4
    horizon = 6
    transformed_matrix = linear.matrix @ matrix @ np.linalg.inv(linear.matrix)
    transformed_state = linear.matrix @ state
    transformed_weights = np.linalg.solve(linear.matrix.T, weights)
    value, gradient = propagation_value_gradient(matrix, state, weights, horizon)
    star_value, star_gradient = propagation_value_gradient(
        transformed_matrix, transformed_state, transformed_weights, horizon
    )
    local_direction = float(gradient @ vec(perturb))
    star_direction = float(star_gradient @ transform_news(vec(perturb), linear))
    # Affine recursion check: c_* + A_* x_* == T(c + A x) + b.
    affine_matrix = affine.matrix @ matrix @ np.linalg.inv(affine.matrix)
    affine_intercept = affine.matrix @ intercept + affine.shift - affine_matrix @ affine.shift
    affine_state = affine.matrix @ state + affine.shift
    recursion = float(
        np.max(
            np.abs(
                affine_intercept
                + affine_matrix @ affine_state
                - (affine.matrix @ (intercept + matrix @ state) + affine.shift)
            )
        )
    )
    local_covariance = rng.normal(size=(n * n, n * n))
    local_covariance = local_covariance @ local_covariance.T / (n * n)
    transported = transform_covariance(local_covariance, linear)
    mapped = whitened_basis_map(linear, transported, local_covariance)
    random_basis = np.linalg.qr(rng.normal(size=(n * n, 2)))[0]
    local_sensitivity = rng.normal(size=(12, n * n))
    common_sensitivity = transform_gradient(local_sensitivity, linear)
    local_loss = retention_loss(local_sensitivity @ symmetric_sqrt(local_covariance), random_basis)
    common_loss = retention_loss(
        common_sensitivity @ symmetric_sqrt(transported), mapped @ random_basis
    )
    return {
        "max_abs_function_value_error": float(abs(value - star_value)),
        "max_abs_directional_derivative_error": float(abs(local_direction - star_direction)),
        "max_abs_affine_recursion_error": recursion,
        "max_abs_whitened_map_orthogonality": float(
            np.max(np.abs(mapped @ mapped.T - np.eye(len(mapped))))
        ),
        "max_abs_retention_invariance": float(abs(local_loss - common_loss)),
        "n_industries": int(n),
        "horizon": int(horizon),
        "scope": "implementation check only; not an empirical migration result",
    }


def _load_results(path: Path) -> dict:
    """Implement the `_load_results` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    target = path / "operator_path.npz"
    if not target.is_file():
        raise FileNotFoundError(f"Missing operator_path.npz: {target}")
    return dict(np.load(target))


def _raw_source(saved):
    """Implement the `_raw_source` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param saved: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    required = {"industry_daily_values", "industry_daily_dates", "industry_names"}
    if not required.issubset(saved):
        raise ValueError(
            "common_refit requires a fresh operator path with frozen daily returns; "
            "old fitted matrices support transport_audit only"
        )
    daily = pd.DataFrame(
        saved["industry_daily_values"],
        index=pd.DatetimeIndex(saved["industry_daily_dates"]),
        columns=saved["industry_names"],
    )
    daily.attrs["trading_calendar"] = list(saved.get("trading_calendar", daily.index))
    return daily


def _refit(daily, config, centre, industry_scale, evaluation_end=None):
    """Implement the `_refit` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param daily: Input argument used by this operation.
    :param config: Input argument used by this operation.
    :param centre: Input argument used by this operation.
    :param industry_scale: Input argument used by this operation.
    :param evaluation_end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from ..experiments.pipeline import apply_industry_missing_policy
    from ..models.operators import coefficient_news, fit_monthly_operators, select_ridge

    end = str(pd.Period(evaluation_end or config["splits"]["validation_end"], "M").end_time.date())
    daily, audit = apply_industry_missing_policy(daily.loc[:end], config)
    op, split = config["operator"], config["splits"]
    if op.get("factor_control"):
        raise ValueError(
            "Common raw-return refit requires an explicitly registered daily-control sampler for factor-controlled variants"
        )
    lam, scores = select_ridge(
        daily,
        split["train_start"],
        split["train_end"],
        op["window"],
        op["ridge_grid"],
        centre=centre,
        scale=industry_scale,
    )
    path = fit_monthly_operators(
        daily,
        split["train_end"],
        op["window"],
        lam,
        op["method"],
        split["train_start"],
        fixed_centre=centre,
        fixed_scale=industry_scale,
        process_variance=op.get("process_variance", 1e-5),
        observation_variance=op.get("observation_variance", 1.0),
    )
    news = coefficient_news(path, op["news_history"], op["news_shrink_to_rw"])
    return path, news, dict(missingness=audit, ridge=lam, ridge_scores=scores)


def _moving_block_index_matrix(n, block_length, repetitions, rng):
    """Vectorized equivalent of repeated circular moving-block addresses."""
    if n < 2 or not 1 <= block_length <= n or repetitions < 1:
        raise ValueError("Require positive repetitions and 1 <= block_length <= n")
    blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(repetitions, blocks))
    return (
        (starts[:, :, None] + np.arange(block_length)) % n
    ).reshape(repetitions, -1)[:, :n]


def component_interval(
    components,
    *,
    block_length=12,
    repetitions=4999,
    seed=42,
    sensitivity_tolerance=None,
    functional_tolerance=None,
    resample_indices=None,
):
    """Bonferroni joint one-sided bounds for both transfer endpoints."""
    if repetitions < 19 or block_length < 1:
        raise ValueError("At least 19 resamples and a positive block length required")

    x = components
    dates = pd.PeriodIndex(x.month, freq="M")
    contiguous = len(dates) > 1 and bool(np.all(np.diff(dates.asi8) == 1))
    result = dict(
        sensitivity_upper=None,
        functional_upper=None,
        interval_status="unavailable_calendar_or_history",
        joint_pass=False,
        inference_scope="conditional_on_frozen_training_objects",
        calibration_status="uncalibrated_no_formal_transfer_claim",
        attempted_repetitions=repetitions,
        effective_repetitions=0,
    )
    if not contiguous or len(x) < 2 * block_length:
        return result
    values = x[
        [
            "sensitivity_numerator",
            "sensitivity_denominator",
            "functional_numerator",
            "functional_denominator",
        ]
    ].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Finite nonnegative transfer components required")
    indices = (
        _moving_block_index_matrix(
            len(values), block_length, repetitions, np.random.default_rng(seed)
        )
        if resample_indices is None
        else np.asarray(resample_indices, int)
    )
    if indices.shape != (repetitions, len(values)) or np.any((indices < 0) | (indices >= len(values))):
        raise ValueError("Resample indices have an incompatible transfer-calendar shape")
    sampled = values[indices].sum(axis=1)
    legal = (sampled[:, 1] > 1e-24) & (sampled[:, 3] > 1e-24)
    total = values.sum(axis=0)
    if legal.all() and total[1] > 1e-24 and total[3] > 1e-24:
        draws = np.column_stack(
            [sampled[:, 0] / sampled[:, 1], np.sqrt(sampled[:, 2] / sampled[:, 3])]
        )
        estimate = np.array([total[0] / total[1], np.sqrt(total[2] / total[3])])
        errors = draws - estimate
        # Two declared one-sided endpoints: alpha/2 for a joint 1-alpha bound.
        upper = estimate - np.quantile(errors, 0.025, axis=0)
        joint_pass = bool(
            sensitivity_tolerance is not None
            and functional_tolerance is not None
            and upper[0] <= sensitivity_tolerance
            and upper[1] <= functional_tolerance
        )
        result.update(
            sensitivity_upper=float(upper[0]),
            functional_upper=float(upper[1]),
            joint_pass=joint_pass,
            interval_method="basic_Bonferroni_two_endpoint_95pct_joint_upper",
            interval_status="available_conditional_uncalibrated",
            effective_repetitions=repetitions,
        )
    return result


def common_refit_transfer(
    us_results,
    china_results,
    china_bundle,
    output,
    *,
    candidates,
    validation_start,
    validation_end,
    horizon=22,
    discount=1.0,
    us_route=None,
    repetitions=4999,
    block_length=12,
    workers=4,
):
    """Refit raw target returns in frozen US units; relearn the common function.

    Source and target each select ridge on their own training observations under
    the same registered grid. No local fitted coefficient is transported into the
    main experiment. Intercept-free propagation is defined directly in this one
    common coordinate, so no affine state is paired with an unrelated gradient.
    """
    from ..core.protocol import ensure_resume_contract, frame_digest
    from ..experiments.functional_audit import gradient_library
    from ..models.dimension_search import dimension_manifest
    from ..models.operators import covariance_scale
    from .stock_project import load_separated_bundle

    us_dir, cn_dir, destination = map(Path, (us_results, china_results, output))
    for directory, names in (
        (us_dir, ("operator_path.npz", "configuration.json", "summary.json")),
        (cn_dir, ("configuration.json",)),
    ):
        manifest_path = directory / "run_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(
                "common_refit requires a fresh operator path with a completed current-code run_manifest"
            )
        saved_manifest = json.loads(manifest_path.read_text())
        if saved_manifest.get("status") != "completed":
            raise ValueError("common_refit source/target analysis is incomplete")
        for name in names:
            path = directory / name
            if not path.is_file():
                raise ValueError("Missing common_refit input artifact: " + name)
    source_saved = _load_results(us_dir)
    source_config = json.loads((us_dir / "configuration.json").read_text())
    base_seed = int(source_config.get("seed", 42))
    target_config = json.loads((cn_dir / "configuration.json").read_text())
    source_summary = json.loads((us_dir / "summary.json").read_text())
    if source_summary.get("test_months_accessed", 0):
        raise ValueError("Transfer source cannot have accessed Final Test")
    source_daily = _raw_source(source_saved)
    bundle = load_separated_bundle(china_bundle)
    target_daily = bundle.industry_daily
    if list(source_daily.columns) != list(target_daily.columns):
        raise ValueError("Source/target industry definitions and order must agree")
    if len(source_daily.columns) != len(COMMON_INDUSTRIES):
        raise ValueError("The registered US/CN branch requires common FF12 industries")
    if list(target_daily.columns) != list(COMMON_INDUSTRIES):
        raise ValueError("Unexpected common industry order")
    ensure_resume_contract(
        destination,
        seed=base_seed,
        data_inputs={
            "target_manifest": file_hash(Path(china_bundle) / "manifest.json"),
            "source_returns": frame_digest(source_daily),
            "target_returns": frame_digest(target_daily),
            "target_weights": frame_digest(bundle.aggregation_weights_monthly),
        },
    )
    completed_manifest = destination / "transfer_manifest.json"
    completed_curve = destination / "transfer_curve.csv"
    if completed_manifest.is_file() and completed_curve.is_file():
        return completed_curve
    train_mask = (source_daily.index.to_period("M") >= source_config["splits"]["train_start"]) & (
        source_daily.index.to_period("M") <= source_config["splits"]["train_end"]
    )
    centre = source_daily.loc[train_mask].mean().to_numpy()
    units = source_daily.loc[train_mask].std().to_numpy()
    objects_path = destination / "common_refit_objects.npz"
    reusable_fields = {
        "source_matrices", "source_path_states", "source_intercepts", "source_path_months",
        "source_news", "source_predictions", "source_delta", "source_news_months",
        "source_reference_matrices", "source_origin_states", "target_matrices",
        "target_path_states", "target_intercepts", "target_path_months", "target_news",
        "target_predictions", "target_delta", "target_news_months", "target_reference_matrices",
        "target_states", "omega", "omega_sqrt", "omega_invsqrt", "source_basis",
        "source_gradients",
    }
    stored = None
    if objects_path.is_file():
        try:
            stored = np.load(objects_path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            stored = None
    restored = stored is not None and reusable_fields.issubset(stored.files)
    if restored:
        empty_diagnostics = pd.DataFrame()
        source_path = OperatorPath(
            pd.PeriodIndex(stored["source_path_months"].astype(str), freq="M"),
            stored["source_matrices"], stored["source_path_states"], stored["source_intercepts"],
            centre, units, empty_diagnostics,
        )
        target_path = OperatorPath(
            pd.PeriodIndex(stored["target_path_months"].astype(str), freq="M"),
            stored["target_matrices"], stored["target_path_states"], stored["target_intercepts"],
            centre, units, empty_diagnostics,
        )
        source_news = NewsPath(
            pd.PeriodIndex(stored["source_news_months"].astype(str), freq="M"),
            stored["source_predictions"] + stored["source_news"], stored["source_predictions"],
            stored["source_news"], stored["source_delta"], stored["source_reference_matrices"],
            stored["source_origin_states"],
        )
        target_news = NewsPath(
            pd.PeriodIndex(stored["target_news_months"].astype(str), freq="M"),
            stored["target_predictions"] + stored["target_news"], stored["target_predictions"],
            stored["target_news"], stored["target_delta"], stored["target_reference_matrices"],
            stored["target_states"],
        )
        source_audit = {"status": "restored_from_common_refit_objects"}
        target_audit = {"status": "restored_from_common_refit_objects"}
    else:
        source_path, source_news, source_audit = _refit(source_daily, source_config, centre, units)
        target_path, target_news, target_audit = _refit(target_daily, target_config, centre, units)
    st = (source_news.index >= source_config["splits"]["train_start"]) & (
        source_news.index <= source_config["splits"]["train_end"]
    )
    tt = (target_news.index >= target_config["splits"]["train_start"]) & (
        target_news.index <= target_config["splits"]["train_end"]
    )
    evaluation = (target_news.index >= validation_start) & (target_news.index <= validation_end)
    if evaluation.sum() < 24:
        raise ValueError("Transfer target needs 24 supported evaluation months")
    scale = (
        Scale(stored["omega"], stored["omega_sqrt"], stored["omega_invsqrt"])
        if restored
        else covariance_scale(
            source_news.news[st],
            source_config["directions"]["eta"],
            source_config["directions"]["kappa"],
        )
    )
    equal = np.ones(len(units)) / len(units)
    sg = (
        stored["source_gradients"]
        if restored
        else gradient_library(source_news, equal, [horizon], discount)[horizon]
    )
    source_rank = dimension_manifest(
        "US_common", sg[st], scale, source_config["directions"]["configuration_cap"]
    )
    source_basis = (
        stored["source_basis"] if restored
        else learn_directions(sg[st], scale, source_rank.execution_limit).basis
    )
    if not restored:
        np.savez_compressed(
            objects_path,
            source_basis=source_basis, source_gradients=sg,
            omega=scale.covariance, omega_sqrt=scale.sqrt, omega_invsqrt=scale.invsqrt,
            source_matrices=source_path.matrices, source_path_states=source_path.states,
            source_intercepts=source_path.intercepts,
            source_path_months=source_path.index.astype(str).to_numpy(dtype="U7"),
            source_news=source_news.news, source_predictions=source_news.predictions,
            source_delta=source_news.delta,
            source_news_months=source_news.index.astype(str).to_numpy(dtype="U7"),
            source_reference_matrices=source_news.reference_matrices,
            source_origin_states=source_news.states,
            target_matrices=target_path.matrices, target_path_states=target_path.states,
            target_intercepts=target_path.intercepts,
            target_path_months=target_path.index.astype(str).to_numpy(dtype="U7"),
            target_news=target_news.news, target_predictions=target_news.predictions,
            target_delta=target_news.delta,
            target_news_months=target_news.index.astype(str).to_numpy(dtype="U7"),
            target_reference_matrices=target_news.reference_matrices,
            target_states=target_news.states,
            common_centre=centre, common_scale=units,
        )
    # A common coordinate changes both the function and its selection problem.
    # Reusing a local-coordinate summary.selected_k would import a different task.
    source_validation = (source_news.index >= source_config["splits"]["validation_start"]) & (
        source_news.index <= source_config["splits"]["validation_end"]
    )
    source_sensitivity = sg[source_validation] @ scale.sqrt
    if workers < 1:
        raise ValueError("workers must be positive")
    source_settings = source_config["directions"]
    source_reference = finite_function_reference(source_news, equal, horizon, discount)
    source_whitened_news = source_news.news @ scale.invsqrt

    def source_candidate(source_k):
        """Implement the `source_candidate` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param source_k: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        source_projection = source_basis[:, :source_k]
        residual = source_sensitivity - source_sensitivity @ source_projection @ source_projection.T
        compressed_news = (
            (source_whitened_news @ source_projection) @ source_projection.T
        ) @ scale.sqrt
        f = finite_function_errors(
            source_news,
            scale,
            source_projection,
            equal,
            horizon,
            discount,
            reference=source_reference,
            compressed_news=compressed_news,
        ).loc[source_validation]
        source_components = pd.DataFrame(
            dict(
                month=f.index.astype(str),
                sensitivity_numerator=np.sum(residual**2, axis=1),
                sensitivity_denominator=np.sum(source_sensitivity**2, axis=1),
                functional_numerator=(f.full - f.retained).to_numpy() ** 2,
                functional_denominator=f.full.to_numpy() ** 2,
            )
        )
        bounds = component_interval(
            source_components,
            repetitions=repetitions,
            block_length=block_length,
            seed=base_seed + source_k,
            sensitivity_tolerance=source_settings.get("sensitivity_tolerance", 0.1),
            functional_tolerance=source_settings.get("functional_tolerance", 0.1),
        )
        denominator = source_components.functional_denominator.sum()
        functional_loss = (
            float(np.sqrt(source_components.functional_numerator.sum() / denominator))
            if denominator > 1e-24
            else None
        )
        return dict(
            k=source_k,
            functional_rms_relative=functional_loss,
            sensitivity_upper_conditional=bounds["sensitivity_upper"],
            passes_provisional_validation=bounds["joint_pass"],
            **bounds,
        )

    source_dimensions = list(range(1, source_rank.execution_limit + 1))
    source_selection_path = destination / "source_common_selection.csv"
    source_selection = (
        pd.read_csv(source_selection_path).to_dict("records")
        if source_selection_path.is_file()
        else []
    )
    finished_source = {int(row["k"]) for row in source_selection if "k" in row}
    pending_source = [k for k in source_dimensions if k not in finished_source]
    if workers == 1:
        new_source = [source_candidate(k) for k in pending_source]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            new_source = list(executor.map(source_candidate, pending_source))
    for row in new_source:
        source_selection.append(row)
        pd.DataFrame(source_selection).sort_values("k").to_csv(source_selection_path, index=False)
    source_selection = sorted(source_selection, key=lambda row: int(row["k"]))
    passing = [r["k"] for r in source_selection if r["passes_provisional_validation"]]
    source_selected_k = min(passing) if passing else None
    if any(k < 1 or k > source_rank.execution_limit for k in candidates):
        candidates = [k for k in candidates if 1 <= k <= source_rank.execution_limit]
    if not candidates:
        raise ValueError("No source-learnable transfer dimension")
    local_weights = bundle.aggregation_weights_monthly.reindex(target_news.index - 1).to_numpy(
        float
    )
    if not np.isfinite(local_weights).all():
        raise ValueError("Target origin-known local weights are incomplete")
    destination.mkdir(parents=True, exist_ok=True)
    curve_path = destination / "transfer_curve.csv"
    monthly_path = destination / "transfer_monthly_components.csv"
    rows = pd.read_csv(curve_path).to_dict("records") if curve_path.is_file() else []
    monthly_frame = pd.read_csv(monthly_path) if monthly_path.is_file() else pd.DataFrame()
    monthly = [monthly_frame] if len(monthly_frame) else []
    completed_targets = {
        (str(row["branch"]), int(row["k"])) for row in rows
        if "branch" in row and "k" in row
    }
    target_settings = target_config["directions"]
    target_whitened_news = target_news.news @ scale.invsqrt
    target_indices = {
        k: _moving_block_index_matrix(
            int(evaluation.sum()),
            block_length,
            repetitions,
            np.random.default_rng(base_seed + k),
        )
        for k in candidates
    }
    for branch, weights in (("common_function", equal), ("local_weights", local_weights)):
        tg = gradient_library(target_news, weights, [horizon], discount)[horizon]
        tr = dimension_manifest(
            branch, tg[tt], scale, target_config["directions"]["configuration_cap"]
        )
        local = learn_directions(tg[tt], scale, tr.execution_limit)
        sens = tg[evaluation] @ scale.sqrt
        target_reference = finite_function_reference(target_news, weights, horizon, discount)
        def target_candidate(k):
            """Implement the `target_candidate` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param k: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            basis = source_basis[:, :k]
            residual = sens - sens @ basis @ basis.T
            compressed_news = ((target_whitened_news @ basis) @ basis.T) @ scale.sqrt
            finite = finite_function_errors(
                target_news,
                scale,
                basis,
                weights,
                horizon,
                discount,
                reference=target_reference,
                compressed_news=compressed_news,
            ).loc[evaluation]
            components = pd.DataFrame(
                dict(
                    month=finite.index.astype(str),
                    k=k,
                    branch=branch,
                    sensitivity_numerator=np.sum(residual**2, axis=1),
                    sensitivity_denominator=np.sum(sens**2, axis=1),
                    functional_numerator=(finite.full - finite.retained).to_numpy() ** 2,
                    functional_denominator=finite.full.to_numpy() ** 2,
                    full=finite.full.to_numpy(),
                    retained=finite.retained.to_numpy(),
                    linear=finite.linear.to_numpy(),
                    curvature=finite.curvature.to_numpy(),
                )
            )
            num = components.select_dtypes("number").sum()
            same_rank = k <= local.actual_rank
            overlap = (
                weighted_overlap(basis, local.basis[:, :k], sens.T @ sens / len(sens))
                if same_rank
                else {}
            )
            interval = component_interval(
                components,
                repetitions=repetitions,
                block_length=block_length,
                seed=base_seed + k,
                sensitivity_tolerance=target_settings.get("sensitivity_tolerance", 0.1),
                functional_tolerance=target_settings.get("functional_tolerance", 0.1),
                resample_indices=target_indices[k],
            )
            row = dict(
                branch=branch,
                k=k,
                k_over_n=k / len(units),
                k_over_p=k / len(basis),
                sensitivity_loss=num.sensitivity_numerator / num.sensitivity_denominator,
                functional_relative_rms=np.sqrt(
                    num.functional_numerator / num.functional_denominator
                ),
                weighted_overlap=overlap.get("overlap"),
                local_mass=overlap.get("local_mass"),
                full_retention=overlap.get("full_retention"),
                projection_distance=projection_distance(basis, local.basis[:, :k])
                if same_rank
                else None,
                max_angle_degrees=float(
                    np.rad2deg(subspace_angles(basis, local.basis[:, :k])).max()
                )
                if same_rank
                else None,
                local_comparison_status="ok" if same_rank else "outside_target_numerical_rank",
                local_training_eigengap=eigen_gap(local.eigenvalues, k) if same_rank else None,
                is_us_decision_k=k == source_selected_k,
                **interval,
            )
            return row, components

        pending = [k for k in candidates if (branch, int(k)) not in completed_targets]
        if workers == 1:
            target_results = [target_candidate(k) for k in pending]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                target_results = list(executor.map(target_candidate, pending))
        for row, components in target_results:
            rows.append(row)
            monthly.append(components)
            pd.DataFrame(rows).sort_values(["branch", "k"]).to_csv(curve_path, index=False)
            pd.concat(monthly, ignore_index=True).drop_duplicates(
                ["branch", "k", "month"], keep="last"
            ).to_csv(monthly_path, index=False)
    pd.DataFrame(rows).sort_values(["branch", "k"]).to_csv(curve_path, index=False)
    pd.DataFrame(source_selection).sort_values("k").to_csv(source_selection_path, index=False)
    pd.concat(monthly, ignore_index=True).drop_duplicates(
        ["branch", "k", "month"], keep="last"
    ).to_csv(monthly_path, index=False)
    write_json(
        destination / "coordinate_manifest.json",
        dict(
            protocol="common_refit",
            centre=centre.tolist(),
            scale=units.tolist(),
            industry_order=list(source_daily.columns),
            invariance_audit=coordinate_invariance_audit(),
            function="signed finite propagation, zero-intercept target in common standardized units",
            vec_order="F",
            target_fitting="raw target returns; common standardization; own past-only ridge CV",
        ),
    )
    write_json(
        destination / "transfer_manifest.json",
        dict(
            protocol="common_refit",
            us_route=us_route,
            source=str(us_dir),
            target=str(cn_dir),
            source_rank=source_rank.as_dict(),
            source_refit=source_audit,
            target_refit=target_audit,
            target_input_sha256=file_hash(Path(china_bundle) / "manifest.json"),
            source_raw_returns_sha256=frame_digest(source_daily),
            target_raw_returns_sha256=frame_digest(target_daily),
            target_weights_sha256=frame_digest(bundle.aggregation_weights_monthly),
            source_common_function_relearned=True,
            source_selected_k=source_selected_k,
            local_coordinate_k_not_reused=True,
            source_selection_scope=(
                "source Validation; both Bonferroni joint one-sided upper bounds; "
                "conditional and uncalibrated"
            ),
            conditional_inference=dict(
                repetitions=repetitions,
                block_length=block_length,
                family_alpha=0.05,
                endpoint_alpha=0.025,
                interval_method="basic_Bonferroni_two_endpoint_95pct_joint_upper",
                sensitivity_tolerance=source_settings.get("sensitivity_tolerance", 0.1),
                functional_tolerance=source_settings.get("functional_tolerance", 0.1),
                calibrated=False,
            ),
            candidates=candidates,
            target_calendar=target_news.index[evaluation].astype(str).tolist(),
            claim_scope="conditional exploratory functional transfer; calibration and independent pricing required",
        ),
    )
    return destination / "transfer_curve.csv"


def source_target_matrix(sources, targets, *, scale, k, horizon=22, discount=1.0):
    """Common-target U_O/U_R/C_R matrix, including exact loss reconciliation.

    sources maps names to past-learned bases. Each target supplies news,
    gradients and weights already produced by common_refit, not local caches.
    """
    from ..models.representation import functional_end_points, source_aging_decomposition

    rows = []
    for target, objects in targets.items():
        losses = {}
        for source, basis in sources.items():
            if basis.shape[1] < k:
                raise ValueError("Every source must identify the same frozen k")
            values = functional_end_points(
                objects["news"],
                scale,
                basis[:, :k],
                objects["weights"],
                objects["gradients"],
                horizon=horizon,
                discount=discount,
            )
            losses[source] = values
            rows.append(dict(target=target, source=source, k=k, **values))
        if {"U_O", "U_R", "C_R"}.issubset(losses):
            for endpoint in ("sensitivity_loss", "functional_relative_rms"):
                reconciliation = source_aging_decomposition(
                    *(losses[name][endpoint] for name in ("U_O", "U_R", "C_R"))
                )
                rows.append(
                    dict(
                        target=target,
                        source="decomposition",
                        endpoint=endpoint,
                        k=k,
                        **reconciliation,
                    )
                )
    return pd.DataFrame(rows)
