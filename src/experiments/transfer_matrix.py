"""Raw-data common-coordinate US aging / contemporaneous-market transfer.

Only the frozen source projection transfers. Target news, returns, RF and pricing
parameters remain local. This driver deliberately does not read analysis caches.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from ..core.protocol import (
    append_usage_ledger,
    ensure_resume_contract,
    finish_run,
    frame_digest,
    start_run,
)
from ..core.runtime import write_json
from ..datasets.data import compound_daily_returns, excess_returns
from ..equities.transfer import _refit
from ..models.dimension_search import dimension_manifest
from ..models.operators import (
    NewsPath,
    OperatorPath,
    Scale,
    covariance_scale,
    finite_function_errors,
    learn_directions,
)
from ..models.pricing import PricingConfig, evaluate_pricing
from ..models.representation import projection_distance, weighted_overlap
from .functional_audit import gradient_library
from .inference import moving_block_indices
from .pipeline import _dimension_decision, ratio_bound
from .pricing_audit import load_saved_results, write_pricing_audit


def _mask(index, bounds):
    """Implement the `_mask` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param index: Input argument used by this operation.
    :param bounds: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return (index >= bounds[0]) & (index <= bounds[1])


def transfer_components(news, gradients, scale, basis, weights, horizon, discount, mask):
    """Implement the `transfer_components` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param news: Input argument used by this operation.
    :param gradients: Input argument used by this operation.
    :param scale: Input argument used by this operation.
    :param basis: Input argument used by this operation.
    :param weights: Input argument used by this operation.
    :param horizon: Input argument used by this operation.
    :param discount: Input argument used by this operation.
    :param mask: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    sensitivity = gradients[mask] @ scale.sqrt
    omitted = sensitivity - sensitivity @ basis @ basis.T
    finite = finite_function_errors(news, scale, basis, weights, horizon, discount).loc[mask]
    return pd.DataFrame(
        {
            "month": finite.index.astype(str),
            "sensitivity_numerator": np.sum(omitted**2, axis=1),
            "sensitivity_denominator": np.sum(sensitivity**2, axis=1),
            "functional_numerator": (finite.full - finite.retained).to_numpy() ** 2,
            "functional_denominator": finite.full.to_numpy() ** 2,
            "full": finite.full.to_numpy(),
            "retained": finite.retained.to_numpy(),
            "linear": finite.linear.to_numpy(),
            "curvature": finite.curvature.to_numpy(),
        }
    )


def paired_transfer_inference(components, *, block_length=12, repetitions=4999, seed=42):
    """Same target calendar and same draws for every source and both endpoints.

    Bonferroni simultaneous one-sided bounds cover the two declared endpoints
    conditionally if the registered block approximation is calibrated. The code
    does not infer such calibration from the number of bootstrap resamples.
    """
    if repetitions < 19 or block_length < 1:
        raise ValueError("At least 19 resamples and a positive block length required")
    calendars = [pd.PeriodIndex(x.month, freq="M") for x in components.values()]
    if not calendars or any(not calendars[0].equals(x) for x in calendars[1:]):
        raise ValueError("All transfer sources must use identical ordered target months")
    dates = calendars[0]
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Transfer dates must be sorted and unique")
    contiguous = bool(np.all(np.diff(dates.asi8) == 1))
    supported = contiguous and len(dates) >= max(24, 2 * block_length)
    fields = [
        "sensitivity_numerator",
        "sensitivity_denominator",
        "functional_numerator",
        "functional_denominator",
    ]
    rng = np.random.default_rng(seed)
    indices = (
        np.array([moving_block_indices(len(dates), block_length, rng) for _ in range(repetitions)])
        if supported
        else np.empty((0, len(dates)), int)
    )
    rows, draws = [], {}
    for source, frame in components.items():
        values = frame[fields].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Finite nonnegative transfer components required")
        totals = values.sum(axis=0)
        valid = totals[1] > 1e-24 and totals[3] > 1e-24
        estimate = (
            np.array([totals[0] / totals[1], np.sqrt(totals[2] / totals[3])])
            if valid
            else np.array([np.nan] * 2)
        )
        row = dict(
            source=source,
            sensitivity_loss=estimate[0],
            functional_relative_rms=estimate[1],
            n_months=len(dates),
            calendar_contiguous=contiguous,
            sensitivity_upper=None,
            functional_upper=None,
            interval_status="unavailable_calendar_history_or_denominator",
            inference_scope="conditional_on_frozen_training_objects",
            calibration_status="uncalibrated",
            formal_transfer_pass=False,
        )
        if valid and supported:
            sampled = values[indices].sum(axis=1)
            legal = (sampled[:, 1] > 1e-24) & (sampled[:, 3] > 1e-24)
            if legal.all():
                sample = np.column_stack(
                    [sampled[:, 0] / sampled[:, 1], np.sqrt(sampled[:, 2] / sampled[:, 3])]
                )
                draws[source] = sample
                error = sample - estimate
                upper = estimate - np.quantile(error, 0.025, axis=0)
                row.update(
                    sensitivity_upper=upper[0],
                    functional_upper=upper[1],
                    interval_status="available_conditional_uncalibrated",
                    interval_method="basic_Bonferroni_two_endpoint_95pct_joint_upper",
                )
        rows.append(row)
    return pd.DataFrame(rows), draws, indices


def run_transfer_matrix(us_bundle, china_bundle, config, output):
    """Run U_O/U_R/C_R x US/CN, fixed k, both task endpoints and local pricing."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(config)
    tc = cfg["transfer_matrix"]
    bounds = {
        key: tuple(tc[key])
        for key in ("old_train", "source_validation", "recent_train", "evaluation")
    }
    if not (
        pd.Period(bounds["old_train"][1], "M") < pd.Period(bounds["source_validation"][0], "M")
        and pd.Period(bounds["source_validation"][1], "M") < pd.Period(bounds["evaluation"][0], "M")
        and pd.Period(bounds["recent_train"][1], "M") < pd.Period(bounds["evaluation"][0], "M")
    ):
        raise ValueError("All basis training and source selection must precede target evaluation")
    if tc.get("evidence", "exploratory") != "exploratory":
        raise ValueError(
            "This historical replay is exploratory; confirmation needs an independently audited unused window"
        )
    raw = {"US": us_bundle.industry_daily, "CN": china_bundle.industry_daily}
    if list(raw["US"].columns) != list(raw["CN"].columns):
        raise ValueError("Common industry definitions AND order must match before refitting")
    if len(raw["US"].columns) < 2:
        raise ValueError("Common transfer requires at least two industries")
    units_train = raw["US"].loc[_mask(raw["US"].index.to_period("M"), bounds["old_train"])]
    centre, units = units_train.mean().to_numpy(), units_train.std().to_numpy()
    input_identity = {market: frame_digest(daily) for market, daily in raw.items()}
    ensure_resume_contract(root, seed=cfg.get("seed"), data_inputs=input_identity)
    completed_manifest = root / "run_manifest.json"
    completed_output = root / "transfer_comparison.csv"
    if completed_manifest.is_file() and completed_output.is_file():
        saved = json.loads(completed_manifest.read_text())
        if saved.get("status") == "completed":
            return completed_output
    run = start_run(
        root,
        cfg,
        {"US": us_bundle.manifest, "CN": china_bundle.manifest},
        phase="exploratory_transfer_matrix",
        inputs=input_identity,
    )
    frozen_path = root / "frozen_objects.npz"
    required_frozen = {
        f"{market}_{name}"
        for market in ("US", "CN")
        for name in (
            "matrices", "path_states", "intercepts", "path_months", "news",
            "predictions", "delta", "news_months", "reference_matrices", "origin_states",
        )
    } | {"omega", "omega_sqrt", "omega_invsqrt", "U_O", "U_R", "C_R"}
    frozen = None
    if frozen_path.is_file():
        try:
            frozen = np.load(frozen_path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            frozen = None
    restored_frozen = frozen is not None and required_frozen.issubset(frozen.files)
    paths, news, audits = {}, {}, {}
    for market, daily in raw.items():
        if restored_frozen:
            paths[market] = OperatorPath(
                pd.PeriodIndex(frozen[f"{market}_path_months"].astype(str), freq="M"),
                frozen[f"{market}_matrices"], frozen[f"{market}_path_states"],
                frozen[f"{market}_intercepts"], centre, units, pd.DataFrame(),
            )
            news[market] = NewsPath(
                pd.PeriodIndex(frozen[f"{market}_news_months"].astype(str), freq="M"),
                frozen[f"{market}_predictions"] + frozen[f"{market}_news"],
                frozen[f"{market}_predictions"], frozen[f"{market}_news"],
                frozen[f"{market}_delta"], frozen[f"{market}_reference_matrices"],
                frozen[f"{market}_origin_states"],
            )
            audits[market] = {"status": "restored_from_frozen_objects"}
        else:
            local = copy.deepcopy(cfg)
            train = (
                bounds["old_train"]
                if market == "US"
                else tuple(tc.get("china_unit_training", bounds["recent_train"]))
            )
            local["splits"].update(train_start=train[0], train_end=train[1])
            paths[market], news[market], audits[market] = _refit(
                daily, local, centre, units, evaluation_end=bounds["evaluation"][1]
            )
    st = _mask(news["US"].index, bounds["old_train"])
    scale = (
        Scale(frozen["omega"], frozen["omega_sqrt"], frozen["omega_invsqrt"])
        if restored_frozen
        else covariance_scale(
            news["US"].news[st], cfg["directions"]["eta"], cfg["directions"]["kappa"]
        )
    )
    n = len(units)
    equal = np.ones(n) / n
    h, discount = cfg["functional"]["horizon"], cfg["functional"]["discount"]
    gradients = {m: gradient_library(x, equal, [h], discount)[h] for m, x in news.items()}
    settings = cfg["directions"]
    specifications = {
        "U_O": ("US", bounds["old_train"]),
        "U_R": ("US", bounds["recent_train"]),
        "C_R": ("CN", bounds["recent_train"]),
    }
    bases, ranks, masks = {}, {}, {}
    rank_rows = []
    for source, (market, train_bounds) in specifications.items():
        masks[source] = _mask(news[market].index, train_bounds)
        g = gradients[market][masks[source]]
        cap = int(tc.get("configuration_cap", 144))
        if source == "C_R":
            cap = min(cap, int(tc.get("china_configuration_cap", 82)))
        rank = dimension_manifest(
            source,
            g,
            scale,
            cap,
            abs_tol=settings.get("rank_abs_tolerance", 0),
            rel_tol=settings.get("rank_rel_tolerance", 1e-8),
        )
        ranks[source] = rank
        bases[source] = (
            frozen[source]
            if restored_frozen
            else learn_directions(
                g,
                scale,
                rank.execution_limit,
                abs_tol=settings.get("rank_abs_tolerance", 0),
                rel_tol=settings.get("rank_rel_tolerance", 1e-8),
            ).basis
        )
        rank_rows.append(
            {**rank.as_dict(), "train_start": train_bounds[0], "train_end": train_bounds[1]}
        )
    pd.DataFrame(rank_rows).to_csv(root / "branch_dimension_manifest.csv", index=False)
    if not restored_frozen:
        frozen_payload = {
            "centre": centre, "scale": units, "omega": scale.covariance,
            "omega_sqrt": scale.sqrt, "omega_invsqrt": scale.invsqrt, **bases,
        }
        for market in ("US", "CN"):
            frozen_payload.update({
                f"{market}_matrices": paths[market].matrices,
                f"{market}_path_states": paths[market].states,
                f"{market}_intercepts": paths[market].intercepts,
                f"{market}_path_months": paths[market].index.astype(str).to_numpy(dtype="U7"),
                f"{market}_news": news[market].news,
                f"{market}_predictions": news[market].predictions,
                f"{market}_delta": news[market].delta,
                f"{market}_news_months": news[market].index.astype(str).to_numpy(dtype="U7"),
                f"{market}_reference_matrices": news[market].reference_matrices,
                f"{market}_origin_states": news[market].states,
            })
        np.savez_compressed(frozen_path, **frozen_payload)
    validation = _mask(news["US"].index, bounds["source_validation"])
    selection = []
    for k in range(1, ranks["U_O"].execution_limit + 1):
        comp = transfer_components(
            news["US"], gradients["US"], scale, bases["U_O"][:, :k], equal, h, discount, validation
        )
        upper = ratio_bound(
            comp[["sensitivity_numerator", "sensitivity_denominator"]],
            settings["block_length"],
            settings["selection_repetitions"],
            np.random.default_rng([cfg["seed"], k, 382]),
            dates=comp.month,
        )
        denominator = comp.functional_denominator.sum()
        loss = (
            np.sqrt(comp.functional_numerator.sum() / denominator)
            if denominator > 1e-24
            else np.nan
        )
        selection.append(
            dict(
                k=k,
                sensitivity_upper_conditional=upper,
                functional_rms_relative=loss,
                passes_provisional_validation=bool(
                    upper <= settings["sensitivity_tolerance"]
                    and loss <= settings["functional_tolerance"]
                ),
            )
        )
    selected, fallback, downstream, decision = _dimension_decision(
        selection, settings["sensitivity_tolerance"], settings["functional_tolerance"]
    )
    pd.DataFrame(selection).to_csv(root / "source_selection.csv", index=False)
    k = int(tc.get("fixed_k") or downstream)
    if k > min(r.execution_limit for r in ranks.values()):
        raise ValueError("Frozen source k exceeds a recent/local rank; do not silently truncate it")
    role = "source_selected" if k == selected else "diagnostic_fixed_k"
    # One common evaluation calendar across both targets preserves simultaneous macro shocks.
    calendars = [x.index[_mask(x.index, bounds["evaluation"])] for x in news.values()]
    common = calendars[0].intersection(calendars[1])
    if not len(common):
        raise ValueError("No shared US/CN target calendar")
    monthly_path = root / "transfer_monthly_components.csv"
    comparison_path = root / "transfer_comparison.csv"
    reconciliation_path = root / "source_aging_decomposition.csv"
    geometry_path = root / "geometry.json"
    saved_monthly = pd.read_csv(monthly_path) if monthly_path.is_file() else pd.DataFrame()
    saved_results = pd.read_csv(comparison_path) if comparison_path.is_file() else pd.DataFrame()
    saved_reconciliation = (
        pd.read_csv(reconciliation_path) if reconciliation_path.is_file() else pd.DataFrame()
    )
    saved_geometry = json.loads(geometry_path.read_text()) if geometry_path.is_file() else []
    monthly = [saved_monthly] if len(saved_monthly) else []
    results = [saved_results] if len(saved_results) else []
    reconciliation = saved_reconciliation.to_dict("records")
    geometry = list(saved_geometry)
    all_draws = {}
    paired_path = root / "paired_draws.npz"
    if paired_path.is_file():
        with np.load(paired_path, allow_pickle=False) as saved_draws:
            all_draws = {key: saved_draws[key] for key in saved_draws.files if key != "indices"}
            indices = saved_draws["indices"] if "indices" in saved_draws.files else np.empty((0, 0), int)
    completed_markets = {
        market for market in ("US", "CN")
        if len(saved_results) and int(saved_results.target.eq(market).sum()) == len(bases)
        and len(saved_monthly) and set(saved_monthly.loc[saved_monthly.target.eq(market), "source"]) == set(bases)
        and sum(str(row.get("target")) == market for row in saved_geometry) == len(bases)
        and len(saved_reconciliation)
        and int(saved_reconciliation.target.eq(market).sum()) == 2
        and paired_path.is_file()
    }
    seed = int(cfg["seed"])
    for market in ("US", "CN"):
        if market in completed_markets:
            continue
        em = news[market].index.isin(common)
        components = {}
        for source, basis in bases.items():
            comp = transfer_components(
                news[market], gradients[market], scale, basis[:, :k], equal, h, discount, em
            )
            components[source] = comp
            monthly.append(comp.assign(target=market, source=source, k=k))
        table, draws, indices = paired_transfer_inference(
            components,
            block_length=int(tc.get("block_length", 12)),
            repetitions=int(tc.get("resamples", 4999)),
            seed=seed,
        )
        table["target"], table["k"], table["k_role"] = market, k, role
        table["provisional_joint_within_tolerances"] = (
            table.sensitivity_upper <= settings["sensitivity_tolerance"]
        ) & (table.functional_upper <= settings["functional_tolerance"])
        results.append(table)
        all_draws.update({f"{market}_{key}": value for key, value in draws.items()})
        ce = gradients[market][em] @ scale.sqrt
        ce = ce.T @ ce / len(ce)
        local = bases["U_R" if market == "US" else "C_R"][:, :k]
        for source, basis in bases.items():
            angles = np.rad2deg(subspace_angles(basis[:, :k], local))
            geometry.append(
                dict(
                    target=market,
                    source=source,
                    k=k,
                    angles_degrees=angles.tolist(),
                    projection_distance=projection_distance(basis[:, :k], local),
                    **weighted_overlap(basis[:, :k], local, ce),
                )
            )
        for j, endpoint in enumerate(("sensitivity_loss", "functional_relative_rms")):
            indexed = table.set_index("source")[endpoint]
            aging, country = indexed.U_O - indexed.U_R, indexed.U_R - indexed.C_R
            total = indexed.U_O - indexed.C_R
            row = dict(
                target=market,
                endpoint=endpoint,
                source_aging=aging,
                contemporaneous_source_gap=country,
                total_gap=total,
                reconciliation_error=aging + country - total,
                lower=None,
                upper=None,
            )
            if len(draws) == 3:
                gap = draws["U_O"][:, j] - draws["C_R"][:, j]
                error = gap - total
                row.update(
                    lower=total - np.quantile(error, 0.975), upper=total - np.quantile(error, 0.025)
                )
                all_draws[f"{market}_{endpoint}_aging"] = draws["U_O"][:, j] - draws["U_R"][:, j]
                all_draws[f"{market}_{endpoint}_country"] = draws["U_R"][:, j] - draws["C_R"][:, j]
            reconciliation.append(row)
        pd.concat(monthly, ignore_index=True).drop_duplicates(
            ["target", "source", "month"], keep="last"
        ).to_csv(monthly_path, index=False)
        pd.concat(results, ignore_index=True).drop_duplicates(
            ["target", "source"], keep="last"
        ).to_csv(comparison_path, index=False)
        pd.DataFrame(reconciliation).drop_duplicates(
            ["target", "endpoint"], keep="last"
        ).to_csv(reconciliation_path, index=False)
        write_json(geometry_path, geometry)
        np.savez_compressed(paired_path, indices=indices, **all_draws)
    pd.concat(monthly, ignore_index=True).drop_duplicates(
        ["target", "source", "month"], keep="last"
    ).to_csv(monthly_path, index=False)
    pd.concat(results, ignore_index=True).drop_duplicates(
        ["target", "source"], keep="last"
    ).to_csv(comparison_path, index=False)
    pd.DataFrame(reconciliation).drop_duplicates(
        ["target", "endpoint"], keep="last"
    ).to_csv(reconciliation_path, index=False)
    write_json(geometry_path, geometry)
    np.savez_compressed(paired_path, indices=indices, **all_draws)
    # Matched-dimension random-subspace geometry explicitly quantifies forced intersection.
    rng = np.random.default_rng([seed, 738])
    random = []
    for draw in range(int(tc.get("random_subspaces", 100))):
        v = np.linalg.qr(rng.normal(size=(len(scale.sqrt), k)))[0]
        random.append(
            dict(
                draw=draw,
                k=k,
                forced_intersection_minimum=max(0, 2 * k - len(v)),
                distance_to_old_US=projection_distance(v, bases["U_O"][:, :k]),
                max_angle_degrees=float(np.rad2deg(subspace_angles(v, bases["U_O"][:, :k])).max()),
            )
        )
    pd.DataFrame(random).to_csv(root / "matched_random_geometry.csv", index=False)
    if tc.get("pricing", True):
        for market, bundle in (("US", us_bundle), ("CN", china_bundle)):
            _local_pricing(
                bundle,
                news[market],
                bases,
                k,
                scale,
                cfg,
                root / "pricing" / market,
                paths[market],
                raw[market],
            )
    write_json(
        root / "transfer_manifest.json",
        dict(
            run_id=run["run_id"],
            bounds=bounds,
            common_months=common.astype(str).tolist(),
            k=k,
            selected_k=selected,
            fallback_k=fallback,
            k_role=role,
            decision=decision,
            metric_source="old US Train only",
            industry_order=list(raw["US"].columns),
            vec_order="F",
            function="equal-weight common signed propagation",
            horizon=h,
            discount=discount,
            source_ranks={s: r.as_dict() for s, r in ranks.items()},
            refit_audits=audits,
            target_parameters="local; only basis transfers",
            evidence="exploratory_historical_replay",
            formal_transfer_authorized=False,
            training_reestimation_scope="not in conditional intervals; separate generated calibration required",
        ),
    )
    for market in ("US", "CN"):
        for role, window in (
            ("old_train", bounds["old_train"]),
            ("recent_train", bounds["recent_train"]),
            ("evaluation", bounds["evaluation"]),
        ):
            if market == "CN" and role == "old_train":
                continue
            append_usage_ledger(
                root / "data_usage.jsonl",
                market=market,
                months=pd.period_range(*window, freq="M"),
                endpoint="common_function_transfer",
                action="evaluate" if role == "evaluation" else "tune",
                run_id=run["run_id"],
                purpose="exploratory historical replay: " + role,
            )
    finish_run(root, run)
    return root / "transfer_comparison.csv"


def _local_pricing(bundle, news, bases, k, scale, cfg, root, path, raw):
    """Implement the `_local_pricing` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param bundle: Input argument used by this operation.
    :param news: Input argument used by this operation.
    :param bases: Input argument used by this operation.
    :param k: Input argument used by this operation.
    :param scale: Input argument used by this operation.
    :param cfg: Input argument used by this operation.
    :param root: Input argument used by this operation.
    :param path: Input argument used by this operation.
    :param raw: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    factors = bundle.factors_monthly
    rf = factors.RF
    columns = [
        c
        for c in cfg.get("benchmarks", {}).get(
            "factors", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
        )
        if c in factors
    ]
    benchmark = factors[columns]
    donors = getattr(bundle, "donor_monthly", None)
    if donors is None:
        donors = compound_daily_returns(raw)
    donor, test = excess_returns(donors, rf), excess_returns(bundle.size_bm_monthly, rf)
    market = getattr(bundle, "donor_market_daily", None)
    market = raw.mean(axis=1) if market is None else market
    q = np.log(market.rolling(22).std().clip(lower=1e-12))
    q = q.groupby(q.index.to_period("M")).last()
    training = q.loc[
        cfg["transfer_matrix"]["recent_train"][0] : cfg["transfer_matrix"]["recent_train"][1]
    ]
    q = (q - training.mean()) / training.std()
    pc = PricingConfig(**cfg["pricing"])
    pc = replace(pc, evaluation_conditional=True)
    start, end = cfg["transfer_matrix"]["evaluation"]
    models = {"LOCAL_BASE": benchmark}
    for source, basis in bases.items():
        realized = news.news @ scale.invsqrt @ basis[:, :k]
        f = pd.DataFrame(realized, index=news.index, columns=[f"OP{j + 1}" for j in range(k)])
        models["LOCAL_BASE_OP" if source == "U_O" else "LOCAL_BASE_" + source] = benchmark.join(f)
    allnews = pd.DataFrame(
        news.news @ scale.invsqrt,
        index=news.index,
        columns=[f"ALLNEWS{j + 1}" for j in range(len(scale.sqrt))],
    )
    models["LOCAL_BASE_ALLNEWS"] = benchmark.join(allnews)
    fitted = {}
    saved = load_saved_results(root) if (root / "pricing").is_dir() else {}
    for name, frame in models.items():
        result = saved.get(name)
        required = ("predictions", "pricing_errors", "euler_moments", "evaluation_weight", "summary")
        if result is None or not all(hasattr(result, field) for field in required):
            result = evaluate_pricing(
                donor,
                test,
                frame,
                rf,
                state=q,
                evaluation_start=start,
                evaluation_end=end,
                traditional_columns=columns,
                config=pc,
            )
            result.save(root / "pricing" / name)
        fitted[name] = result
    audit_root = root / "pricing_audit"
    if not all(
        (audit_root / name).is_file()
        for name in ("audit_summary.json", "comparison_manifest.json", "paired_losses.csv")
    ):
        write_pricing_audit(
            audit_root,
            route="common_transfer_local_pricing",
            results=fitted,
            benchmark="LOCAL_BASE",
            evaluation_start=start,
            evaluation_end=end,
            n_bootstrap=cfg["transfer_matrix"].get("resamples", 4999),
            seed=cfg["seed"],
        )
