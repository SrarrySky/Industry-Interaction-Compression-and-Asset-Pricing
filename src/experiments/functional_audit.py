"""Full-grid functional, mechanical, multi-output and news-predictability audits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.dimension_search import dimension_manifest
from ..models.operators import (
    NewsPath,
    finite_function_errors,
    learn_directions,
    propagation_value_gradient,
    retention_loss,
)


def gradient_library(news, weights, horizons, discount=1.0):
    """Implement the `gradient_library` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param news: Input argument used by this operation.
    :param weights: Input argument used by this operation.
    :param horizons: Input argument used by this operation.
    :param discount: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    weights = np.asarray(weights)
    if weights.ndim == 1:
        weights = np.repeat(weights[None], len(news.index), axis=0)
    return {
        int(h): np.array(
            [
                propagation_value_gradient(a, y, w, int(h), discount)[1]
                for a, y, w in zip(news.reference_matrices, news.states, weights, strict=True)
            ]
        )
        for h in dict.fromkeys(horizons)
    }


def full_grid_audit(
    news,
    scale,
    weights,
    *,
    train,
    evaluation,
    horizons,
    discount,
    cap,
    output,
    abs_tol=0.0,
    rel_tol=1e-8,
    additional_weights=None,
):
    """Implement the `full_grid_audit` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param news: Input argument used by this operation.
    :param scale: Input argument used by this operation.
    :param weights: Input argument used by this operation.
    :param train: Input argument used by this operation.
    :param evaluation: Input argument used by this operation.
    :param horizons: Input argument used by this operation.
    :param discount: Input argument used by this operation.
    :param cap: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param abs_tol: Input argument used by this operation.
    :param rel_tol: Input argument used by this operation.
    :param additional_weights: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from pathlib import Path

    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    required = [
        root / "horizon_dimension_curves.csv",
        root / "horizon_dimension_manifests.csv",
        root / "horizon_spectra.csv",
        root / "fixed_operator_geometry.json",
        root / "mechanical_control_curves.csv",
    ]
    if all(path.is_file() for path in required) and all(
        (root / name).is_file()
        for name in ("multi_function_curves.csv", "multi_function_manifest.json")
    ):
        return pd.read_csv(root / "horizon_dimension_curves.csv")
    libraries = gradient_library(news, weights, horizons, discount)
    curves_path = root / "horizon_dimension_curves.csv"
    manifests_path = root / "horizon_dimension_manifests.csv"
    spectra_path = root / "horizon_spectra.csv"
    rows = pd.read_csv(curves_path).to_dict("records") if curves_path.is_file() else []
    manifests = pd.read_csv(manifests_path).to_dict("records") if manifests_path.is_file() else []
    spectra = pd.read_csv(spectra_path).to_dict("records") if spectra_path.is_file() else []
    completed = {(int(row["horizon"]), int(row["k"])) for row in rows}
    for h, gradients in libraries.items():
        manifest = dimension_manifest(
            f"H{h}", gradients[train], scale, cap, abs_tol=abs_tol, rel_tol=rel_tol
        )
        if not any(int(row.get("horizon", -1)) == h for row in manifests):
            manifests.append({"horizon": h, **manifest.as_dict()})
        directions = learn_directions(
            gradients[train], scale, manifest.execution_limit, abs_tol=abs_tol, rel_tol=rel_tol
        )
        if not any(int(row.get("horizon", -1)) == h for row in spectra):
            for j, eigen in enumerate(directions.eigenvalues):
                spectra.append(dict(horizon=h, component=j + 1, eigenvalue=eigen))
        for k in range(1, manifest.execution_limit + 1):
            if (h, k) in completed:
                continue
            v = directions.basis[:, :k]
            finite = finite_function_errors(news, scale, v, weights, h, discount)
            f = finite.loc[evaluation]
            denominator = float(np.sum(f.full.to_numpy() ** 2))
            rows.append(
                dict(
                    horizon=h,
                    k=k,
                    k_over_n=k / len(news.states[0]),
                    k_over_p=k / gradients.shape[1],
                    effective_months=int(np.sum(evaluation)),
                    sensitivity_loss=retention_loss((gradients @ scale.sqrt)[evaluation], v),
                    functional_rms=(
                        float(np.sqrt(np.sum((f.full - f.retained) ** 2) / denominator))
                        if denominator > 1e-24
                        else None
                    ),
                    scope="fixed Train basis; no pricing-based dimension choice",
                )
            )
            pd.DataFrame(rows).sort_values(["horizon", "k"]).to_csv(curves_path, index=False)
    # F05: fixed reference A0 with actual states, using the SAME nondegenerate metric.
    a0 = np.mean(news.reference_matrices[train], axis=0)
    fixed = NewsPath(
        news.index,
        news.observed,
        news.predictions,
        news.news,
        news.delta,
        np.repeat(a0[None], len(news.index), axis=0),
        news.states,
    )
    fixed_gradients = gradient_library(fixed, weights, horizons, discount)
    geometry = []
    for h, g in fixed_gradients.items():
        singular = np.linalg.svd(g[train] @ scale.sqrt, compute_uv=False)
        geometry.append(
            dict(
                horizon=h,
                experiment="fixed_A_actual_Y",
                numerical_rank=int(np.sum(singular > singular[0] * rel_tol)),
                reference_matrix=a0.tolist(),
                metric="same frozen dynamic-news Omega",
            )
        )
    pd.DataFrame(rows).sort_values(["horizon", "k"]).to_csv(curves_path, index=False)
    pd.DataFrame(manifests).to_csv(manifests_path, index=False)
    pd.DataFrame(spectra).to_csv(spectra_path, index=False)
    from ..core.runtime import write_json

    write_json(root / "fixed_operator_geometry.json", geometry)
    auxiliary_path = root / "mechanical_control_curves.csv"
    auxiliary_rows = (
        pd.read_csv(auxiliary_path).to_dict("records") if auxiliary_path.is_file() else []
    )

    def auxiliary_curve(label, g, reference, w, h, subtract_first_order=False):
        """Implement the `auxiliary_curve` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param label: Input argument used by this operation.
        :param g: Input argument used by this operation.
        :param reference: Input argument used by this operation.
        :param w: Input argument used by this operation.
        :param h: Input argument used by this operation.
        :param subtract_first_order: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        try:
            manifest = dimension_manifest(
                label, g[train], scale, cap, abs_tol=abs_tol, rel_tol=rel_tol
            )
        except ValueError as exc:
            auxiliary_rows.append(dict(task=label, status="degenerate", reason=str(exc)))
            return
        directions = learn_directions(
            g[train], scale, manifest.execution_limit, abs_tol=abs_tol, rel_tol=rel_tol
        )
        finished = {int(row["k"]) for row in auxiliary_rows if row.get("task") == label and pd.notna(row.get("k"))}
        for k in range(1, manifest.execution_limit + 1):
            if k in finished:
                continue
            v = directions.basis[:, :k]
            finite = finite_function_errors(reference, scale, v, w, h, discount)
            if subtract_first_order:
                first = finite_function_errors(reference, scale, v, w, 1, discount)
                finite = finite - first
            f = finite.loc[evaluation]
            denominator = float(np.sum(f.full.to_numpy() ** 2))
            auxiliary_rows.append(
                dict(
                    task=label,
                    status="executed",
                    k=k,
                    sensitivity_loss=retention_loss(g[evaluation] @ scale.sqrt, v),
                    functional_relative_rms=(
                        float(np.sqrt(np.sum((f.full - f.retained) ** 2) / denominator))
                        if denominator > 1e-24
                        else None
                    ),
                    execution_limit=manifest.execution_limit,
                    numerical_rank=manifest.numerical_rank,
                )
            )
            pd.DataFrame(auxiliary_rows).to_csv(auxiliary_path, index=False)

    for h, g in libraries.items():
        auxiliary_curve(f"fixed_A_H{h}", fixed_gradients[h], fixed, weights, h)
        if h != 1 and 1 in libraries:
            auxiliary_curve(f"pure_higher_order_H{h}", g - libraries[1], news, weights, h, True)
    for label, w in (additional_weights or {}).items():
        for h in libraries:
            g = gradient_library(news, w, [h], discount)[h]
            auxiliary_curve(f"weights_{label}_H{h}", g, news, w, h)
    pd.DataFrame(auxiliary_rows).to_csv(auxiliary_path, index=False)
    # Fixed Train-scaled joint functional. An unavailable demand function is not invented.
    chosen = [h for h in (22, 66) if h in libraries]
    stack = []
    definitions = []
    for h in chosen:
        g = libraries[h]
        values = np.array(
            [
                propagation_value_gradient(
                    a,
                    y,
                    np.asarray(weights)[t] if np.asarray(weights).ndim == 2 else weights,
                    h,
                    discount,
                )[0]
                for t, (a, y) in enumerate(zip(news.reference_matrices, news.states, strict=True))
            ]
        )
        sd = np.std(values[train], ddof=1)
        if sd > 1e-14:
            stack.append(g / sd)
            definitions.append(dict(label=f"primary_H{h}", horizon=h, weights=weights, train_sd=sd))
    if "demand" in (additional_weights or {}):
        w = additional_weights["demand"]
        g = gradient_library(news, w, [22], discount)[22]
        ww = np.asarray(w)
        if ww.ndim == 1:
            ww = np.repeat(ww[None], len(news.index), axis=0)
        values = np.array(
            [
                propagation_value_gradient(a, y, weight, 22, discount)[0]
                for a, y, weight in zip(news.reference_matrices, news.states, ww, strict=True)
            ]
        )
        sd = values[train].std(ddof=1)
        if sd > 1e-14:
            stack.append(g / sd)
            definitions.append(dict(label="demand_H22", horizon=22, weights=w, train_sd=sd))
    if stack:
        joint = np.concatenate([g[train] for g in stack])
        manifest = dimension_manifest(
            "joint_horizons", joint, scale, cap, abs_tol=abs_tol, rel_tol=rel_tol
        )
        basis = learn_directions(
            joint, scale, manifest.execution_limit, abs_tol=abs_tol, rel_tol=rel_tol
        ).basis
        joint_rows = []
        for k in range(1, manifest.execution_limit + 1):
            losses = [retention_loss(g[evaluation] @ scale.sqrt, basis[:, :k]) for g in stack]
            energy = [float(np.sum((g[evaluation] @ scale.sqrt) ** 2)) for g in stack]
            finite_parts = []
            for item in definitions:
                finite = finite_function_errors(
                    news, scale, basis[:, :k], item["weights"], item["horizon"], discount
                ).loc[evaluation]
                finite_parts.append(
                    np.array([np.sum((finite.full - finite.retained) ** 2), np.sum(finite.full**2)])
                    / item["train_sd"] ** 2
                )
            numerator, denominator = np.sum(finite_parts, axis=0)
            joint_rows.append(
                dict(
                    k=k,
                    mean_loss=float(np.mean(losses)),
                    worst_output_loss=float(np.max(losses)),
                    joint_sensitivity_loss=float(np.dot(losses, energy) / np.sum(energy)),
                    joint_functional_relative_rms=float(np.sqrt(numerator / denominator))
                    if denominator > 1e-24
                    else None,
                    **{
                        f"sensitivity_loss_{d['label']}": loss
                        for d, loss in zip(definitions, losses, strict=True)
                    },
                )
            )
        pd.DataFrame(joint_rows).to_csv(root / "multi_function_curves.csv", index=False)
        write_json(
            root / "multi_function_manifest.json",
            dict(
                **manifest.as_dict(),
                functions=[{k: v for k, v in d.items() if k != "weights"} for d in definitions],
                demand_status="executed"
                if "demand" in (additional_weights or {})
                else "requires_release_audited_input",
            ),
        )
    return pd.DataFrame(rows)


def innovation_spectrum(news, *, output):
    """Implement the `innovation_spectrum` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param news: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    centered = np.asarray(news) - np.mean(news, axis=0)
    eigen = np.linalg.svd(centered / np.sqrt(max(1, len(centered) - 1)), compute_uv=False) ** 2
    share = eigen / eigen.sum()
    table = pd.DataFrame(
        dict(
            component=np.arange(1, len(eigen) + 1),
            eigenvalue=eigen,
            share=share,
            cumulative_share=np.cumsum(share),
        )
    )
    table.to_csv(output, index=False)
    return dict(
        participation_ratio=float(eigen.sum() ** 2 / np.sum(eigen**2)),
        entropy_effective_rank=float(np.exp(-np.sum(share[share > 0] * np.log(share[share > 0])))),
        numerical_rank=int(np.sum(eigen > eigen[0] * 1e-16)),
        centered=True,
        whitened=False,
    )


def predictability_audit(news, *, train, evaluation, state=None, ridge=0.01):
    """Frozen low-complexity forecast diagnostics; no assertion of true MDS."""
    u = np.asarray(news, float)
    predictors = np.column_stack([np.ones(len(u)), np.vstack([np.zeros(u.shape[1]), u[:-1]])])
    if state is not None:
        predictors = np.column_stack([predictors, np.asarray(state)])
    penalty = np.diag(np.r_[0.0, np.repeat(ridge, predictors.shape[1] - 1)])
    x, y = predictors[train], u[train]
    coef = np.linalg.lstsq(x.T @ x / len(x) + penalty, x.T @ y / len(x), rcond=None)[0]
    prediction = predictors[evaluation] @ coef
    observed = u[evaluation]
    return dict(
        prediction_mse=float(np.mean((observed - prediction) ** 2)),
        zero_forecast_mse=float(np.mean(observed**2)),
        scope="diagnostic prediction against past measured news; not proof of MDS",
    )
