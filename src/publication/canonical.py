"""Numerical tables and figures from canonical comparisons and transfer rows only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import ensure_resume_contract
from ..core.runtime import write_json


def export_canonical(runs, output, evidence=None):
    """Export canonical result tables and bind every upstream evidence stage.

    Parameters
    ----------
    runs : mapping
        Named estimation or transfer directories supplying canonical CSV rows.
    output : path-like
        New export directory.
    evidence : mapping, optional
        Named calibration, simulation, or bootstrap roots. Their top-level
        Named upstream evidence directories recorded with the export.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    products = {
        name: []
        for name in (
            "paired_losses",
            "h3_fullnews_audit",
            "comparison_samples",
            "first_eligible_months",
            "stability_monthly",
            "stability_summary",
            "regularization_paths",
            "representation_results",
            "euler_components",
            "influence_months",
            "availability_ledger",
            "history_eligibility",
            "dimension_curves",
            "branch_dimension_manifest",
            "functional_mechanics",
            "transfer_comparison",
            "transfer_curve",
            "source_aging_decomposition",
            "transfer_monthly_components",
        )
    }
    sources = {}
    for route, directory in runs.items():
        directory = Path(directory)
        pricing_manifest = directory / "pricing_audit/comparison_manifest.json"
        transfer_manifest = directory / "transfer_manifest.json"
        if not pricing_manifest.is_file() and not transfer_manifest.is_file():
            raise ValueError(
                f"{route}: canonical comparison audit missing; legacy own/full-menu numbers are not substituted"
            )
        source_files = {}
        for name in products:
            folder = (
                directory / "pricing_audit"
                if name
                in {
                    "paired_losses",
                    "h3_fullnews_audit",
                    "comparison_samples",
                    "first_eligible_months",
                    "stability_monthly",
                    "stability_summary",
                    "regularization_paths",
                    "representation_results",
                    "euler_components",
                    "influence_months",
                    "availability_ledger",
                    "history_eligibility",
                }
                else directory
            )
            path = folder / (name + ".csv")
            if name == "dimension_curves":
                path = directory / "summary.json"
                if not path.is_file():
                    continue
                summary = json.loads(path.read_text())
                frame = pd.DataFrame(summary.get("selection", []))
                if not len(frame):
                    continue
                frame["selected_k"] = summary.get("selected_k")
                frame["fallback_k"] = summary.get("fallback_k")
                frame["dimension_role"] = np.where(
                    frame.k.eq(summary.get("selected_k")),
                    "provisional_source_selection",
                    np.where(
                        frame.k.eq(summary.get("fallback_k")), "diagnostic_fallback", "candidate"
                    ),
                )
            elif path.is_file():
                try:
                    frame = pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    continue
            else:
                continue
            source_files[str(path.relative_to(directory))] = str(path)
            frame["route"] = route
            products[name].append(frame)
        for manifest in (pricing_manifest, transfer_manifest):
            if manifest.exists():
                source_files[str(manifest.relative_to(directory))] = str(manifest)
        sources[route] = dict(path=str(directory), files=source_files)
    ensure_resume_contract(root, seed=None, data_inputs={})
    existing_manifest = root / "export_manifest.json"
    if existing_manifest.is_file():
        saved = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if all((root / name).is_file() for name in saved.get("products", [])):
            return root
    for name, frames in products.items():
        product = root / (name + ".csv")
        if not product.is_file():
            (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()).to_csv(
                product, index=False
            )
    _figures(root)
    _manuscript_assets(root)
    evidence_sources = {}
    for name, directory in (evidence or {}).items():
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"{name}: evidence directory missing: {directory}")
        candidates = sorted(
            {
                *directory.glob("*manifest*.json"),
                *directory.glob("*summary*.json"),
                *directory.glob("*metrics*.json"),
                *directory.glob("*.csv"),
            }
        )
        if not candidates:
            raise ValueError(f"{name}: no top-level evidence manifest, summary, metrics, or CSV")
        evidence_sources[name] = {
            "path": str(directory),
            "files": [path.name for path in candidates if path.is_file()],
        }
    write_json(
        root / "export_manifest.json",
        dict(
            sources=sources,
            evidence_sources=evidence_sources,
            products=[
                str(p.relative_to(root))
                for p in sorted(root.rglob("*"))
                if p.is_file() and p.name != "export_manifest.json"
            ],
            policy="all figures and numerical tables read the exported canonical CSVs; no manuscript constants",
        ),
    )
    return root


def install_manuscript_assets(source, output):
    """Install verified canonical tables and figures into a fresh manuscript tree."""
    source = Path(source)
    destination = Path(output)
    manifest_path = source / "export_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical export manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [name for name in manifest.get("products", []) if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Canonical export products missing: {missing}")
    for name in ("tables", "figures"):
        if not (source / name).is_dir():
            raise FileNotFoundError(f"Canonical manuscript directory missing: {source / name}")
    ensure_resume_contract(destination, seed=None, data_inputs={})
    asset_manifest = destination / "asset_manifest.json"
    if asset_manifest.is_file():
        saved = json.loads(asset_manifest.read_text(encoding="utf-8"))
        if all((destination / name).is_file() for name in saved.get("files", [])):
            return destination
    destination.mkdir(parents=True, exist_ok=True)
    for folder in ("tables", "figures"):
        for origin in sorted((source / folder).rglob("*")):
            if not origin.is_file():
                continue
            target = destination / origin.relative_to(source)
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, target)
    generated_results = source / "generated_results.tex"
    if not generated_results.is_file():
        raise FileNotFoundError(f"Generated manuscript narrative missing: {generated_results}")
    if not (destination / generated_results.name).is_file():
        shutil.copy2(generated_results, destination / generated_results.name)
    write_json(
        destination / "asset_manifest.json",
        {
            "canonical_export": str(source.resolve()),
            "files": [
                str(path.relative_to(destination))
                for path in sorted(destination.rglob("*"))
                if path.is_file()
            ],
        },
    )
    return destination


def _figures(root):
    """Implement the `_figures` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param root: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        """Read the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param name: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        try:
            return pd.read_csv(root / (name + ".csv"))
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def save(fig, name):
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param fig: Input argument used by this operation.
        :param name: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        png, pdf = root / (name + ".png"), root / (name + ".pdf")
        if png.is_file() and pdf.is_file():
            plt.close(fig)
            return
        fig.tight_layout()
        if not png.is_file():
            fig.savefig(png, dpi=180, bbox_inches="tight")
        if not pdf.is_file():
            fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)

    curves = read("dimension_curves")
    if len(curves):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        for route, group in curves.groupby("route", sort=True):
            group = group.sort_values("k")
            for ax, xlabel, key in zip(
                axes,
                ["Dimension k", "Dimension / industries", "Dimension / parameters"],
                ["k", "k_over_n", "k_over_p"],
                strict=True,
            ):
                if key not in group:
                    continue
                ax.plot(
                    group[key], group.sensitivity_loss, label=str(route) + ": sensitivity", lw=1.4
                )
                ax.plot(
                    group[key],
                    group.functional_rms_relative,
                    label=str(route) + ": finite function",
                    lw=1.4,
                    ls="--",
                )
                ax.set_xlabel(xlabel)
                ax.grid(alpha=0.18)
        axes[0].set_ylabel("Relative omission loss")
        axes[-1].legend(frameon=False, fontsize=7)
        fig.suptitle("Fixed training basis: complete dimension curves", fontsize=11)
        save(fig, "dimension_budgets")
    pairs = read("paired_losses")
    if len(pairs):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, cid, title in zip(
            axes,
            ["op_vs_base_pricing", "h3_fullnews_pricing"],
            ["Retained OP minus baseline", "Retained OP minus complete news"],
            strict=True,
        ):
            panel = pairs[(pairs.comparison_id == cid) & (pairs.endpoint == "pricing")].sort_values(
                "route"
            )
            labels = []
            for j, (_, row) in enumerate(panel.iterrows()):
                labels.append(f"{row.route} (T={int(row.n_months)})")
                if pd.notna(row.delta_bps_month):
                    ax.scatter(j, row.delta_bps_month, color="#23586B", zorder=3)
                if pd.notna(row.get("ci_lower_bps_month")) and pd.notna(
                    row.get("ci_upper_bps_month")
                ):
                    ax.plot(
                        [j, j],
                        [row.get("ci_lower_bps_month"), row.get("ci_upper_bps_month")],
                        color="#23586B",
                        lw=1.5,
                    )
            ax.axhline(0, color="#777777", lw=0.7)
            if cid == "h3_fullnews_pricing":
                margins = (
                    panel.margin_bps_month.dropna().unique()
                    if "margin_bps_month" in panel
                    else np.array([])
                )
                if len(margins) == 1:
                    ax.axhline(
                        margins[0], color="#B86B40", ls="--", lw=0.9, label="Registered margin"
                    )
                    ax.legend(frameon=False, fontsize=8)
            ax.set_xticks(range(len(labels)), labels, rotation=15)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("Loss difference (bps / month); positive = worse")
            ax.grid(axis="y", alpha=0.18)
        statuses = set(pairs.calibration_status.dropna())
        fig.suptitle(
            "Comparison-specific samples; "
            + (
                "uncalibrated conditional intervals"
                if any("uncalibrated" in x for x in statuses)
                else "see saved calibration scope"
            ),
            fontsize=10,
        )
        save(fig, "pricing_comparisons")
    transfer = read("transfer_comparison")
    if len(transfer):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for target, group in transfer.groupby("target", sort=True):
            order = {"U_O": 0, "U_R": 1, "C_R": 2}
            group = group.assign(order=group.source.map(order)).sort_values("order")
            for ax, key, upper, title in zip(
                axes,
                ["sensitivity_loss", "functional_relative_rms"],
                ["sensitivity_upper", "functional_upper"],
                ["Sensitivity omission", "Finite-function error"],
                strict=True,
            ):
                ax.plot(group.order, group[key], marker="o", label=str(target))
                for _, row in group.iterrows():
                    if pd.notna(row.get(upper)):
                        ax.plot(
                            [row.order, row.order], [row[key], row[upper]], color="#707070", lw=0.8
                        )
                ax.set_xticks([0, 1, 2], ["Historical US", "Recent US", "Recent CN"])
                ax.set_ylabel("Relative loss")
                ax.set_title(title)
                ax.grid(alpha=0.18)
        axes[-1].legend(frameon=False, title="Target")
        fig.suptitle("Same k and target calendar; conditional, uncalibrated bounds", fontsize=10)
        save(fig, "transfer_matrix")
    else:
        transfer_curve = read("transfer_curve")
        if len(transfer_curve) and {
            "k",
            "sensitivity_loss",
            "functional_relative_rms",
        }.issubset(transfer_curve.columns):
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
            for route, group in transfer_curve.groupby("route", sort=True):
                group = group.sort_values("k")
                axes[0].plot(group.k, group.sensitivity_loss, label=str(route))
                axes[1].plot(group.k, group.functional_relative_rms, label=str(route))
            for ax, title in zip(
                axes,
                ["Sensitivity omission", "Finite-function error"],
                strict=True,
            ):
                ax.axhline(0.10, color="#777777", lw=0.8, ls=":")
                ax.set(xlabel="Source dimension k", ylabel="Relative loss", title=title)
                ax.grid(alpha=0.18)
            axes[-1].legend(frameon=False, title="Route")
            fig.suptitle("Common-coordinate source projection evaluated in China", fontsize=10)
            save(fig, "transfer_matrix")

    if len(curves):
        stress = curves[curves.route.astype(str).isin(["P", "P49", "P-49"])]
        if len(stress):
            fig, ax = plt.subplots(figsize=(7.2, 4.0))
            for route, group in stress.groupby("route", sort=True):
                group = group.sort_values("k")
                ax.plot(group.k, group.sensitivity_loss, label=f"{route}: sensitivity")
                ax.plot(
                    group.k,
                    group.functional_rms_relative,
                    ls="--",
                    label=f"{route}: finite function",
                )
            ax.axhline(0.10, color="#777777", lw=0.8, ls=":")
            ax.set(xlabel="Dimension k", ylabel="Relative loss")
            ax.grid(alpha=0.18)
            ax.legend(frameon=False, fontsize=8)
            save(fig, "granularity_stress")

    h3 = read("h3_fullnews_audit")
    if len(h3):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        panel = h3.dropna(subset=["delta_op_all_bps_month"]).sort_values("route")
        x = np.arange(len(panel))
        ax.scatter(x, panel.delta_op_all_bps_month, color="#23586B", zorder=3)
        if {
            "lower_one_sided_bps_month",
            "upper_one_sided_bps_month",
        }.issubset(panel.columns):
            for j, (_, row) in enumerate(panel.iterrows()):
                if pd.notna(row.lower_one_sided_bps_month) and pd.notna(
                    row.upper_one_sided_bps_month
                ):
                    ax.plot(
                        [j, j],
                        [row.lower_one_sided_bps_month, row.upper_one_sided_bps_month],
                        color="#23586B",
                    )
        margins = panel.margin_bps_month.dropna().unique()
        if len(margins) == 1:
            ax.axhline(margins[0], color="#B86B40", ls="--", lw=0.9)
        ax.axhline(0, color="#777777", lw=0.7)
        ax.set_xticks(x, panel.route.astype(str), rotation=15)
        ax.set_ylabel("OP minus complete-news loss (bps / month)")
        ax.grid(axis="y", alpha=0.18)
        save(fig, "h3_omission")


def _manuscript_assets(root):
    """Create manuscript-ready assets from the canonical CSV export."""
    tables = root / "tables"
    figures = root / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    def read(name):
        """Read the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param name: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        try:
            return pd.read_csv(root / f"{name}.csv")
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def escape(value):
        """Implement the `escape` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param value: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        text = "--" if pd.isna(value) else str(value)
        for old, new in (
            ("\\", r"\textbackslash{}"),
            ("&", r"\&"),
            ("%", r"\%"),
            ("$", r"\$"),
            ("#", r"\#"),
            ("_", r"\_"),
            ("{", r"\{"),
            ("}", r"\}"),
        ):
            text = text.replace(old, new)
        return text

    def latex(name, frame, caption, label):
        """Implement the `latex` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param name: Input argument used by this operation.
        :param frame: Input argument used by this operation.
        :param caption: Input argument used by this operation.
        :param label: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        if frame.empty:
            frame = pd.DataFrame({"status": ["No eligible canonical rows"]})
        columns = [str(column) for column in frame.columns]
        header = " & ".join(escape(column) for column in columns) + r" \\"
        rows = [
            " & ".join(escape(value) for value in row) + r" \\"
            for row in frame.itertuples(index=False, name=None)
        ]
        body = (
            "\\begin{tabular}{" + "l" * len(columns) + "}\n\\toprule\n"
            + header
            + "\n\\midrule\n"
            + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n"
        )
        text = (
            "\\begin{table}[!htbp]\n\\centering\n\\small\n"
            + body
            + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n"
        )
        (tables / f"{name}.tex").write_text(text, encoding="utf-8")

    dimension = read("branch_dimension_manifest")
    dimension_columns = [
        column
        for column in (
            "route",
            "n_industries",
            "n_parameters",
            "n_valid_gradient_columns",
            "numerical_rank",
            "execution_limit",
            "truncated_by",
        )
        if column in dimension
    ]
    latex(
        "table1_data",
        dimension[dimension_columns] if dimension_columns else pd.DataFrame(),
        "Registered routes, effective gradient support, and dimension limits.",
        "tab:data",
    )

    pairs = read("paired_losses")
    if len(pairs) and "endpoint" in pairs:
        pairs = pairs[pairs.endpoint == "pricing"]
    pair_columns = [
        column
        for column in (
            "route",
            "comparison_id",
            "n_months",
            "n_assets",
            "delta_bps_month",
            "ci_lower_bps_month",
            "ci_upper_bps_month",
            "calibration_status",
        )
        if column in pairs
    ]
    latex(
        "table4_pricing",
        pairs[pair_columns] if pair_columns else pd.DataFrame(),
        "Comparison-specific pricing-loss differences and uncertainty.",
        "tab:pricing",
    )

    curves = read("dimension_curves")
    if len(curves) and "dimension_role" in curves:
        curves = curves[curves.dimension_role != "candidate"]
    curve_columns = [
        column
        for column in (
            "route",
            "k",
            "dimension_role",
            "sensitivity_upper_conditional",
            "functional_rms_relative",
            "passes_provisional_validation",
        )
        if column in curves
    ]
    latex(
        "table5_riskprices",
        curves[curve_columns] if curve_columns else pd.DataFrame(),
        "Registered representation decisions and validation criteria.",
        "tab:riskprices",
    )

    h3 = read("h3_fullnews_audit")
    h3_columns = [
        column
        for column in (
            "route",
            "n_months",
            "n_assets",
            "delta_op_all_bps_month",
            "margin_bps_month",
            "pricing_component_status",
            "complement_equivalence_status",
            "conditional_joint_decision",
            "full_H3_status",
        )
        if column in h3
    ]
    latex(
        "table6_omission",
        h3[h3_columns] if h3_columns else pd.DataFrame(),
        "Complete-news noninferiority and frozen-complement audit.",
        "tab:omission",
    )

    aliases = {
        "dimension_budgets": "figure1_spectra_transfer",
        "granularity_stress": "figure2_stability",
        "pricing_comparisons": "figure4_risk_prices",
        "h3_omission": "figure5_pricing_omission",
        "transfer_matrix": "figure6_mechanisms_horizons",
    }
    for source, destination in aliases.items():
        for suffix in (".pdf", ".png"):
            path = root / f"{source}{suffix}"
            if path.is_file():
                shutil.copy2(path, figures / f"{destination}{suffix}")

    (root / "generated_results.tex").write_text(
        """% Generated by pricing-interactions canonical export; do not edit by hand.
\\subsection{Registered representation evidence}
Table~\\ref{tab:riskprices} reports the selected dimension or diagnostic fallback for every
registered route together with the two held-out representation criteria.  A fallback is not
relabelled as a successful selection.  Figure~\\ref{fig:spectra} displays the complete
dimension paths, and Figure~\\ref{fig:stability} compares the registered aggregation routes.
\\papertable{table5_riskprices}
\\paperfigure{figure1_spectra_transfer}{Held-out representation losses over the complete legally
available dimension grid.  The saved route manifest determines the executed upper limit.}
{fig:spectra}{Registered dimension curves.}
\\paperfigure{figure2_stability}{Granularity comparison using the same registered criteria and
chronological evaluation rule.}{fig:stability}{Registered granularity comparison.}

\\subsection{Comparison-specific pricing evidence}
Table~\\ref{tab:pricing} and Figure~\\ref{fig:riskprices} use the intersection of legal dates and
assets for each declared pair.  Prediction loss and Euler/SDF restrictions remain separate
endpoints.  Interval and decision labels retain their recorded calibration scope.
\\papertable{table4_pricing}
\\paperfigure{figure4_risk_prices}{Pricing-loss differences on each comparison's exclusive common
sample.  Positive values indicate larger loss for the first named model.}
{fig:riskprices}{Registered paired pricing comparisons.}

\\subsection{Omission and joint H3 audit}
The complete-news noninferiority component and frozen-complement equivalence component are
reported separately and combined only under their registered joint decision rule.  An unavailable
or uncalibrated component cannot be converted into a pass.
\\papertable{table6_omission}
\\paperfigure{figure5_pricing_omission}{Complete-news pricing comparison and its registered
tolerance, with the calibration status preserved in the accompanying audit table.}
{fig:omission}{Registered H3 omission audit.}
""",
        encoding="utf-8",
    )
