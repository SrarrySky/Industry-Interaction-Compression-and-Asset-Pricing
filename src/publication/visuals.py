"""Publication figures from saved evidence; missing evidence remains visibly blank.

All inputs are records, never simulated inside the plotting layer.  The canonical
schema is documented in "docs/outputs.md".  PDF and SVG preserve vector
text/lines; PNG is a 300 dpi convenience preview.  No figure can establish a claim
that is absent from the input metadata.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ..core.runtime import output_lock, write_json

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222"]
STYLES = ["-", "--", "-.", ":"]
FIGURE_NAMES = {
    1: "figure1_spectra_transfer",
    2: "figure2_stability",
    4: "figure4_risk_prices",
    5: "figure5_pricing_omission",
    6: "figure6_mechanisms_horizons",
}


def _style() -> None:
    """Implement the `_style` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :return: Result produced by this operation.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.6,
            "lines.markersize": 4,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    )


def _records(payload: Mapping[str, Any], key: str) -> pd.DataFrame:
    """Implement the `_records` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param payload: Input argument used by this operation.
    :param key: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    value = payload.get(key, [])
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, Mapping):
        return pd.DataFrame(value)
    return pd.DataFrame(value)


def normalize_visual_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt saved pipeline names without generating new evidence or intervals."""
    result = dict(payload)
    for old, new in (("lambda", "risk_prices"), ("risk_price", "risk_prices")):
        if new not in result and old in result:
            result[new] = result[old]
    for key in (
        "spectra",
        "retention",
        "stability",
        "simulations",
        "asset_pricing",
        "risk_prices",
        "pricing",
        "complement",
        "mechanisms",
        "horizons",
    ):
        if key not in result:
            continue
        frame = _records(result, key)
        aliases = {"split": "period", "component": "rank", "asset_family": "family"}
        if key == "stability":
            aliases.update({"time": "period", "date": "period"})
        frame = frame.rename(
            columns={old: new for old, new in aliases.items() if old in frame and new not in frame}
        )
        if key == "spectra" and "share" not in frame and "eigenvalue" in frame:
            frame["eigenvalue"] = pd.to_numeric(frame["eigenvalue"], errors="coerce")
            group_fields = [v for v in ("object", "period", "method") if v in frame]
            totals = (
                frame.groupby(group_fields)["eigenvalue"].transform("sum")
                if group_fields
                else frame["eigenvalue"].sum()
            )
            frame["share"] = frame["eigenvalue"] / totals
        if key == "stability" and "metric" not in frame:
            metrics = [v for v in ("loss", "functional_loss", "angle", "eigengap") if v in frame]
            if metrics:
                identifiers = [
                    v for v in frame.columns if v not in metrics and v not in ("lower", "upper")
                ]
                frame = frame.melt(
                    id_vars=identifiers, value_vars=metrics, var_name="metric", value_name="value"
                )
                frame["metric"] = frame["metric"].replace({"loss": "functional_loss"})
        if key == "mechanisms" and "horizon" in frame and "mechanism" not in frame:
            result["horizons"] = frame.to_dict(orient="records")
            frame = pd.DataFrame()
        if key == "pricing" and "metric" not in frame and "model" in frame:
            # A baseline is an explicit protocol choice, never the best model
            # selected from its observed losses. Absolute losses alone do not
            # identify a paired incremental comparison.
            baseline = result.get("metadata", {}).get("pricing_baseline")
            base_rows = (
                frame.loc[frame["model"] == baseline] if baseline is not None else pd.DataFrame()
            )
            if len(base_rows) == 1:
                rows = []
                for field, metric in (
                    ("pricing_rmse_bps", "pricing_rmse_increment"),
                    ("euler_distance", "euler_increment"),
                ):
                    if field in frame:
                        base = float(base_rows.iloc[0][field])
                        for _, row in frame.iterrows():
                            rows.append(
                                {
                                    "metric": metric,
                                    "model": row["model"],
                                    "estimate": base - float(row[field]),
                                }
                            )
                frame = pd.DataFrame(rows)
        result[key] = frame.to_dict(orient="records")
    return result


def _blank(ax: Any, title: str, requirement: str) -> None:
    """Implement the `_blank` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param ax: Input argument used by this operation.
    :param title: Input argument used by this operation.
    :param requirement: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#F7F9FB")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(
        0.5,
        0.59,
        "RESULT PENDING",
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="#687887",
        fontsize=11,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.39,
        requirement,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="#687887",
        fontsize=8,
        wrap=True,
    )


def _series(
    ax: Any,
    df: pd.DataFrame,
    x: str,
    y: str,
    groups: Sequence[str],
    xlabel: str,
    ylabel: str,
    title: str,
    percent: bool = False,
) -> bool:
    """Implement the `_series` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param ax: Input argument used by this operation.
    :param df: Input argument used by this operation.
    :param x: Input argument used by this operation.
    :param y: Input argument used by this operation.
    :param groups: Input argument used by this operation.
    :param xlabel: Input argument used by this operation.
    :param ylabel: Input argument used by this operation.
    :param title: Input argument used by this operation.
    :param percent: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if df.empty or not {x, y}.issubset(df.columns):
        _blank(ax, title, f"Saved {x}, {y} and protocol metadata required")
        return False
    df = df.copy()
    for field in (y, "lower", "upper"):
        if field in df:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    grouping = [g for g in groups if g in df.columns]
    items = (
        list(df.groupby(grouping, sort=False, dropna=False))
        if grouping
        else [("Saved evidence", df)]
    )
    plotted = 0
    for index, (name, frame) in enumerate(items):
        frame = frame.sort_values(x)
        frame = frame[np.isfinite(frame[y])]
        if pd.api.types.is_numeric_dtype(frame[x]):
            frame = frame[np.isfinite(frame[x])]
        if frame.empty:
            continue
        xs = frame[x].to_numpy()
        ys = frame[y].to_numpy(dtype=float)
        label = " / ".join(map(str, name)) if isinstance(name, tuple) else str(name)
        color = PALETTE[index % len(PALETTE)]
        ax.plot(xs, ys, color=color, linestyle=STYLES[index % len(STYLES)], marker="o", label=label)
        if {"lower", "upper"}.issubset(frame.columns):
            lo, hi = frame["lower"].to_numpy(dtype=float), frame["upper"].to_numpy(dtype=float)
            if np.any(np.isfinite(lo) & np.isfinite(hi)):
                ax.fill_between(xs, lo, hi, color=color, alpha=0.13, linewidth=0)
        plotted += 1
    if not plotted:
        _blank(ax, title, "No finite estimates saved; inspect failures")
        return False
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    if pd.api.types.is_numeric_dtype(df[x]):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if plotted > 1:
        ax.legend(loc="best")
    return True


def _forest(
    ax: Any,
    df: pd.DataFrame,
    estimate: str,
    label: str,
    xlabel: str,
    title: str,
    tolerance: float | None = None,
) -> bool:
    """Implement the `_forest` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param ax: Input argument used by this operation.
    :param df: Input argument used by this operation.
    :param estimate: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :param xlabel: Input argument used by this operation.
    :param title: Input argument used by this operation.
    :param tolerance: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if df.empty or not {estimate, label}.issubset(df.columns):
        _blank(ax, title, "Saved estimates and uncertainty intervals required")
        return False
    frame = df.copy()
    frame[estimate] = pd.to_numeric(frame[estimate], errors="coerce")
    frame = frame[np.isfinite(frame[estimate])]
    if frame.empty:
        _blank(ax, title, "No finite estimates saved; inspect failures")
        return False
    positions = np.arange(len(frame))
    if tolerance is not None:
        ax.axvspan(-tolerance, tolerance, color=PALETTE[2], alpha=0.10)
    ax.axvline(0, color="#555555", linewidth=0.8)
    for j, (_, row) in enumerate(frame.iterrows()):
        val = float(row[estimate])
        color = PALETTE[j % len(PALETTE)]
        lower, upper = row.get("lower", np.nan), row.get("upper", np.nan)
        if pd.notna(lower) and pd.notna(upper):
            lower, upper = float(lower), float(upper)
            if not np.isfinite([lower, upper]).all() or lower > upper:
                raise ValueError(f"Invalid interval for {row[label]}")
            # Percentile bootstrap intervals need not contain the point estimate.
            # Draw their actual endpoints; negative error-bar widths are invalid.
            ax.hlines(j, lower, upper, color=color, linewidth=1.3)
            ax.plot([lower, upper], [j, j], "|", color=color, markersize=6)
            ax.scatter(val, j, color=color, marker="o", s=22)
        else:
            ax.scatter(val, j, color=color, marker="D", s=22)
    ax.set_yticks(positions, frame[label].astype(str))
    ax.invert_yaxis()
    ax.set(
        xlabel=xlabel if tolerance is None else f"{xlabel}\nGreen band: registered ±{tolerance:g}"
    )
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    return True


def _footnote(fig: Any, payload: Mapping[str, Any]) -> None:
    """Implement the `_footnote` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param fig: Input argument used by this operation.
    :param payload: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    meta = payload.get("metadata", {})
    kind = meta.get("evidence_kind", "unclassified saved output")
    stage = meta.get("stage", "not declared")
    claim = meta.get("claim_scope", "Evidence must be classified before submission")
    note = f"Evidence: {kind} | Stage: {stage} | {claim}"
    if not payload or all(key == "metadata" for key in payload):
        note = "DESIGN PLACEHOLDERS — NO RESULTS HAVE BEEN INSERTED"
    if str(kind).lower().startswith("synthetic"):
        note = "SYNTHETIC EXPERIMENT — NOT AN EMPIRICAL MARKET RESULT | " + note
    fig.text(0.01, 0.015, note[:220], fontsize=6.6, color="#53616D", ha="left")


def _save(fig: Any, name: str, output_dir: Path, payload: Mapping[str, Any]) -> list[Path]:
    """Implement the `_save` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param fig: Input argument used by this operation.
    :param name: Input argument used by this operation.
    :param output_dir: Input argument used by this operation.
    :param payload: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    _footnote(fig, payload)
    fig.tight_layout(rect=(0, 0.055, 1, 0.97), w_pad=2.0, h_pad=2.3)
    paths = []
    try:
        for extension in ("pdf", "svg", "png"):
            path = output_dir / f"{name}.{extension}"
            with tempfile.NamedTemporaryFile(
                dir=output_dir, prefix=f".{name}.", suffix=f".{extension}", delete=False
            ) as stream:
                temporary = Path(stream.name)
            try:
                fig.savefig(
                    temporary,
                    bbox_inches="tight",
                    metadata={"Creator": "src.publication.visuals"} if extension == "pdf" else None,
                )
                if temporary.stat().st_size == 0:
                    raise OSError(f"Renderer produced an empty {extension} file for {name}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            paths.append(path)
    finally:
        plt.close(fig)
    return paths


def render_figures(
    payload: Mapping[str, Any] | None = None, output_dir: str | Path = "artifacts/figures"
) -> list[Path]:
    """Render saved evidence with a directory lock and atomic figure writes."""
    with output_lock(output_dir):
        return _render_figures_unlocked(payload, output_dir)


def _render_figures_unlocked(
    payload: Mapping[str, Any] | None = None, output_dir: str | Path = "artifacts/figures"
) -> list[Path]:
    """Render six registered figures without creating or imputing results.

    "metadata" should identify "evidence_kind" (synthetic, public-feasibility,
    separated-assets), "stage" (Train, Validation, Final Test), and
    "claim_scope". Missing confidence bounds display points
    only; they are never silently replaced by zero-width confidence intervals.
    """
    payload = normalize_visual_payload(payload or {})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "figure_manifest.json"
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = [output_dir / item["path"] for item in saved.get("outputs", [])]
        if existing and all(path.is_file() for path in existing):
            return existing
    _style()
    emitted: list[Path] = []

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65))
    spectra = _records(payload, "spectra")
    for ax, obj, title in zip(
        axes[:2],
        ("operator", "sensitivity"),
        ("A  Overall innovation: fixed units", "B  Economic sensitivity: uncentered"),
    ):
        frame = spectra[spectra["object"] == obj] if "object" in spectra else pd.DataFrame()
        _series(
            ax,
            frame,
            "rank",
            "share",
            ["period", "method"],
            "Direction rank",
            "Eigenvalue share",
            title,
            True,
        )
    retained = _series(
        axes[2],
        _records(payload, "retention"),
        "k",
        "retention",
        ["period", "method"],
        "Retained dimension k",
        "Fixed-Train sensitivity retained",
        "C  Transfer at a common dimension",
        True,
    )
    if retained:
        axes[2].axhline(0.9, color="#555555", linestyle=":", linewidth=0.8)
        markers = payload.get("dimension_reference_markers", [])
        for marker in markers:
            try:
                value = float(marker["k"])
            except (KeyError, TypeError, ValueError):
                continue
            if value < 1:
                continue
            axes[2].axvline(value, color="#9AA7B2", linestyle=":", linewidth=0.55, alpha=0.65)
    emitted += _save(fig, FIGURE_NAMES[1], output_dir, payload)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65))
    stability = _records(payload, "stability")
    for ax, metric, label, title in zip(
        axes,
        ("functional_loss", "angle", "eigengap"),
        (
            "Finite-function relative RMS loss",
            "Largest principal angle (degrees)",
            "Eigengap (fixed sensitivity units)",
        ),
        (
            "A  Fixed versus annual update",
            "B  Geometry does not replace retention",
            "C  Identification at the boundary",
        ),
    ):
        frame = (
            stability[stability["metric"] == metric] if "metric" in stability else pd.DataFrame()
        )
        _series(
            ax,
            frame,
            "period",
            "value",
            ["method"],
            "Evaluation period",
            label,
            title,
            metric == "functional_loss",
        )
    emitted += _save(fig, FIGURE_NAMES[2], output_dir, payload)

    risk_price_count = len(_records(payload, "risk_prices"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, min(6.5, max(4.0, 0.28 * risk_price_count))))
    assets = _records(payload, "asset_pricing")
    if not assets.empty and {"beta", "mean_return_bps"}.issubset(assets):
        groups = (
            assets.groupby("family", sort=False)
            if "family" in assets
            else [("Frozen assets", assets)]
        )
        for j, (name, frame) in enumerate(groups):
            axes[0].scatter(
                frame["beta"],
                frame["mean_return_bps"],
                s=28,
                color=PALETTE[j % len(PALETTE)],
                alpha=0.8,
                label=str(name),
                edgecolor="white",
                linewidth=0.4,
            )
        beta_factor = payload.get("metadata", {}).get("asset_beta_factor")
        axes[0].set(
            xlabel=f"Mean past-window {beta_factor} beta"
            if beta_factor
            else "Past-window operator beta",
            ylabel="Held-out mean excess return (bps/month)",
        )
        axes[0].set_title("A  Frozen asset menu and exposures", loc="left", fontweight="bold")
        axes[0].legend()
    else:
        _blank(
            axes[0],
            "A  Frozen asset menu and exposures",
            "Saved beta and held-out return records required",
        )
    _forest(
        axes[1],
        _records(payload, "risk_prices"),
        "estimate",
        "factor",
        "Risk price (declared factor units/month)",
        "B  Risk-price estimates and saved intervals",
    )
    emitted += _save(fig, FIGURE_NAMES[4], output_dir, payload)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.05))
    pricing = _records(payload, "pricing")
    for ax, metric, label, title in zip(
        axes[:2],
        ("pricing_rmse_increment", "euler_increment"),
        ("Baseline − augmented loss (bps/month)", "Baseline − augmented Euler/HJ-type distance"),
        ("A  Pricing gain: paired loss differences", "B  Fixed-payoff evaluation metric"),
    ):
        frame = pricing[pricing["metric"] == metric] if "metric" in pricing else pd.DataFrame()
        _forest(ax, frame, "estimate", "model", label, title)
    tolerance = float(payload.get("metadata", {}).get("alpha_tolerance_bps", 10.0))
    _forest(
        axes[2],
        _records(payload, "complement"),
        "alpha_bps",
        "direction",
        "Risk-adjusted alpha (bps/month)",
        "C  Frozen complement: uncertainty bounds",
        tolerance,
    )
    emitted += _save(fig, FIGURE_NAMES[5], output_dir, payload)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.85))
    mechanisms = _records(payload, "mechanisms")
    _forest(
        axes[0],
        mechanisms,
        "estimate",
        "mechanism",
        "Association (declared units)",
        "A  Fundamental and bad-state associations",
    )
    horizons = _records(payload, "horizons")
    _series(
        axes[1],
        horizons,
        "horizon",
        "kappa",
        ["method"],
        "Propagation horizon (days)",
        "Gradient difference κH (not a probability)",
        "B  Multi-step content beyond H = 1",
    )
    _series(
        axes[2],
        horizons,
        "horizon",
        "pricing_increment_bps",
        ["method"],
        "Propagation horizon (days)",
        "Pricing gain (bps/month)",
        "C  Horizon sensitivity of the same protocol",
    )
    emitted += _save(fig, FIGURE_NAMES[6], output_dir, payload)

    manifest = {
        "metadata": dict(payload.get("metadata", {})),
        "schema_version": 1,
        "inputs_present": sorted(k for k, v in payload.items() if k != "metadata" and len(v)),
        "outputs": [{"path": p.name} for p in emitted],
        "missing_evidence_policy": "Visible blank panel; no numerical imputation or random curves",
    }
    write_json(output_dir / "figure_manifest.json", manifest)
    return emitted


def load_visual_payload(results_dir: str | Path) -> dict[str, Any]:
    """Load "visual_payload.json" plus canonical "<key>.csv" files.

    A CSV overrides the same named JSON record list.  Unrecognized files are
    ignored.  This narrow interface prevents automatically treating arbitrary
    numeric files as empirical evidence.
    """
    directory = Path(results_dir)
    payload_file = directory / "visual_payload.json"
    if not payload_file.exists():
        payload_file = directory / "visuals_payload.json"
    payload: dict[str, Any] = (
        json.loads(payload_file.read_text(encoding="utf-8")) if payload_file.exists() else {}
    )
    if not isinstance(payload, dict):
        raise ValueError("visual_payload.json must contain an object")
    metadata = directory / "visual_metadata.json"
    if metadata.exists():
        payload["metadata"] = json.loads(metadata.read_text(encoding="utf-8"))
    for key in (
        "spectra",
        "retention",
        "stability",
        "simulations",
        "asset_pricing",
        "risk_prices",
        "pricing",
        "complement",
        "mechanisms",
        "horizons",
    ):
        path = directory / f"{key}.csv"
        if path.exists():
            payload[key] = pd.read_csv(path).to_dict(orient="records")
    return normalize_visual_payload(payload)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Saved canonical JSON/CSV inputs; omitted emits blank design panels",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/figures"))
    args = parser.parse_args(argv)
    payload = load_visual_payload(args.results_dir) if args.results_dir else None
    paths = render_figures(payload, args.output_dir)
    print(
        json.dumps(
            {"figures": len(FIGURE_NAMES), "files": len(paths), "output_dir": str(args.output_dir)}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
