"""Export independent paper panels for horizon, transfer, and omission evidence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from plot_paper_figures import BLUE, LIGHT, NAVY, TEAL, canvas, save, style


def plot_horizons(evidence, output):
    diagnostics = pd.read_csv(evidence / "mechanics.csv")
    fig, ax = canvas()
    route_styles = [
        ("P", BLUE, "o"),
        ("S", NAVY, "^"),
        ("P-49", "#547F95", "s"),
        ("China", TEAL, "D"),
    ]
    for route, color, marker in route_styles:
        rows = diagnostics[diagnostics["branch"].eq(route)].sort_values("horizon")
        ax.plot(rows["horizon"], rows["kappa_H"], color=color, marker=marker,
                linewidth=1.5, markersize=4.5, label=route)
    ax.set(xscale="log", xlabel="Propagation horizon (days)",
           ylabel=r"Relative gradient difference $\kappa_H$",
           ylim=(-0.015, 0.43))
    ax.set_xticks([1, 22, 66, 252], labels=["1", "22", "66", "252"])
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    save(fig, output / "mechanism_horizons")


def plot_transfer(route, run_root, output):
    path = run_root / "transfer" / f"{route}_to_China" / "transfer_curve.csv"
    records = pd.read_csv(path)
    common = records[records["branch"].eq("common_function")].sort_values("k")
    source = common[common["is_us_decision_k"]]
    if len(source) != 1:
        raise ValueError(f"{route}: expected a single source-selected dimension")
    fig, ax = canvas()
    floor = 0.01
    ax.axhspan(floor, 10, color=LIGHT, alpha=0.45)
    ax.axhline(10, color=NAVY, linestyle=":", linewidth=1)
    for column, color, pattern, label in [
        ("sensitivity_upper", BLUE, "-", "Sensitivity upper bound"),
        ("functional_upper", TEAL, "--", "Finite-change upper bound"),
    ]:
        percent = 100 * common[column]
        ax.plot(common["k"], percent.where(percent >= floor),
                color=color, linestyle=pattern, linewidth=1.6, label=label)
        selected_value = float(100 * source[column].iloc[0])
        if selected_value >= floor:
            ax.scatter(source["k"], [selected_value], color=color,
                       zorder=4, s=25, edgecolor="white", linewidth=0.5)
    source_k = int(source["k"].iloc[0])
    ax.axvline(source_k, color=NAVY, linestyle="-.", linewidth=1)
    ax.text(0.98, 0.97, f"Source selection: k = {source_k}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    ax.set(xlabel="Retained dimension k", ylabel="Target loss bound (%)",
           yscale="log", xlim=(1, common["k"].max()), ylim=(floor, 320))
    ax.legend(loc="upper right", bbox_to_anchor=(1, .86), fontsize=7)
    save(fig, output / f"mechanism_transfer_{route}")


def plot_complement(evidence, output):
    rows = pd.read_csv(evidence / "complement.csv")
    labels = ["P" if item == "P" else "P-49*" for item in rows["route"]]
    names = [f"{route}, direction {index}" for route, index in
             zip(labels, rows["available_index"])]
    points = rows["alpha_bps"].to_numpy()
    bounds = np.vstack((points - rows["lower_bps"], rows["upper_bps"] - points))
    positions = np.arange(len(rows))[::-1]
    fig, ax = canvas()
    ax.grid(False, axis="y")
    ax.grid(axis="x", alpha=.5)
    ax.axvspan(-10, 10, color=LIGHT, label="Equivalence band")
    ax.axvline(0, color=NAVY, linestyle=":", linewidth=1)
    ax.errorbar(points, positions, xerr=bounds, fmt="o", markersize=5,
                capsize=3, color=BLUE, ecolor=BLUE)
    ax.set(yticks=positions, yticklabels=names, ylim=(-0.45, len(rows) - 0.35),
           xlabel="Monthly complement alpha (bps)")
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, output / "pricing_complement_alphas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    style()
    plot_horizons(args.evidence, args.output)
    for source in ("P", "S"):
        plot_transfer(source, args.run_root, args.output)
    plot_complement(args.evidence, args.output)


if __name__ == "__main__":
    main()
