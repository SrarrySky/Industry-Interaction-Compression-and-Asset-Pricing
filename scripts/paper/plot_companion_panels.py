"""Plot the paired complement and horizon diagnostics from saved evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plot_paper_figures import BLUE, LIGHT, NAVY, TEAL, canvas, save, style


def plot_complement_panels(evidence, run_root, output):
    intervals = {}
    for route in ("P", "S", "P49", "China"):
        path = run_root / "supplement" / route / "complement_maxstat.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] != "available_conditional_uncalibrated":
            raise ValueError(f"{route}: full complement intervals are required")
        if len(record["directions"]) != 5:
            raise ValueError(f"{route}: expected five directions")
        intervals[route] = record

    main = pd.read_csv(evidence / "complement.csv")
    separated = intervals["S"]
    names = [
        f"{'P-49*' if row.route == 'P49' else 'P'} {row.available_index}"
        for row in main.itertuples()
    ] + [f"S {index}" for index in range(1, 6)]
    point = np.r_[main["alpha_bps"], 1e4 * np.asarray(separated["estimate"])]
    lower = np.r_[main["lower_bps"], 1e4 * np.asarray(separated["simultaneous_lower"])]
    upper = np.r_[main["upper_bps"], 1e4 * np.asarray(separated["simultaneous_upper"])]
    positions = np.arange(len(names))[::-1]
    fig, ax = canvas()
    ax.grid(False, axis="y")
    ax.grid(axis="x", alpha=.5)
    ax.axvspan(-10, 10, color=LIGHT)
    ax.axvline(0, color=NAVY, ls=":", lw=1)
    ax.errorbar(point, positions, xerr=[point - lower, upper - point],
                fmt="o", markersize=4, capsize=3, color=BLUE)
    ax.set(yticks=positions, yticklabels=names, ylim=(-.6, len(names) - .4),
           xlabel="Monthly complement alpha (bps)")
    save(fig, output / "complement_intervals")

    names, outer_endpoints = [], []
    for route, record in intervals.items():
        endpoints = np.r_[record["simultaneous_lower"], record["simultaneous_upper"]]
        label = "P-49*" if route == "P49" else route
        names.append(f"{label} ({record['n_months']} mo.)")
        outer_endpoints.append(1e4 * np.max(np.abs(endpoints)))
    positions = np.arange(len(names))[::-1]
    fig, ax = canvas()
    ax.grid(False, axis="y")
    ax.grid(axis="x", alpha=.5)
    ax.axvspan(0, 10, color=LIGHT)
    ax.axvline(10, color=NAVY, ls=":", lw=1.2)
    ax.barh(positions, outer_endpoints, color=TEAL, height=.35)
    for y, endpoint in zip(positions, outer_endpoints):
        ax.annotate(f"{endpoint:.1f}", (endpoint, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    x_max = 100 * np.ceil(1.10 * max(outer_endpoints) / 100)
    ax.set(yticks=positions, yticklabels=names,
           xlim=(0, x_max), ylim=(-.6, len(names) - .4),
           xlabel="Largest absolute alpha bound (bps)")
    save(fig, output / "complement_joint_extent")


def plot_projected_horizon(evidence, output):
    diagnostics = pd.read_csv(evidence / "mechanics.csv")
    fig, ax = canvas()
    for route, color, marker in (("P", BLUE, "o"), ("P-49", TEAL, "s")):
        rows = diagnostics.loc[diagnostics["branch"].eq(route)].sort_values("horizon")
        share = 100 * rows["rho_perp_H"]
        ax.plot(rows["horizon"], share, color=color, marker=marker,
                linewidth=1.5, markersize=4.5, label=route)
        ax.annotate(f"{share.iloc[1]:.2f}%", (22, share.iloc[1]), xytext=(7, 8),
                    textcoords="offset points", fontsize=8, color=color)
    ax.set(xscale="log", xlabel="Propagation horizon (days)",
           ylabel="Outside one-step space (%)", ylim=(-.25, 7.6))
    ax.set_xticks([1, 22, 66, 252], labels=["1", "22", "66", "252"])
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, output / "mechanism_horizon_projection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    style()
    plot_complement_panels(args.evidence, args.run_root, args.output)
    plot_projected_horizon(args.evidence, args.output)


if __name__ == "__main__":
    main()
