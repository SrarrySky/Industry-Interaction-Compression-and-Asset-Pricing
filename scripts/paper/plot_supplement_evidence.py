"""Plot the saved supplementary S omission bounds and complement alphas."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plot_paper_figures import BLUE, LIGHT, NAVY, TEAL, canvas, save, style


def main():
    style()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior, output = args.evidence, args.output
    supplement = args.run_root / "supplement/S"
    manifest = json.loads((supplement / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["phase"] != "validation":
        raise ValueError("Completed S supplementary Validation artifacts are required.")

    omission = pd.read_csv(prior / "omission.csv").set_index("route")
    audit = pd.read_csv(supplement / "pricing_audit/paired_losses.csv")
    pair = audit.loc[audit["comparison_id"].eq("h3_fullnews_pricing")].iloc[0]
    if pair["block_length"] != 2 or "gapped_sequence" not in pair["interval_method"]:
        raise ValueError("Unexpected S omission resampling specification.")
    omission.loc["S", ["delta_op_all_bps_month", "lower_one_sided_bps_month",
                       "upper_one_sided_bps_month"]] = [
        pair["delta"], pair["lower_one_sided"], pair["upper_one_sided"]
    ]
    fig, ax = canvas()
    ax.axvspan(-145, 0, color=LIGHT, alpha=.45)
    ax.axvline(0, color=NAVY, lw=.8)
    ax.axvline(5, color=TEAL, lw=1.3, ls="--", label="Omission margin: +5 bps")
    for i, route in enumerate(("P", "S", "P49", "China")):
        row = omission.loc[route]
        point = row.delta_op_all_bps_month
        lo, hi = row.lower_one_sided_bps_month, row.upper_one_sided_bps_month
        ax.plot([lo, hi], [i, i], color=BLUE, lw=2)
        ax.scatter([lo, hi], [i, i], marker="|", color=BLUE, s=65)
        ax.scatter(point, i, marker="D" if route == "P49" else "o", color=TEAL,
                   s=45, edgecolor="white", zorder=4)
        ax.annotate(f"{point:+.2f}; U={hi:.2f}", (point, i), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=7)
    ax.set(yticks=range(4), yticklabels=["P", "S (supp.)", "P-49*", "China"],
           ylim=(3.55, -.6), xlim=(-145, 95),
           xlabel="Retained minus complete-news loss (bps/month)")
    ax.grid(False, axis="y")
    ax.grid(axis="x", alpha=.5)
    ax.legend(loc="lower left", fontsize=7)
    save(fig, output / "pricing_omission_bounds")

    complement = pd.read_csv(prior / "complement.csv")
    names = [
        f"{'P-49*' if row.route == 'P49' else 'P'}, direction {row.available_index}"
        for row in complement.itertuples()
    ]
    extra = json.loads((supplement / "complement_maxstat.json").read_text(encoding="utf-8"))
    names.extend(f"S (supp.), {direction}" for direction in extra["directions"])
    points = np.r_[complement["alpha_bps"], 1e4 * np.asarray(extra["estimate"])]
    lower = np.r_[complement["lower_bps"], 1e4 * np.asarray(extra["simultaneous_lower"])]
    upper = np.r_[complement["upper_bps"], 1e4 * np.asarray(extra["simultaneous_upper"])]
    positions = np.arange(len(names))[::-1]
    fig, ax = canvas()
    fig.set_size_inches(6.7, 3.7)
    ax.grid(False, axis="y")
    ax.grid(axis="x", alpha=.5)
    ax.axvspan(-10, 10, color=LIGHT, label="Equivalence band")
    ax.axvline(0, color=NAVY, ls=":", lw=1)
    ax.errorbar(points, positions, xerr=[points - lower, upper - points],
                fmt="o", markersize=5, capsize=3, color=BLUE)
    ax.set(yticks=positions, yticklabels=names, ylim=(-.6, len(names) - .4),
           xlabel="Monthly complement alpha (bps)")
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, output / "pricing_complement_alphas")


if __name__ == "__main__":
    main()
