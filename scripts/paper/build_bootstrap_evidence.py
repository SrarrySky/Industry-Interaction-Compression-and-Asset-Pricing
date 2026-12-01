"""Freeze the available Validation bootstrap checkpoints for the manuscript."""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from plot_paper_figures import BLUE, LIGHT, NAVY, canvas, emphasize_text, style

ROUTES = ("P", "S", "P49", "China")
REGISTERED_DRAWS = 500
OMISSION_MARGIN = 5.0
CHECKPOINT_NAME = re.compile(r"bootstrap_(\d{5})\.json")
# Zero-based addresses of completed P-49 draws included in the paper.
PAPER_P49_DRAWS = set(range(25, 30)) | set(range(201, 232)) | set(range(250, 460))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract_route(source, route, *, paper_sample=False):
    root = source / route
    manifest = read_json(root / "checkpoints/bootstrap_manifest.json")
    context = read_json(root / "public_bootstrap_context.json")
    model = read_json(root / "bootstrap_model.json")
    original = read_json(root / "original_pipeline/summary.json")
    if context != manifest["registered_context"] or context["seed"] != manifest["protocol"]["seed"]:
        raise ValueError(f"{route}: checkpoint manifest does not match the registered inputs")
    if original["branch"] != ("P-49" if route == "P49" else route):
        raise ValueError(f"{route}: original fit is for a different route")
    if model["final_test_months_used"] != 0:
        raise ValueError(f"{route}: sampler accessed Final Test")

    completed = {}
    failed = {}
    stages = set(manifest["required_stages"])
    for path in sorted((root / "checkpoints").glob("bootstrap_*.json")):
        name = CHECKPOINT_NAME.fullmatch(path.name)
        if name is None:
            continue
        replica = int(name[1])
        if paper_sample and route == "P49" and replica not in PAPER_P49_DRAWS:
            continue
        payload = path.read_bytes()
        record = json.loads(payload.decode("utf-8-sig"))
        if record["replicate"] != replica or not 0 <= replica < REGISTERED_DRAWS:
            raise ValueError(f"{path}: invalid replicate identity")
        if record["status"] == "failed":
            failed[replica] = record["error"]
            continue
        if record["status"] != "ok":
            raise ValueError(f"{path}: unrecognized checkpoint status")
        randomness = record["randomness"]
        if randomness["seed"] != context["seed"] or randomness["replicate"] != replica:
            raise ValueError(f"{path}: unexpected random stream")
        result = record["result"]
        if result["phase"] != "validation" or result["test_months_accessed"] != 0:
            raise ValueError(f"{path}: unexpected evaluation scope")
        if not stages.issubset(result["reestimated_stages"]):
            raise ValueError(f"{path}: missing registered estimation stages")
        if result["selected_k"] is None and result["dimension_decision"] != "nearest_candidate_fallback":
            raise ValueError(f"{path}: unexpected decision without a passing dimension")
        completed[replica] = result
    if not completed:
        raise ValueError(f"{route}: no completed checkpoints")
    if paper_sample:
        required = PAPER_P49_DRAWS if route == "P49" else set(range(REGISTERED_DRAWS))
        if missing := required.difference(completed):
            raise ValueError(f"{route}: paper sample is missing completed draws {sorted(missing)}")

    summary = {
        "registered_draws": REGISTERED_DRAWS,
        "paper_sample": paper_sample,
        "completed_ids": list(completed),
        "failed_records": failed,
        "unrecorded_count": REGISTERED_DRAWS - len(completed) - len(failed),
        "sampler": {key: model[key] for key in (
            "daily_operator_model", "daily_ridge", "block_length", "final_test_months_used"
        )},
        "original": {key: original[key] for key in (
            "selected_k", "fallback_k", "ridge", "effective_train_months"
        )},
        "search_limit": original["candidate_grid"]["execution_limit"],
    }
    return summary, list(completed.values())


def comparison(records, stem, margin):
    defined = [row for row in records if row[stem + "delta_bps_month"] is not None]
    values = np.array([row[stem + "delta_bps_month"] for row in defined], dtype=float)
    uppers = np.array([row[stem + "upper_one_sided_bps_month"] for row in defined
                       if row[stem + "upper_one_sided_bps_month"] is not None], dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(uppers).all():
        raise ValueError(f"{stem}: nonfinite comparison metric")
    months = sorted({row[stem + "n_months"] for row in defined})
    return {
        "n": len(values),
        "months": months,
        "quantiles": np.quantile(values, [.025, .5, .975]).tolist() if values.size else [],
        "negative": int(np.count_nonzero(values < 0)),
        "at_most_margin": int(np.count_nonzero(values <= margin)),
        "upper_available": len(uppers),
        "upper_at_most_margin": int(np.count_nonzero(uppers <= margin)),
    }


def summarize(route, summary, results):
    passing = [row for row in results if row["selected_k"] is not None]
    fallback = [row for row in results if row["selected_k"] is None]
    selected = np.array([row["selected_k"] for row in passing], dtype=int)
    if not selected.size or np.min(selected) < 1 or np.max(selected) > summary["search_limit"]:
        raise ValueError(f"{route}: invalid selected dimensions")
    base = "CN4" if route == "China" else "FF5_MOM"
    bench_stem = f"op_vs_base_pricing__{base}_OP__vs__{base}__"
    complete_stem = f"h3_fullnews_pricing__{base}_OP__vs__{base}_ALLNEWS__"
    benchmark = comparison(results, bench_stem, 0)
    complete_news = comparison(results, complete_stem, OMISSION_MARGIN)
    for row in results:
        samples = row["pricing_comparison_samples"]
        for name, stem in (("op_vs_base_pricing", bench_stem), ("h3_fullnews_pricing", complete_stem)):
            if row[stem + "delta_bps_month"] is not None and (
                not samples.get(name) or row[stem + "n_months"] <= 0
            ):
                raise ValueError(f"{route}: pricing comparison lacks matched support")
    completed = len(results)
    n_pass = len(passing)
    summary.update({
        "completed": completed,
        "passing": n_pass,
        "nonselection": len(fallback),
        "selected_quantiles": np.quantile(selected, [.025, .25, .5, .75, .975]).tolist(),
        "planned_pass_fraction_bounds": [
            n_pass / REGISTERED_DRAWS,
            (n_pass + REGISTERED_DRAWS - completed) / REGISTERED_DRAWS,
        ],
        "benchmark": benchmark,
        "complete_news": complete_news,
        "benchmark_given_selection": comparison(passing, bench_stem, 0),
        "benchmark_given_fallback": comparison(fallback, bench_stem, 0),
        "complete_news_given_selection": comparison(passing, complete_stem, OMISSION_MARGIN),
        "complement_equivalence_pass": sum(row["complement_equivalence_pass"] is True for row in results),
    })
    if completed == REGISTERED_DRAWS and benchmark["n"] == completed:
        frequency = benchmark["negative"] / completed
        benchmark["rate_mcse"] = float(np.sqrt(frequency * (1 - frequency) / completed))
    return selected


def plot_selection(path, summary, selected):
    fig, ax = canvas()
    support, freq = np.unique(selected, return_counts=True)
    cumulative = freq.cumsum() * 100 / summary["completed"]
    x = np.r_[0, support, summary["search_limit"]]
    y = np.r_[0, cumulative, cumulative[-1]]
    ax.step(x, y, where="post", color=BLUE, lw=1.8)
    ax.fill_between(x, 0, y, step="post", color=LIGHT, alpha=.45)
    original_k = summary["original"]["selected_k"]
    if original_k is not None:
        ax.axvline(original_k, color=NAVY, linestyle="--", lw=1.2)
    ax.set(xlim=(0, summary["search_limit"]), ylim=(0, 107), yticks=[0, 25, 50, 75, 100],
           xlabel="Dimension threshold", ylabel="Completed repetitions (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    emphasize_text(fig)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def table(caption, label, columns, heading, rows, note):
    return "\n".join([
        r"\begin{table}[!htb]\centering",
        rf"\caption{{{caption}}}\label{{{label}}}",
        r"\begin{threeparttable}\small",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}\toprule",
        heading,
        r"\midrule",
        *(row + r" \\" for row in rows),
        r"\bottomrule\end{tabular*}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        rf"\item \textit{{Note.}} {note}",
        r"\end{tablenotes}\end{threeparttable}\end{table}",
        "",
    ])


def write_tables(output, summaries):
    selection_rows = []
    pricing_rows = []
    for route, summary in summaries.items():
        name = "P-49" if route == "P49" else route
        completed, passing = summary["completed"], summary["passing"]
        reference = summary["original"]["selected_k"]
        original = r"None$^{*}$" if reference is None else str(reference)
        low, q1, median, q3, high = summary["selected_quantiles"]
        selection_rows.append(
            rf"{name} & {original} & {completed} & {passing} ({100*passing/completed:.1f}\%)"
            rf" & ${median:g}$ & $[{q1:g}, {q3:g}]$ & $[{low:g}, {high:g}]$"
        )
        benchmark, complete_news = summary["benchmark"], summary["complete_news"]
        pricing_row = [name]
        for item, count_key in ((benchmark, "negative"), (complete_news, "at_most_margin")):
            lo, med, hi = item["quantiles"]
            pricing_row.extend([f"{item['n']}", rf"${med:.2f}\,[{lo:.2f}, {hi:.2f}]$",
                                rf"{100*item[count_key]/item['n']:.1f}\%"])
        pricing_rows.append(" & ".join(pricing_row))

    p49 = summaries["P49"]
    (output / "table_bootstrap_selection.tex").write_text(table(
        "Functional selection under fitted-model resampling", "tab:bootstrap_selection", "lrrrrrr",
        r"Route & Original $k$ & Completed & Passing & Median $k$ & Middle 50\% & Central 95\% \\",
        selection_rows,
        "Original $k$ is from the saved bootstrap reference fit. Completed counts successful "
        "checkpoints, and passing requires both 10\\% criteria. Quantiles use passing draws. "
        rf"$^{{*}}$P-49's original fit uses a {p49['original']['fallback_k']}-direction diagnostic fallback. "
        + ("The paper sample includes 246 completed draws. The original campaign also recorded two failed draws."
           if p49["paper_sample"] else
           f"The available campaign contains {len(p49['failed_records'])} failed checkpoints "
           f"and {p49['unrecorded_count']} registered repetitions without a local checkpoint."),
    ), encoding="utf-8")
    (output / "table_bootstrap_pricing.tex").write_text(table(
        "Paired pricing-loss differences under fitted-model resampling", "tab:bootstrap_pricing", "lrrrrrr",
        r" & \multicolumn{3}{c}{Retained news minus benchmark} & \multicolumn{3}{c}{Retained news minus complete news} \\" "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
        r"Route & Draws & Median [central 95\%] & $<0$ & Draws & Median [central 95\%] & $\leq 5$ \\",
        pricing_rows,
        "Differences are in bps per month and use matched assets and dates within each pair and draw. "
        "The central ranges give empirical 2.5th and 97.5th percentiles. Percentages use the indicated "
        "number of defined differences, including diagnostic fallbacks after nonselection. The last "
        "column compares point differences with the omission margin.",
    ), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New snapshot directory")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--paper-sample", action="store_true", help="Use the paper's draw addresses")
    args = parser.parse_args()
    source = args.run_root / "bootstrap"
    summaries = {}
    selections = {}
    for route in ROUTES:
        summary, results = extract_route(source, route, paper_sample=args.paper_sample)
        selections[route] = summarize(route, summary, results)
        summary["selected_dimensions"] = [r["selected_k"] for r in results]
        summaries[route] = summary

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    style()
    for route in ROUTES:
        plot_selection(output / "figures" / f"selection_{route}.pdf", summaries[route], selections[route])
    write_tables(output, summaries)
    (output / "summary.json").write_text(json.dumps({
        "routes": summaries,
    }, indent=2) + "\n", encoding="utf-8")
    for route, summary in summaries.items():
        print(f"{route}: {summary['completed']} completed, {summary['passing']} passing, "
              f"{len(summary['failed_records'])} failed")


if __name__ == "__main__":
    main()
