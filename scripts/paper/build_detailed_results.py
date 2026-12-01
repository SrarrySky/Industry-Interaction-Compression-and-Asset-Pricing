"""Build the manuscript's additional tables from completed saved results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from build_bootstrap_evidence import ROUTES, extract_route, read_json, summarize, table


def csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


def interval(lower, upper, digits=2):
    return rf"$[{lower:.{digits}f},{upper:.{digits}f}]$"


def name(route):
    return "P-49*" if route == "P49" else route


def paired(path, comparison_id):
    rows = csv(path / "pricing_audit/paired_losses.csv")
    row, = rows.loc[rows.comparison_id.eq(comparison_id)].itertuples(index=False)
    return row


def residuals(path, model, sample):
    data = csv(path / "pricing" / model / "pricing_errors.csv", index_col=0)
    data.index = pd.to_datetime(data.index).to_period("M")
    months = pd.to_datetime(sample["months"]).to_period("M")
    errors = data.loc[months, sample["assets"]].to_numpy() * 10_000
    if not np.isfinite(errors).all():
        raise ValueError(f"{path}/{model}: incomplete error panel for {sample['comparison_id']}")
    return errors


def rms(vector):
    return np.sqrt(np.mean(vector**2))


def write_table(out, key, title, columns, heading, rows, note):
    tex = table(title, "tab:" + key, columns, heading, [" & ".join(map(str, row)) for row in rows], note)
    (out / f"{key}.tex").write_text(tex.replace(r"\begin{table}[!htb]", r"\begin{table}[H]", 1), encoding="utf-8")


def simulation_tables(out, artifacts):
    root = artifacts / "simulation"
    primitive = csv(root / "economic_E0_E7/economic_calibration.csv")
    rows = []
    for scenario, draws in primitive.groupby("scenario", sort=True):
        path = root / "economic_full" / scenario
        fit = read_json(path / "mechanism/bridge_manifest.json")["fit"]
        rows.append([
            scenario, int(draws.true_loading_rank.median()),
            f"{draws.minimum_sdf.min():.3f}", f"{draws.minimum_price.min():.3f}",
            f"{paired(path, 'op_vs_base_pricing').delta_bps_month:.4f}",
            f"{paired(path, 'h3_fullnews_pricing').delta_bps_month:.4f}",
            f"{fit['kappa']:.3f}", interval(fit["kappa_lower"], fit["kappa_upper"], 3),
        ])
    write_table(out, "economic_paths", "Primitive safeguards and diagnostics from integrated economies", "lrrrrrrl",
                r"Scenario & Rank & Min. SDF & Min. price & $\Delta_{OP,B}$ & $\Delta_{OP,ALL}$ & $\widehat\kappa$ & Conditional interval \\",
                rows, r"Rank is the median numerical rank of the true loading history. Minima use all 500 primitive repetitions per scenario. The pricing differences are in bps per month and use paired payoffs on the 73 evaluation months in each integrated path. The bridge slope and its conditional HAC interval use 121 training months and a standardized retained finite message.")

    rows = []
    for scenario in sorted((root / "measured_full").glob("S[0-7]")):
        records = [read_json(path) for path in sorted(scenario.glob("replicate_*.json"))]
        draws = pd.DataFrame([r["result"] for r in records if r["status"] == "ok"])
        if len(draws) != 1000 or len(set(r["replicate"] for r in records)) != 1000:
            raise ValueError(f"{scenario}: unexpected measured-simulation sample")
        gain = draws.pricing_rmse_gain_bps_month.dropna()
        rows.append([
            scenario.name,
            f"{draws.measured_operator_rmse.mean():.4f}",
            f"{draws.measured_propagation_subspace_error.mean():.3f}",
            f"{draws.true_fixed_basis_future_retained.mean():.3f}",
            f"{gain.mean():.2f}", f"{gain.sem():.2f}", len(gain),
        ])
    write_table(out, "measured_diagnostics", "Additional recovery and pricing diagnostics", "lrrrrrr",
                r"Scenario & Operator RMSE & Subspace error & Oracle retention & Gain & Gain MCSE & Defined \\",
                rows, r"Entries are means over 1,000 completed repetitions, with the nonmissing count shown for pricing gain. The oracle evaluates the designed economic function, and subspace error compares the auxiliary estimated and true financial propagation spaces. Gain is benchmark minus retained-news pricing loss, in bps per month.")

    path = artifacts / "calibration/conditional_pricing"
    cases = csv(path / "calibration.csv")
    design = read_json(path / "calibration_manifest.json")
    margin = design["plan"]["margin_bps"]
    rows = []
    for months, group in cases.groupby("n_months", sort=True):
        null = group[group.true_delta_bps.ge(margin)]
        alternative = group[group.true_delta_bps.lt(margin)]
        rows.append([
            months, len(group), int(group.covered_trials.sum()),
            f"{100*group.covered_rate.min():.1f}", f"{100*null.noninferiority_rejected_rate.max():.1f}",
            int(alternative.noninferiority_rejected_successes.sum()),
            int(alternative.noninferiority_rejected_trials.sum()),
        ])
    if len(cases) != design["case_count"] or cases.failed.sum() != 0:
        raise ValueError("Conditional calibration is missing registered outcomes")
    write_table(out, "calibration_details", "Coverage and noninferiority in the conditional residual experiments", "lrrrrrr",
                r"Months & Designs & Scored & Min. coverage (\%) & Max. size (\%) & Alt. rejections & Alt. trials \\",
                rows, r"The joint-mean-norm procedure uses 4,999 resamples and block lengths of 6, 12, and 18 months. Each design has 1,000 repetitions. Coverage and size are extrema over individual designs. The alternative counts are a post-run tally for the designs with true differences below 5 bps, with 12 alternative designs per block length and sample length. Each cell with 0/1,000 rejections has a 95\% Wilson upper endpoint of 0.38\%.")


def market_tables(out, artifacts):
    function_rows = []
    control_rows = []
    update_rows = []
    random_rows = []
    revision_rows = []
    penalty_rows = []
    asset_rows = []
    for route in ROUTES:
        path = artifacts / "estimation" / route
        summary = read_json(path / "summary.json")
        if summary["phase"] != "validation" or summary["test_months_accessed"] != 0:
            raise ValueError(f"{route}: unexpected market evaluation phase")
        selected = summary["selected_k"] or summary["fallback_k"]
        selection = next(r for r in summary["selection"] if r["k"] == selected)
        paired_bench = paired(path, "op_vs_base_pricing")
        paired_full = paired(path, "h3_fullnews_pricing")
        samples = read_json(path / "pricing_audit/comparison_manifest.json")["samples"]
        months = samples["op_vs_base_pricing"]
        start, end = months["evaluation_start"][:7], months["evaluation_end"][:7]
        messages = csv(path / "economic_messages.csv")
        messages = messages[messages.realized_month.between(start, end)]
        linear = messages.linear_full - messages.linear_k
        remainder = messages.curvature_full - messages.curvature_k
        error = messages.finite_full - messages.finite_k
        np.testing.assert_allclose(error, linear + remainder, atol=1e-12, rtol=0)
        scale = rms(messages.finite_full)
        finite_rms = rms(error) / scale
        np.testing.assert_allclose(finite_rms, selection["functional_rms_relative"], atol=1e-12, rtol=0)
        function_rows.append([
            name(route), selected, len(messages), f"{100*rms(linear)/scale:.2f}",
            f"{100*rms(remainder)/scale:.2f}", f"{200*np.mean(linear*remainder)/scale**2:.2f}", f"{100*finite_rms:.2f}",
        ])

        controls = csv(path / "functional_audit/mechanical_control_curves.csv")
        weights = "weights_donor_cap" if route in ("S", "China") else "weights_equal"
        tasks = [weights + "_H1", weights + "_H22", "weights_equal_H22", "fixed_A_H22", "pure_higher_order_H22"]
        first = []
        for task in tasks:
            block = controls[controls.task.eq(task) & controls.status.eq("executed")]
            good = block[block.sensitivity_loss.le(.10) & block.functional_relative_rms.le(.10)]
            if block.empty:
                raise ValueError(f"{route}: missing {task} control")
            first.append(int(good.k.min()) if len(good) else "---")
        control_rows.append([name(route), *first])

        annual = csv(path / "annual_update_functional.csv")
        ranks = csv(path / "annual_update_rank_manifest.csv")
        update = read_json(path / "annual_update_audit.json")
        np.testing.assert_allclose(annual.full, messages.finite_full, atol=1e-12, rtol=0)
        update_rows.append([
            name(route), selected, int(ranks.status.eq("updated").sum()), len(ranks),
            f"{100*selection['sensitivity_loss']:.2f}", f"{100*update['sensitivity_loss']:.2f}",
            f"{100*finite_rms:.2f}", f"{100*rms(annual.full-annual.retained)/rms(annual.full):.2f}",
        ])

        random = read_json(path / "random_pricing_common_panel.json")
        random_sensitivity = read_json(path / "random_direction_audit.json")["validation_function_losses"]
        q = random["random_loss_quantiles"]
        random_rows.append([
            name(route), len(months["months"]), random["successful_subspaces"],
            f"{100*np.median(random_sensitivity):.2f}", f"{q['q50']:.2f}",
            interval(q["q05"], q["q95"]), f"{100*random['op_empirical_percentile']:.0f}",
        ])

        base = residuals(path, paired_bench.right_model, months).mean(axis=0)
        retained = residuals(path, paired_bench.left_model, months).mean(axis=0)
        change = base - retained
        shift = np.mean(change**2)
        correction = 2 * np.mean(base * change)
        np.testing.assert_allclose(rms(base), paired_bench.right_loss_bps_month)
        np.testing.assert_allclose(rms(retained), paired_bench.left_loss_bps_month)
        loo = csv(path / "pricing_audit/influence_months.csv")
        ranges = [loo.loc[loo.comparison_id.eq(x), "delta_bps_month"].agg(["min", "max"])
                  for x in ("op_vs_base_pricing", "h3_fullnews_pricing")]
        revision_rows.append([
            name(route), len(months["months"]), f"{rms(change):.2f}", f"{shift:.2f}",
            f"{correction:.2f}", f"{shift-correction:.2f}",
            *(interval(lo, hi) for lo, hi in ranges),
        ])

        sample = samples["h3_fullnews_pricing"]
        cp = [rms(residuals(path, model + "_COMMON_PENALTY", sample).mean(axis=0))
              for model in (paired_full.left_model, paired_full.right_model)]
        penalty_rows.append([
            name(route), len(sample["months"]), f"{paired_full.delta_bps_month:.2f}",
            f"{cp[0]:.2f}", f"{cp[1]:.2f}", f"{cp[0]-cp[1]:.2f}",
        ])
        for family in ("industry", "momentum"):
            family_root = path / "pricing_families" / family
            bench = paired(family_root, "op_vs_base_pricing")
            full = paired(family_root, "h3_fullnews_pricing")
            audit = read_json(family_root / "pricing_audit/comparison_manifest.json")["samples"]
            for dimension in ("assets", "months"):
                if audit["op_vs_base_pricing"][dimension] != audit["h3_fullnews_pricing"][dimension]:
                    raise ValueError(f"{route}/{family}: paired samples differ")
            asset_rows.append([
                name(route), family.capitalize(), bench.n_assets, bench.n_months,
                f"{bench.delta_bps_month:.2f}", f"{full.delta_bps_month:.2f}",
            ])

    write_table(out, "finite_error_parts", "Finite-change errors from projected coefficient news", "lrrrrrr",
                r"Route & $k$ & Months & Linear RMS & Remainder RMS & Cross term & Total RMS \\",
                function_rows, r"RMS entries are percentages of the RMS of the full finite response. The cross term is 100 times twice the mean product of the omitted linear and remainder components divided by the mean squared full response. The two squared RMS ratios and their cross term sum to the squared total RMS ratio before percentage scaling. * Diagnostic fallback.")
    write_table(out, "mechanical_controls", "First pointwise joint pass in the propagation controls", "lrrrrr",
                r"Route & \shortstack{Actual weights\\$H=1$} & \shortstack{Actual weights\\$H=22$} & \shortstack{Equal weights\\$H=22$} & \shortstack{Fixed reference\\$H=22$} & \shortstack{Higher order\\$H=22$} \\",
                control_rows, r"Entries give the first dimension at which both point losses are at most 10\%. The fixed-reference control holds the reference operator at its training mean, with actual states, news, weights, and the same metric. The higher-order control removes the one-step contribution. Dashes denote no passing dimension in the corresponding search. * Main P-49 uses the diagnostic fallback.")
    write_table(out, "annual_updates", "Frozen and past-only annual bases at fixed dimension", "lrrrrrrr",
                r"Route & $k$ & Updated years & Years & $\ell_s$ frozen & $\ell_s$ annual & $e_V$ frozen & $e_V$ annual \\",
                update_rows, r"Losses are in percent and use the same validation months within each route. Annual bases use a trailing 120-month window. P-49 retains the frozen basis when the requested diagnostic dimension exceeds the rolling training rank. * Diagnostic fallback.")
    write_table(out, "random_controls", "Random-direction comparisons at the reported dimensions", "lrrrrlr",
                r"Route & Months & Scored & Median $\ell_s$ (\%) & Median loss & 5th--95th pct. & Retained pct. \\",
                random_rows, r"Scored counts randomized subspaces with common-panel pricing loss. Pricing losses are in bps per month and use the same 25 payoffs and common months within each route. Retained pct. is the empirical percentile of the learned representation's pricing loss in the random-direction distribution. A lower percentile is better for this loss. * Diagnostic fallback.")
    write_table(out, "pricing_revisions", "Changes in mean pricing residuals and calendar influence", "lrrrrrll",
                r"Route & Months & Revision RMS & Size & Alignment & Net & \shortstack{Leave one out\\vs. $B$} & \shortstack{Leave one out\\vs. ALL} \\",
                revision_rows, r"Revision RMS is in bps per month. Size is the squared RMS revision, alignment is twice its mean cross-product with the benchmark mean residual, and net is size minus alignment. These three columns use squared monthly bps. Each leave-one-out range describes the retained-minus-comparator point loss in bps per month after deleting one common month at a time. * Diagnostic fallback.")
    write_table(out, "common_penalty", "Complete-news comparison under a shared penalty geometry", "lrrrrr",
                r"Route & Months & Original $\Delta_{OP,ALL}$ & $L_{OP}$ common & $L_{ALL}$ common & Common $\Delta_{OP,ALL}$ \\",
                penalty_rows, r"Losses are in bps per month on the 25 assets and exact dates of the original complete-news pair. The two common-penalty models regularize in shared training benchmark units and whitened operator-news coordinates. Differences use unrounded losses. * Diagnostic fallback.")
    write_table(out, "asset_families", "Pricing-loss differences on additional payoff menus", "llrrrr",
                r"Route & Payoffs & Assets & Months & $\Delta_{OP,B}$ & $\Delta_{OP,ALL}$ \\",
                asset_rows, r"Differences are in bps per month. The two comparisons use common assets and dates within each row. The primary size--book-to-market portfolio comparison is reported separately. * Diagnostic fallback.")


def resampling_table(out, artifacts, snapshot):
    saved = read_json(snapshot)["routes"]
    rows = []
    for route in ROUTES:
        expected = saved[route]
        audit, draws = extract_route(artifacts / "bootstrap", route,
                                     paper_sample=expected["paper_sample"])
        summarize(route, audit, draws)
        audit["selected_dimensions"] = [r["selected_k"] for r in draws]
        if json.loads(json.dumps(audit)) != expected:
            raise ValueError(f"{route}: use a bootstrap snapshot of the current checkpoints")
        base = "CN4" if route == "China" else "FF5_MOM"
        euler = [r[f"core_euler__{base}_OP__vs__{base}__n_months"] for r in draws]
        budgets = sum(r["complement_risk_budget_status"].startswith("Train frozen") for r in draws)
        scored = sum(r["complement_equivalence_status"].startswith("conditional_asymptotic") for r in draws)
        loss = expected["complete_news"]
        rows.append([
            "P-49" if route == "P49" else route, len(draws), loss["n"],
            sum(n > 0 for n in euler),
            ",".join(map(str, sorted(set(euler)))),
            f"{loss['upper_at_most_margin']}/{loss['upper_available']}" if loss["upper_available"] else "---",
            budgets, scored, expected["complement_equivalence_pass"],
        ])
    write_table(out, "bootstrap_support", "Endpoint support across re-estimated paths", "lrrrrlrrr",
                r"Route & Completed & Pricing & Euler & Euler months & Loss bound $\leq5$ & Budget & Scored & Equivalent \\",
                rows, r"Pricing counts defined complete-news loss differences. Euler counts repetitions with a nonempty benchmark-pair calendar. The bound column uses the number of available conditional upper bounds. The final three columns count repetitions with a frozen complement risk budget, a complement statistic reaching the conditional interval stage, and joint complement equivalence, respectively. Completed counts follow the supplied bootstrap summary.")


def transfer_tables(out, artifacts):
    geometry = []
    support = []
    for route in ("P", "S"):
        p = artifacts / "transfer" / f"{route}_to_China"
        source = csv(p / "source_common_selection.csv")
        target = csv(p / "transfer_curve.csv")
        common = target[target.branch.eq("common_function")]
        k_star = read_json(p / "transfer_manifest.json")["source_selected_k"]
        for k in (12, k_star):
            src, = source[source.k.eq(k)].itertuples(index=False)
            dst, = common[common.k.eq(k)].itertuples(index=False)
            support.append([route, k, *(f"{100*x:.3f}" for x in
                                       (src.sensitivity_upper, src.functional_upper, dst.sensitivity_upper, dst.functional_upper))])
        for item in target[target.is_us_decision_k].itertuples(index=False):
            geometry.append([
                route, "Common weights" if item.branch == "common_function" else "Local weights", item.k,
                *(f"{100*x:.3f}" for x in (item.weighted_overlap, item.local_mass, item.full_retention)),
                f"{item.projection_distance:.3f}", f"{item.max_angle_degrees:.2f}",
            ])
    write_table(out, "transfer_support", "Conditional source and destination bounds at specified dimensions", "lrrrrr",
                r"Source & $k$ & US $U_s$ & US $U_V$ & China $U_s$ & China $U_V$ \\",
                support, r"Bounds are in percent under the common-coordinate, common-function specification. For each source the second row uses its source-selected dimension. The first row shows the same evaluation at twelve directions. Both bounds must be at most 10\% for a joint pass.")
    write_table(out, "transfer_geometry", "Overlap of equal-dimensional source and destination spaces", "llrrrrrr",
                r"Source & Destination & $k$ & Weighted overlap & Local mass & Retention & Distance & Max. angle \\",
                geometry, r"The overlap, local mass, and retention are percentages. Local mass is the fraction of destination validation sensitivity preserved by the local training space. Weighted overlap measures the retained share of that local-space sensitivity after projection onto the source space. Retention uses the full destination gradient. Distance is the Frobenius distance between projectors divided by $\sqrt{2k}$. Angles are in degrees.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-snapshot", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    artifacts = args.run_root
    args.output.mkdir(parents=True, exist_ok=False)
    simulation_tables(args.output, artifacts)
    market_tables(args.output, artifacts)
    resampling_table(args.output, artifacts, args.bootstrap_snapshot)
    transfer_tables(args.output, artifacts)


if __name__ == "__main__":
    main()
