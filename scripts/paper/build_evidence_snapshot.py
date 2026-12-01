"""Read saved experiments, without fitting or modifying them, and build paper assets.

Run from the repository root with the repository Python environment.  Simulation records are summarized by scenario with missing, failed and unscoreable draws visible.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROUTES = ["P", "S", "P49", "China"]
LABELS = {"P": "P", "S": "S", "P49": "P-49", "China": "China"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    tables, figures = out / "tables", out / "figures"
    out.mkdir(parents=True, exist_ok=False)
    tables.mkdir()
    figures.mkdir(parents=True, exist_ok=True)
    sources = {}

    def read(path):
        path = args.run_root / path
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed while being read: {path}")
        state = (after.st_size, after.st_mtime_ns)
        if sources.setdefault(path, state) != state:
            raise RuntimeError(f"Source changed during extraction: {path}")
        return data

    def js(path):
        return json.loads(read(path).decode("utf-8-sig"))

    def csv(path):
        return pd.read_csv(io.BytesIO(read(path)))

    def fmt(v, digits=2):
        return "---" if v is None or not np.isfinite(float(v)) else f"{v:.{digits}f}"

    def small(v):
        if not np.isfinite(v):
            return "---"
        if 0 < abs(v) < 0.0001:
            mantissa, exponent = f"{v:.1e}".split("e")
            return rf"${mantissa}\times10^{{{int(exponent)}}}$"
        return fmt(v, 4)

    def table(stem, caption, label, headers, rows, notes, spec=None):
        spec = spec or "l" + "r" * (len(headers) - 1)
        body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
        placement = "H" if stem in {"table_procedures", "table_shrinkage"} else "!htb"
        tex = (rf"\begin{{table}}[{placement}]\centering" + "\n"
               + rf"\caption{{{caption}}}\label{{{label}}}" + "\n"
               + r"\begin{threeparttable}\small" + "\n"
               + rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}\toprule" + "\n"
               + " & ".join(headers) + r" \\\midrule" + "\n" + body + "\n"
               + r"\bottomrule\end{tabular*}" + "\n"
               + r"\begin{tablenotes}[flushleft]\footnotesize\item " + notes + "\n"
               + r"\end{tablenotes}\end{threeparttable}\end{table}" + "\n")
        (tables / f"{stem}.tex").write_text(tex, encoding="utf-8")

    markets, pricing, omission, ids, comps, dimension_rows = {}, [], [], [], [], []
    representations, shrinkage = [], []
    mechanics, curves = [], []
    for rt in ROUTES:
        base = Path("estimation") / rt
        s = js(base / "summary.json")
        conf = js(base / "configuration.json")
        js(base / "run_manifest.json")
        js(base / "identity_projection_audit.json")
        ledger = csv(base / "claim_ledger.csv")
        assert not ledger.loc[ledger.claim_id.ne("separated_assets"), "authorized"].fillna(False).any(), "Review changed claim permissions"
        assert s["phase"] == "validation" and s["test_months_accessed"] == 0
        markets[rt] = s
        row = next(x for x in s["selection"] if x["k"] == s["downstream_k"])
        rank = s["branch_dimension_manifest"]
        dimension_rows.append({"route": rt, **row, "selected_k": s["selected_k"],
                               "fallback_k": s["fallback_k"],
                               "numerical_rank": rank["numerical_rank"],
                               "execution_limit": rank["execution_limit"],
                               "train_months": s["effective_train_months"],
                               "validation_months": s["effective_validation_months"]})
        curves.extend({"route": rt, **x} for x in s["selection"])
        mech = csv(base / "functional_mechanics.csv")
        mechanics.extend({"route": rt, **x} for x in mech.to_dict("records"))
        csv(base / "operator_innovation_spectrum.csv")
        pairs = csv(base / "pricing_audit/paired_losses.csv")
        representations.extend({**x,"route":rt} for x in csv(base / "pricing_audit/representation_results.csv").to_dict("records"))
        shrinkage.extend({**x,"route":rt} for x in pairs[pairs.right_model.isin(["KNS_L2", "RIDGE_RETURN_SDF"])].to_dict("records"))
        csv(base / "pricing_audit/comparison_samples.csv")
        csv(base / "pricing_audit/input_gap_ledger.csv")
        js(base / "pricing_audit/comparison_manifest.json")
        # S uses relaxed eligibility and shorter inference blocks in the paper's endpoint tables.
        endpoint_base = Path("supplement/S") if rt == "S" else base
        endpoint_manifest = js(endpoint_base / "run_manifest.json")
        if endpoint_manifest["status"] != "completed" or endpoint_manifest["phase"] != "validation":
            raise ValueError(f"{rt}: expected completed Validation endpoints")
        endpoint_pairs = csv(endpoint_base / "pricing_audit/paired_losses.csv")
        for comp in ["op_vs_base_pricing", "core_euler"]:
            p = endpoint_pairs[endpoint_pairs.comparison_id.eq(comp)].iloc[0].to_dict()
            pricing.append({**p, "route": rt})
        h = csv(endpoint_base / "pricing_audit/h3_fullnews_audit.csv").iloc[0].to_dict()
        h["route"] = rt
        ci = js(base / "conditional_inference.json")
        complement = ci.get("complement_simultaneous", {})
        h["n_available_complement"] = len(complement.get("estimate", []))
        h["n_unavailable_complement"] = len(complement.get("unavailable_directions", []))
        omission.append(h)
        for j, (est, lo, hi) in enumerate(zip(complement.get("estimate", []),
                                            complement.get("simultaneous_lower", []),
                                            complement.get("simultaneous_upper", []))):
            comps.append({"route": rt, "available_index": j + 1, "alpha_bps": 1e4*est,
                          "lower_bps": 1e4*lo, "upper_bps": 1e4*hi})
        ident = csv(endpoint_base / "pricing_audit/identification.csv")
        model = "CN4_OP" if rt == "China" else "FF5_MOM_OP"
        for endpoint, frame in ident[ident.model.eq(model)].groupby("endpoint"):
            ids.append({"route": rt, "endpoint": endpoint, "n_records": len(frame),
                        "n_scoreable": int(frame["rank"].notna().sum()),
                        "n_columns": frame.n_columns.max(), "min_rank": frame["rank"].min(),
                        "max_rank": frame["rank"].max(), "max_nullity": frame.column_nullity.max()})
        ps = js(base / "pricing" / model / "pricing_summary.json")
        # Verify that the retained-news pricing summary is available for the route.
        assert "summary" in ps
        assert conf["directions"]["sensitivity_tolerance"] == 0.1

    dim = pd.DataFrame(dimension_rows)
    pair = pd.DataFrame(pricing)
    omit = pd.DataFrame(omission)
    ident = pd.DataFrame(ids)
    for name, frame in [("representation", dim), ("dimension_curves", pd.DataFrame(curves)),
                        ("pricing", pair), ("omission", omit), ("identification", ident),
                        ("complement", pd.DataFrame(comps)), ("mechanics", pd.DataFrame(mechanics))]:
        frame.to_csv(out / f"{name}.csv", index=False)
    pd.DataFrame(representations).to_csv(out / "representation_procedures.csv",index=False)
    supplement_pairs = csv(Path("supplement/S/pricing_audit/paired_losses.csv"))
    shrinkage = [x for x in shrinkage if x["route"] != "S"]
    shrinkage.extend({**x, "route": "S"} for x in supplement_pairs[
        supplement_pairs.right_model.isin(["KNS_L2", "RIDGE_RETURN_SDF"])
    ].to_dict("records"))
    shrinkage.sort(key=lambda x: ROUTES.index(x["route"]))
    pd.DataFrame(shrinkage).to_csv(out / "shrinkage_comparisons.csv",index=False)

    econ_manifest = js("simulation/economic_E0_E7/manifest.json")
    econ = csv("simulation/economic_E0_E7/economic_calibration.csv")
    economic_rows = []
    for sc, frame in econ.groupby("scenario", sort=True):
        base = Path("simulation/economic_full") / sc
        s = js(base / "summary.json")
        b9 = js(base / "B9_status.json")
        js(base / "configuration.json")
        csv(base / "claim_ledger.csv")
        primitive = frame.primitive_restriction_passed.dropna()
        economic_rows.append({"scenario": sc, "n": len(frame),
                              "ok": int(frame.status.eq("ok").sum()),
                              "loading_loss_mean": frame.loading_loss.mean(),
                              "loading_loss_sd": frame.loading_loss.std(),
                              "loading_loss_mcse": frame.loading_loss.std()/np.sqrt(len(frame)),
                              "max_euler_error": frame.euler_max_abs_error.max(),
                              "max_recursion_error": frame.price_recursion_error.max(),
                              "max_clearing_error": frame.market_clearing_error.max(),
                              "min_sdf": frame.minimum_sdf.min(), "min_price": frame.minimum_price.min(),
                              "primitive_scoreable": len(primitive),
                              "primitive_pass": int(primitive.astype(str).str.lower().eq("true").sum()),
                              "integrated_selected_k": s["selected_k"],
                              "integrated_fallback_k": s["fallback_k"],
                              "mechanism_authorized": b9["economic_mechanism_authorized"]})
    economic = pd.DataFrame(economic_rows)
    economic.to_csv(out / "economic_simulation.csv", index=False)
    assert econ_manifest["inference_calibrated"] is False

    mc_manifest = js("simulation/measured_full/mc_manifest.json")
    js("simulation/measured_full/mc_runtime.json")
    mc_keys = ["selected_k", "fallback_k", "downstream_k", "measured_operator_rmse",
               "measured_propagation_subspace_error", "measured_transfer_loss",
               "measured_vs_true_propagation_retention", "true_fixed_basis_future_retained",
               "pricing_rmse_gain_bps_month", "zero_channel_rejection_conditional",
               "risk_price_interval_coverage", "noninferiority_power", "new_price_joint_p_conditional",
               "true_operator_channel_price_null", "complement_equivalence_pass",
               "inference_status", "dimension_decision", "scope"]
    mc_records, mc_summary = [], []
    expected = mc_manifest["plan"]["n_replicates"]
    for sc in mc_manifest["plan"]["scenarios"]:
        files = sorted((args.run_root / "simulation/measured_full" / sc).glob("replicate_*.json"))
        seen = set()
        records = []
        for f in files:
            x = json.loads(read(f.relative_to(args.run_root)).decode("utf-8-sig"))
            rep = x["replicate"]
            assert rep not in seen and 0 <= rep < expected
            assert x["scenario"] == sc
            seen.add(rep)
            r = x.get("result", {})
            row = {"scenario": sc, "replicate": rep, "status": x["status"],
                   **{k: r.get(k) for k in mc_keys},
                   "ideal_manifest_numerical_rank": r.get("dimension_manifest", {}).get("numerical_rank")}
            records.append(row)
        mc_records.extend(records)
        frame = pd.DataFrame(records)
        good = frame[frame.status.eq("ok")] if len(frame) else pd.DataFrame()
        summary = {"scenario": sc, "planned": expected, "present": len(frame),
                   "ok": len(good), "failed": len(frame)-len(good), "missing": expected-len(frame)}
        for k in mc_keys[:13]:
            values = pd.to_numeric(good.get(k, pd.Series(dtype=float)), errors="coerce").dropna()
            summary[k + "_n"] = len(values)
            summary[k + "_mean"] = values.mean()
            summary[k + "_median"] = values.median()
            summary[k + "_mcse"] = values.std()/np.sqrt(len(values)) if len(values)>1 else np.nan
        values = pd.to_numeric(good.get("zero_channel_rejection_conditional", pd.Series(dtype=float)), errors="coerce").dropna()
        n = len(values)
        if n:
            p, z = values.mean(), 1.959963984540054
            center = (p + z*z/(2*n))/(1+z*z/n)
            radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
            summary.update(null_rejections=int(values.sum()), null_n=n,
                           null_wilson_lower=center-radius, null_wilson_upper=center+radius)
        else:
            summary.update(null_rejections=0, null_n=0,
                           null_wilson_lower=np.nan, null_wilson_upper=np.nan)
        mc_summary.append(summary)
    pd.DataFrame(mc_records).to_csv(out / "measured_replicates.csv", index=False)
    mc = pd.DataFrame(mc_summary)
    mc.to_csv(out / "measured_simulation.csv", index=False)
    # Completion of one stage in the parent runner does not certify transferred
    # checkpoint campaigns; retain the discrepancy explicitly.
    js("execution_status.json")

    table("table_data", "Executed market samples and endpoint support", "tab:data",
          ["Route", "$N$", "$p$", "Train", "Validation", "Pricing", "Euler"],
          [[LABELS[r], int(markets[r]["branch_dimension_manifest"]["n_industries"]),
            int(markets[r]["branch_dimension_manifest"]["n_parameters"]),
            markets[r]["effective_train_months"], markets[r]["effective_validation_months"],
            int(pair[(pair.route==r)&(pair.comparison_id=="op_vs_base_pricing")].iloc[0].n_months),
            int(pair[(pair.route==r)&(pair.comparison_id=="core_euler")].iloc[0].n_months)] for r in ROUTES],
          "Month counts are endpoint-specific. US Validation is 2000--2009; China Validation is 2017--2020. "
          "All four market summaries record zero configured Final Test months accessed. S pricing uses 44 months "
          "in 12 calendar runs (longest 16). S Euler support comes from the supplementary fit. P and P-49 have overlapping-stock portfolios. "
          "P-49 pricing uses a diagnostic fallback after failed functional selection.")
    table("table_representation", "Functional selection under the frozen training basis", "tab:representation",
          ["Route", "$r_G$", "$k$", "$k/p$ (\\%)", "$\\ell_s$ (\\%)", "$U_s$ (\\%)", "$e_V$ (\\%)"],
          [[LABELS[x.route], int(x.numerical_rank),
            str(int(x.selected_k)) if pd.notna(x.selected_k) else rf"${int(x.fallback_k)}^{{\dagger}}$",
            fmt(100*x.k_over_p), fmt(100*x.sensitivity_loss), fmt(100*x.sensitivity_upper_conditional),
            fmt(100*x.functional_rms_relative)] for x in dim.itertuples()],
          "$r_G$ is numerical Train gradient rank. $\\ell_s$ is sensitivity loss, $U_s$ its saved conditional upper bound, "
          "and $e_V$ finite-function relative RMS error. The two screening thresholds are 10\\%. "
          "$^{\\dagger}$No P-49 candidate passes; 320 is a diagnostic fallback, not a selected dimension. "
          "Search limits are recorded in representation.csv. Passing selections are provisional and uncalibrated.")
    table("table_pricing", "Retained-news versus benchmark losses in Validation", "tab:pricing",
          ["Route", "$T_P$", "$L_B$", "$L_{OP}$", "$\\Delta_{OP,B}$", "Conditional interval"],
          [[LABELS[x.route], int(x.n_months), fmt(x.right_loss), fmt(x.left_loss), fmt(x.delta),
            "["+fmt(x.ci_lower)+", "+fmt(x.ci_upper)+"]" if pd.notna(x.ci_lower) else "Unavailable"]
           for x in pair[pair.comparison_id.eq("op_vs_base_pricing")].itertuples()],
          "Losses and differences are bps/month; positive differences mean retained news performs worse. "
          "Benchmark B is FF5 plus momentum in the US and donor-only CN4 in China. "
          "Intervals are saved nominal 95\\% basic centered paired intervals conditional on predictions "
          "and exclude upstream estimation and selection. S uses two-observation blocks on the gapped sequence. "
          "P-49 is a fallback diagnostic.", spec="lrrrrl")
    table("table_euler", "Held-out Euler/HJ-type distances on their own common samples", "tab:euler",
          ["Route", "$T_E$", "$D_B$", "$D_{OP}$", "$\\Delta D$", "Conditional interval"],
          [[LABELS[x.route], int(x.n_months), fmt(x.right_loss), fmt(x.left_loss), fmt(x.delta),
            "["+fmt(x.ci_lower)+", "+fmt(x.ci_upper)+"]" if pd.notna(x.ci_lower) else "Unavailable"]
           for x in pair[pair.comparison_id.eq("core_euler")].itertuples()],
          "Distance units follow the common payoff-moment metric within each comparison; these numbers are not bps/month "
          "and are not comparable across markets. Conditional intervals have the same limitations as Table~\\ref{tab:pricing}. "
          "S uses the supplementary 84-month SDF fitting minimum and two-observation blocks. P-49 uses its fallback.", spec="lrrrrl")
    rep = pd.DataFrame(representations)
    rep_rows = []
    for suffix, name in [("", "Benchmark"), ("_OP", "Sensitivity directions"),
                         ("_OPPCA", "Operator PCA"), ("_WNEWS_PCA", "Whitened-news PCA"),
                         ("_RANDOM", "Saved random directions"),
                         ("_DIRECTLIN", "Full linear function message"),
                         ("_DIRECTFIN", "Full finite function message"),
                         ("_LINEAR_K", "Compressed linear message"),
                         ("_FINITE_K", "Compressed finite message"),
                         ("_DIRECTRESP", "Direct response representation")]:
        row = [name]
        for rt in ROUTES:
            model = ("CN4" if rt=="China" else "FF5_MOM") + suffix
            values = rep[(rep.route==rt)&(rep.model==model)]
            row.append(fmt(values.iloc[0].pricing_loss_bps_month) if len(values) else "---")
        rep_rows.append(row)
    table("table_procedures", "Representation procedures on a common within-route menu sample", "tab:procedures",
          ["Representation added to benchmark", "P", "S", "P-49", "China"], rep_rows,
          "Entries are mean-residual pricing losses in bps/month, descriptive only. Each route uses one common "
          "sample for all ten rows: 120, 44, 120 and 48 months, respectively, with 25 assets. "
          "The direct messages restrict the downstream representation differently from k separate factors; "
          "differences can reflect parameter count, regularization, and representation. The random row is the saved "
          "specification, not a selected winner over random trials. P-49 uses a fallback. No calibrated ranking is asserted.")
    table("table_shrinkage", "Executed shrinkage branches on pair-specific common samples", "tab:shrinkage",
          ["Route", "Comparator", "$T$", "$L_{OP}$", "$L_{comp}$"],
          [[LABELS[x["route"]], "L2 core" if x["right_model"]=="KNS_L2" else "Ridge return SDF",
            int(x["n_months"]), fmt(x["left_loss"]), fmt(x["right_loss"])] for x in shrinkage],
          "Losses are bps/month; each row retains its own sample id in the snapshot CSV. "
          "L2 core is the implemented regularized core, not a faithful native-information replication of "
          "all KNS data and tables. Point differences compare these executed procedures and do not certify "
          "implementation fidelity, inference calibration, or superiority over the original methods. P-49 is diagnostic.", spec="llrrr")
    table("table_identification", "Identification of the retained-news pricing coordinates", "tab:identification",
          ["Route", "Endpoint", "Columns", "Rank range", "Max. nullity"],
          [[LABELS[x.route], {"donor_price":"Donor prices", "fmb":"Fama--MacBeth", "sdf_moment":"SDF moments"}[x.endpoint],
            fmt(x.n_columns,0), (fmt(x.min_rank,0)+"--"+fmt(x.max_rank,0)) if pd.notna(x.min_rank) else "Unavailable",
            fmt(x.max_nullity,0)]
           for x in ident[ident.endpoint.isin(["donor_price","fmb","sdf_moment"])].itertuples()],
          "Ranks refer to saved unpenalized design or moment matrices. Ridge can select a numerical solution in a null space "
          "without identifying an unrestricted risk-price vector. This table therefore reports identification rather than "
          "interpreting each penalized coefficient as a distinct priced risk. S uses the supplementary SDF fit. P-49 is diagnostic.", spec="llrlr")
    table("table_omission", "Complete-news omission comparison and unresolved complement audit", "tab:omission",
          ["Route", "$L_{OP}$", "$L_{ALL}$", "$\\Delta_{OP,ALL}$", "One-sided upper", "Complement"],
          [[LABELS[x.route], fmt(x.L_OP_bps_month), fmt(x.L_ALLNEWS_bps_month), fmt(x.delta_op_all_bps_month),
            fmt(x.upper_one_sided_bps_month), "Unestablished (5 intervals)" if x.route == "S" else "Unestablished"]
           for x in omit.itertuples()],
          "Pricing entries are bps/month on each route's complete-news common sample. The omission margin is 5 bps/month. "
          "Saved one-sided bounds are conditional and uncalibrated. S uses the supplementary gapped-sequence sensitivity. "
          "No route establishes the joint H3 restriction. Frozen-complement equivalence fails to be established, "
          "including unavailable directions or failed frozen risk budgets. P-49 is not an admissible representation.", spec="lrrrrl")
    table("table_economic", "Economic simulations: primitive identities and one integrated path", "tab:economic",
          ["Scenario", "$n$", "Mean $\\ell_q(\\leq3)$", "MCSE", "Max. Euler error", "Integrated $k$"],
          [[x.scenario, x.n, small(x.loading_loss_mean), small(x.loading_loss_mcse),
            f"{x.max_euler_error:.1e}",
            fmt(x.integrated_selected_k,0)] for x in economic.itertuples()],
          "Each primitive scenario has 500 repetitions with 288 months. $\\ell_q(\\leq3)$ is the saved true-loading "
          "projection loss using at most three directions, not measured return-proxy recovery. Euler errors check exact finite-state "
          "conditional identities. Integrated k comes from one synthetic path per scenario (eight industries, 200 assets), "
          "not 500 full-pipeline replications. Scenario acceptance and inference calibration remain uncertified.", spec="lrrrll")
    mc_rows = []
    for x in mc.to_dict("records"):
        mc_rows.append([x["scenario"], f'{x["ok"]}/{x["planned"]}', fmt(x["selected_k_median"],0),
                        fmt(x["measured_vs_true_propagation_retention_mean"],3),
                        fmt(x["measured_vs_true_propagation_retention_mcse"],3),
                        f'{x["null_rejections"]}/{x["null_n"]}' if x["null_n"] else ("Unavailable" if x["scenario"] in {"S0", "S4", "S5", "S7"} else "Not a null")])
    table("table_measured", "Measured recovery and conditional pricing inference", "tab:measured",
          ["Scenario", "Successful/planned", "Median $k$", "Mean $R_{prop}$", "MCSE", "Null rejections"], mc_rows,
          "Each scenario has 1,000 planned repetitions. "
          "$R_{prop}$ measures an auxiliary fixed-rank-three basis against true finite return-propagation gradients, "
          "under its own fixed ridge specification. It is distinct from ideal economic-function retention "
          "and from evaluation of the main pipeline's selected-k basis. k is that main pipeline's selected dimension. "
          "Null rejections use only scoreable saved conditional p-values at 5\\%; unscoreable fields are not zeros. "
          "These frequencies diagnose the implemented conditional test; they do not certify generated-pipeline inference. "
          "Risk-price interval coverage and noninferiority power are unavailable.", spec="llrrrr")

    # Export independent panels; arrangement and captions belong to TeX.
    from plot_paper_figures import build
    build(out)

    for path, state in sources.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != state:
            raise RuntimeError(f"Source changed during extraction: {path}")
    print(json.dumps({"output":str(out),"sources":len(sources),
                      "measured":mc[["scenario","present","ok","null_n","null_rejections"]].to_dict("records"),
                      "economic_max_euler_error":float(econ.euler_max_abs_error.max())},indent=2))


if __name__ == "__main__":
    main()
