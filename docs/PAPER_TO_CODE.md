# 🔗 Paper-to-Code Map

> **Purpose.** This page connects the manuscript's scientific components to implementation symbols, configurations, registered jobs, and generated evidence. Paths refer to the repository root.

**Navigation:** [README](../README.md) · [Methods and implementation](METHODS_AND_IMPLEMENTATION.md) · [Reproducibility](REPRODUCIBILITY.md) · [Data and limitations](DATA_AND_LIMITATIONS.md)

## 🧭 Reading the map

The map distinguishes four statement types:

- **Definition** — a mathematical or statistical object specified by the paper.
- **Implementation** — the numerical routine that evaluates the object.
- **Experiment** — a configured empirical or synthetic procedure.
- **Evidence** — a generated file used by reporting or manuscript tables.

An output path identifies where evidence is expected after execution; it is not a claim that the result is already available in a fresh clone.

## 📖 Manuscript section to implementation

| Paper component | Scientific role | Implementation | Configuration / job | Generated evidence |
|---|---|---|---|---|
| Introduction: functional compression | Separates operator, functional, economic, and pricing dimensions | `src/models/operators.py`, `src/models/dimension_search.py` | Route configurations | Dimension spectrum and representation summary |
| Economic Foundations: exact benchmark | Supplies known economic loading and positive-SDF pricing benchmark | `src/models/equilibrium.py` | `configs/economic.yaml`; `economic_E0_E7` | Scenario audits and economic summaries |
| Economic Foundations: financial propagation proxy | Defines signed finite-horizon propagation | `propagation_value_gradient`, `ordered_propagation` | `functional` settings inherited by routes | Functional mechanics and path diagnostics |
| Economic Foundations: compression and transfer | Defines retained coordinates, complement, and coordinate transport | `src/models/representation.py`, `fixed_complement` | Route and transfer settings | Overlap, distance, complement, and transfer tables |
| Empirical Methodology: sequential operator measurement | Fits rolling return interactions without a low-rank coefficient restriction | `fit_monthly_operators`, `select_ridge` | `operator` block in route YAML | `operator_path.npz`, ridge and stability diagnostics |
| Empirical Methodology: coefficient news | Measures realization relative to a past-only coefficient forecast | `coefficient_news` | Operator forecast settings | News arrays and forecast diagnostics |
| Empirical Methodology: learning a fixed basis | Learns an uncentered metric-scaled sensitivity basis on training data | `covariance_scale`, `learn_directions`, `dimension_manifest` | `directions` block | Spectrum, rank, candidate grid, basis diagnostics |
| Empirical Methodology: sensitivity loss | Evaluates local functional information retained by the basis | `retention_loss` | Candidate integer grid | Candidate-level sensitivity loss |
| Empirical Methodology: finite-function loss | Evaluates nonlinear finite-horizon changes | `finite_function_errors` | Horizon and discount settings | Candidate-level finite loss |
| Empirical Methodology: pricing factors | Converts retained operator news into lagged pricing states | `linear_and_finite_messages`, pricing pipeline | `pricing` block | Month-indexed retained and complement factors |
| Empirical Methodology: SDF and risk prices | Fits donor-only prices of risk and SDFs before test evaluation | `fit_linear_sdf`, `evaluate_pricing` | Pricing history and benchmark settings | Per-model pricing directories |
| Empirical Methodology: pricing loss | Compares time-averaged pricing errors on common samples | `pricing_loss`, `paired_loss_table` | Comparison declarations | `paired_losses.csv`, comparison samples |
| Empirical Methodology: Euler distance | Evaluates model errors in a common payoff metric | `euler_weight`, `euler_component_table` | Shared payoff menu | Euler components and identification diagnostics |
| Data | Defines public, security-separated, and China routes | `src/datasets/`, `src/equities/stocks.py`, `stock_project.py` | `public.yaml`, `separated.yaml`, `china.yaml` | Canonical bundle manifests and quality audits |
| Experiments: main market settings | Runs P, S, P49, and China held-out designs | `run_public`, `run_analysis` | `P`, `S`, `P49`, `China` jobs | Route summaries and evidence ledgers |
| Experiments: recovery | Tests known-truth recovery in S0–S7 worlds | `src/experiments/simulation.py` | `configs/simulation.yaml` | Monte Carlo replicate records and summaries |
| Experiments: economic benchmark | Tests E0–E7 economies and integrated pipelines | `src/experiments/economic_full.py` | Economic jobs | Scenario-level output trees |
| Experiments: calibration | Calibrates generated-estimator decision procedures | `src/experiments/calibration.py` | `conditional_pricing_calibration` | Calibration cases and summary |
| Experiments: fitted-model resampling | Propagates estimation uncertainty through the full chain | `src/experiments/bootstrap_pipeline.py` | Four bootstrap jobs | Replicate status and interval summaries |
| Results: functional preservation | Reports held-out representation and geometry | `functional_audit.py`, `reporting.py` | Estimation routes | Functional and dimension tables |
| Results: pricing and identification | Reports paired pricing and Euler evidence | `pricing_audit.py` | Estimation routes | Pricing audit CSV files |
| Results: cost of omission | Reports complement and complete-news tests | `h3_fullnews_audit`, inference helpers | Estimation and bootstrap routes | Complement and H3 evidence |
| Mechanism and Transfer | Relates compressed messages to economic targets and other markets | `mechanism.py`, `equities/transfer.py`, `transfer_matrix.py` | Transfer jobs | Bridge and transfer diagnostics |
| Publication | Converts saved evidence to canonical tables and figures | `src/publication/canonical.py`, `reporting.py`, `visuals.py` | `canonical_export` | CSV, LaTeX, PDF, and PNG assets |

## 🧮 Equation labels and code symbols

| Manuscript label | Code symbol | Implementation note |
|---|---|---|
| Rolling coefficient news | `coefficient_news` | Uses only the declared coefficient history at each origin |
| Origin functional gradient | `propagation_value_gradient` | Exact adjoint evaluation for the finite-horizon function |
| Metric shrinkage | `covariance_scale` | Combines covariance, diagonal scale, and a positive ridge |
| Sensitivity loss | `retention_loss` | Measures the omitted share in the declared metric |
| Finite functional loss | `finite_function_errors` | Uses realized ordered propagation, not a linearization alone |
| State factor construction | `linear_and_finite_messages` | Produces retained and full messages on realized months |
| Donor forecast | `estimate_betas` and sequential pricing helpers | Uses historical observations only |
| SDF | `fit_linear_sdf` | Supports declared equality constraints and diagnostics |
| Pricing loss | `pricing_loss` | Squares asset-level time means, then averages |
| Euler distance | `euler_weight`, `euler_component_table` | Uses a shared noncentered payoff metric |

## 🧪 Route map

| Route | Primary configuration | Main entry point | Registered job | Main output root |
|---|---|---|---|---|
| Public 12-industry | `configs/public.yaml` | `python -m src run` | `P` | `estimation/P` |
| Security-separated US | `configs/separated.yaml` | `python -m src run-separated` | `S` | `estimation/S` |
| Public 49-industry | `configs/stress49.yaml` | `python -m src run` | `P49` | `estimation/P49` |
| A-share | `configs/china.yaml` | `python -m src run-separated` | `China` | `estimation/China` |
| Measurement simulation | `configs/simulation.yaml` | `python -m src simulate` | `measured_full_simulation` | `simulation/measured_full` |
| Economic worlds | `configs/economic.yaml` and CLI arguments | research CLI | `economic_E0_E7` | `simulation/economic_E0_E7` |
| Integrated economic chain | CLI scenario arguments | research CLI | `economic_full_E0_E7` | `simulation/economic_full` |
| Full-chain uncertainty | route configuration | `python -m src bootstrap` | `bootstrap_*` | `bootstrap/<route>` |
| China transfer | `configs/china.yaml` | `python -m src transfer-china` | `P_to_China`, `S_to_China` | `transfer/<source>_to_China` |

## 🗃️ Evidence map

| Evidence object | Producer | Consumer |
|---|---|---|
| `summary.json` | central estimation pipeline | audits, reporting, manuscript tables |
| `operator_path.npz` | operator measurement | functional audit and diagnostics |
| `dimension_spectrum.npz` | dimension search | dimension figures and candidate grid |
| `branch_dimension_manifest.csv` | dimension search | reporting and execution audit |
| `functional_k*.csv` | held-out representation evaluation | functional tables and figures |
| `economic_messages.csv` | mechanism-message construction | bridge and exposure analysis |
| `pricing/<model>/` | sequential pricing estimator | comparison-specific audit |
| `pricing_audit/paired_losses.csv` | paired pricing audit | canonical pricing table |
| `pricing_audit/euler_components.csv` | Euler audit | identification and pricing figures |
| `pricing_audit/h3_fullnews_audit.csv` | complete-news/complement audit | omission evidence |
| replicate records | simulation and bootstrap runners | Monte Carlo and interval summaries |
| canonical CSV files | publication exporter | LaTeX tables and plotted figures |

### Paper results locator

Paths in the second column are relative to the registered run root. Paths in the last column are relative to the paper export directory (`$Paper`). LaTeX labels identify the same result even when figure or table numbers change. Run the [paper exporters](REPRODUCIBILITY.md#export-the-paper-assets) before comparing the last column.

| Paper result | Run evidence and comparison key | Paper export |
|---|---|---|
| Simulation recovery and conditional tests (`fig:simulation`, `tab:measured`, `tab:measured_diagnostics`) | `simulation/measured_full/S0` through `S7`, one record per draw; use scoreable draws for rejection rates | `main/measured_simulation.csv`, `main/tables/table_measured.tex`, `main/figures/simulation_*.pdf`, `details/measured_diagnostics.tex` |
| Exact economy and residual-process calibration (`tab:economic`, `tab:economic_paths`, `tab:calibration_details`) | `simulation/economic_E0_E7/economic_calibration.csv`, `simulation/economic_full/E*/summary.json` and `calibration/conditional_pricing/` | `main/tables/table_economic.tex`, `details/economic_paths.tex` and `details/calibration_details.tex` |
| Sample and functional screen (`tab:data`, `tab:representation`, `fig:dimension`) | `estimation/<route>/summary.json`, candidate rows under `selection` and separate `selected_k` and `fallback_k`; sample table uses supplementary S Euler support | `main/representation.csv`, `main/dimension_curves.csv`, `main/tables/table_data.tex`, `main/tables/table_representation.tex`, `main/figures/dimension_*.pdf` |
| Benchmark pricing, Euler distances and rank (`tab:pricing`, `tab:euler`, `tab:identification`, `fig:pricing_tradeoff` panel a) | `pricing_audit/paired_losses.csv` keys `op_vs_base_pricing` and `core_euler`, plus `identification.csv` in the same directory. Use `supplement/S` for S and `estimation/<route>` elsewhere | `main/pricing.csv`, `main/identification.csv`, the corresponding `main/tables/table_*.tex` and `main/figures/pricing_benchmark_comparison.pdf` |
| Omission and complement (`tab:omission`, `fig:pricing_tradeoff` panel b, `fig:complement_alpha`) | `pricing_audit/h3_fullnews_audit.csv` with supplementary S and main P, P49, China; main P and P49 intervals are in `conditional_inference.json`, supplementary intervals are in `supplement/<route>/complement_maxstat.json` | `main/omission.csv`, `main/tables/table_omission.tex`, `supplement/figures/pricing_omission_bounds.pdf`, `figures/complement_intervals.pdf` and `figures/complement_joint_extent.pdf` |
| Representation procedures and shrinkage (`tab:procedures`, `tab:shrinkage`) | `pricing_audit/representation_results.csv` on the fixed menu, plus `paired_losses.csv` for `KNS_L2` and `RIDGE_RETURN_SDF`. S shrinkage uses `supplement/S` | `main/representation_procedures.csv`, `main/shrinkage_comparisons.csv` and corresponding `main/tables/` |
| Fitted-model resampling (`tab:bootstrap_selection`, `tab:bootstrap_pricing`, `fig:bootstrap_partial`, `fig:bootstrap_histograms`) | `bootstrap/<route>/original_pipeline/summary.json` and `bootstrap/<route>/checkpoints/bootstrap_*.json`. Use the paper sample option for the reported P-49 denominator | `bootstrap/table_bootstrap_*.tex`, `bootstrap/figures/selection_*.pdf`, `figures/partial_bootstrap_*.pdf`, `details/bootstrap_support.tex` |
| Propagation geometry (`fig:horizon_comparison` and related appendix diagnostics) | `estimation/<route>/functional_mechanics.csv` and the saved functional-control diagnostics read by the detailed exporter | `main/mechanics.csv`, `figures/mechanism_horizon*.pdf` and `details/` |
| Cross-market transfer (`fig:transfer_curves`, `tab:transfer_decisions`) | `transfer/P_to_China/transfer_curve.csv` and `transfer/S_to_China/transfer_curve.csv`. Compare destination losses at the US-selected dimension in the common refit | `figures/mechanism_transfer_*.pdf` and `details/transfer_support.tex` |
| Eligibility sensitivity (`tab:supp_rules`, `tab:supp_endpoints`, `tab:supp_omission`, `tab:supp_aux`) | Compare `estimation/<route>` with `supplement/<route>` using `configuration.json`, `pricing_audit/paired_losses.csv`, `comparison_manifest.json` within `pricing_audit/`, and complement diagnostics | Inline appendix tables can be checked against those route outputs |
| Additional results appendix | `scripts/paper/build_detailed_results.py` reads saved run files for finite errors, mechanical controls, annual updates, random directions, pricing revisions, common penalties, asset families, bootstrap support and transfer geometry | `details/*.tex`, with the manuscript label in each file |

For example, to check the reported S mean-residual pricing result, open `supplement/S/pricing_audit/paired_losses.csv` and select `op_vs_base_pricing`. The row should use 44 common months. Read the right loss as the conventional benchmark, the left loss as retained news, and the difference as left minus right in bps per month. The paper reports 108.46, 108.36 and −0.10 after rounding. For Euler distances use `core_euler` on its own 66-month sample, in the common payoff-moment metric.

## 🔄 Reverse lookup: code to scientific role

| Code area | Scientific responsibility |
|---|---|
| `src/core/` | Experiment permissions, runtime limits, resumable output contracts |
| `src/datasets/` | Acquisition, point-in-time validation, and canonical input construction |
| `src/equities/` | Security-level portfolios, China extension, and transfer |
| `src/models/operators.py` | Complete operator measurement and functional directions |
| `src/models/dimension_search.py` | Rank and candidate-dimension accounting |
| `src/models/equilibrium.py` | Exact economic benchmark |
| `src/models/pricing.py` | Betas, prices of risk, SDFs, and pricing diagnostics |
| `src/experiments/pipeline.py` | End-to-end empirical sequence and evidence assembly |
| `src/experiments/inference.py` | Conditional and resampling-based uncertainty tools |
| `src/publication/` | Read-only conversion of evidence into manuscript assets |

## ✅ Traceability rule

A paper-facing result should be traceable in both directions:

```text
paper statement
  <-> mathematical object
  <-> implementation symbol
  <-> configuration and registered job
  <-> route output
  <-> canonical table or figure
```

If one link is unavailable, the result should be labeled unavailable rather than reconstructed from a different estimator or hand-entered value.
