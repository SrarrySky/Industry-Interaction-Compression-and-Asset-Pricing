# 🗃️ Data, Outputs, and Limitations

> **Purpose.** This page documents the data routes, point-in-time construction rules, output interpretation, access conditions, and scientific boundaries of the repository.

Exact local directory layouts, CSV schemas, provider fields, and download or conversion commands are maintained in the dedicated [data directory README](../data/README.md). No data files are distributed with the public repository.

**Navigation:** [README](../README.md) · [Methods and implementation](METHODS_AND_IMPLEMENTATION.md) · [Paper-to-code](PAPER_TO_CODE.md) · [Reproducibility](REPRODUCIBILITY.md)

## 🧭 Evidence routes

| Route | Market input | Separation | Scientific role |
|---|---|---|---|
| `P` | Public US portfolios and factors | Underlying securities may overlap | Main public-data route |
| `S` | Authorized US security histories | Donor/test split by permanent security ID | Security-separated route |
| `P49` | Forty-nine public US industries | Underlying securities may overlap | Larger operator sensitivity |
| `China` | Authorized Tushare A-share histories | Donor/test split by permanent security ID | Exploratory local and transfer route |

These routes answer related but different questions. Results from one route must not be relabeled as if they came from another.

## 🇺🇸 Public portfolios

The public route uses declared files from the Kenneth R. French Data Library:

| Input | Use |
|---|---|
| Twelve value-weighted industries | Daily operator measurement |
| Fama–French five factors and risk-free return | Monthly benchmark and excess returns |
| Momentum factor | Monthly benchmark extension |
| Twenty-five size–book-to-market portfolios | Pricing assets |
| Ten prior-return portfolios | Pricing assets |
| Forty-nine industries | Larger-operator sensitivity route |

The parser selects the required frequency and weighting block, converts provider missing codes to missing values, divides percent returns by 100, and rejects unexpected schemas. Daily returns compound within a month; they are not summed. Total asset returns become excess returns by subtracting the aligned risk-free return once. Long-short factors are not adjusted a second time.

French portfolio families overlap in their underlying securities. The public route therefore cannot establish donor/test separation at the security level.

## 🏦 Security-separated US route

The `S` route requires authorized stock, classification, and disclosure histories. The repository includes construction code but no licensed source records.

### Required stock fields

| Field | Meaning |
|---|---|
| `permanent_id` | Immutable security identifier read as a string |
| `date` | Trading-close date, unique within security |
| `ret` | Decimal regular simple return |
| `dlret` | Separate decimal delisting return when not already included |
| `delisted` | Explicit delisting-event flag |
| `market_cap` | Observed closing capitalization in consistent units |
| `exchange_code` | Provider exchange classification |
| `share_code` | Provider ordinary-share classification |

Classification intervals are left-closed and right-open. Both effective dates and publication dates constrain availability. Fundamentals enter only after the actual disclosure date. Missing release dates are not replaced by an assumed lag.

The WRDS adapter in `src/datasets/wrds.py` streams CRSP security histories, attaches delisting events, constructs point-in-time classifications, links Compustat disclosures, and writes canonical tables for the separated-bundle builder.

## 🇨🇳 China and cross-market route

The China route uses Tushare data and local CNY benchmarks. The download and conversion path includes:

```text
raw request cache
  -> stock, calendar, price, adjustment, capitalization, disclosure,
     classification, and SHIBOR tables
  -> point-in-time stock/classification/disclosure tables
  -> donor/test A-share portfolios and local factors
  -> China training/validation estimation
  -> common-coordinate US-to-China diagnostics
```

The main specification covers mainland ordinary A shares on declared boards and excludes B shares. The separate BSE configuration is a robustness analysis. The China benchmark uses local donor-only market, size, value, momentum, and SHIBOR risk-free inputs; US factors are not inserted into the local benchmark.

DuckDB performs large joins and external sorting. Tushare credentials are read from the environment. Request permission failures remain explicit, and the repository does not redistribute downloaded market histories.

Cross-market transfer uses common coordinates and a refit of raw target returns. It is exploratory because market structure, data coverage, and development use differ from the main held-out design.

## ⏱️ Information timing

| Object | Availability rule |
|---|---|
| Daily return | At the corresponding market close |
| Rolling operator | Fitted only from observations available through the checkpoint |
| Coefficient forecast | Uses prior coefficient observations only |
| Functional basis | Learned on the training period and then frozen |
| Classification | Effective and publicly available at the information date |
| Fundamental | Available only after the actual publication date |
| Market-cap weight | Uses the declared prior observation, never the realized future cap |
| Pricing beta | Uses preceding calendar observations |
| Pricing state | Lagged one calendar month |
| Test evaluation | Requires an explicit evaluation label and permission path |

Dropped dates are not bridged as if they were adjacent observations. A missing calendar month remains a gap rather than being silently skipped.

## 📐 Units and conventions

- Returns are decimal simple returns.
- Provider percent returns are divided by 100 exactly once.
- Long-short factor payoffs are already excess-style payoffs.
- Matrix coefficients use target rows and source columns.
- Coefficients use column-major vectorization.
- Monthly labels use a monthly period index or a canonical month-end timestamp.
- Currency units remain route-specific unless an explicit coordinate map is
applied.

## 🧹 Missingness and failure handling

The code treats missingness as scientific information:

- incomplete daily coverage can invalidate a monthly portfolio observation;
- missing delisting returns are not replaced by a guessed penalty;
- unavailable benchmark inputs withhold that comparison;
- failed numerical fits are recorded rather than dropped from denominators;
- gapped common samples can withhold formal paired inference;
- nonfinite values cause explicit failure where a finite contract is required.

No unavailable method is substituted by a differently defined internal method under the same label.

## 📦 Output structure

A registered run is organized by stage:

```text
<run_root>/
  calibration/
  estimation/P/
  estimation/S/
  estimation/P49/
  estimation/China/
  simulation/
  bootstrap/
  transfer/
  publication/
```

An estimation route may contain:

| Output | Interpretation |
|---|---|
| `configuration.json` | Resolved scientific settings |
| `summary.json` | Passage labels, dimensions, samples, and route status |
| `data_quality_audit.json` | Missingness and applied data policy |
| `operator_path.npz` | Complete measured operators and related arrays |
| `ridge_selection.csv` | Chronological ridge-selection diagnostics |
| `dimension_spectrum.npz` | Metric-scaled singular spectrum |
| `branch_dimension_manifest.csv` | Feasible and executed candidate dimensions |
| `functional_k*.csv` | Candidate representation diagnostics |
| `economic_messages.csv` | Full and compressed mechanism messages |
| `pricing/<model>/` | Model-specific fitted and evaluated pricing objects |
| `pricing_audit/` | Common samples, availability, paired losses, Euler and omission evidence |
| `conditional_inference.json` | Conditional uncertainty with declared scope |

Simulation and bootstrap roots contain addressable replicate records, failure status, summaries, and resource information. Generated output is run evidence, not source documentation.

## ⚖️ Data rights and redistribution

| Component | Repository treatment |
|---|---|
| Original project code | MIT license |
| Kenneth French public files | Retrieved under provider terms |
| CRSP, Compustat, WRDS | Not redistributed; provider agreement required |
| Tushare histories | Not redistributed; account permission required |
| Optional external benchmark data | User must verify source terms |
| Generated results | May inherit restrictions from underlying data |

Do not include credentials, raw licensed histories, local caches, or generated market results containing restricted information.

## ⚠️ Scientific limitations

### Measurement

- The operator is a predictive return interaction, not a causal economic
network.
- Rolling coefficients and coefficient news contain estimation error.
- The finite-horizon functional is one declared target; preservation need not
generalize to other functions.
- Numerical rank and selected dimension depend on the specified metric,
tolerance, training sample, and candidate grid.

### Pricing

- Low representation loss does not imply pricing sufficiency.
- Pricing comparisons are conditional on the declared donor/test assets,
payoff menu, history rules, and common sample.
- A missing or rank-deficient comparison is not evidence of equivalence.
- Conditional inference does not automatically include every upstream
estimation choice; full-chain bootstrap results have a different scope.

### Data

- Public portfolios overlap in constituent securities.
- Historical public files may be revised and are not real-time vintages.
- Licensed data availability and provider fields can differ across accounts.
- China classifications, suspensions, delistings, and disclosure coverage can
limit comparability with US routes.

### Transfer and external validity

- Cross-market coordinate alignment relies on declared common objects and
units.
- China and historical transfer analyses are exploratory.
- Results outside the studied markets, periods, assets, and functionals have
not been established by this repository.

### Computation

- Full simulations and bootstraps are resource intensive.
- Floating-point backend, process scheduling, and optional dependencies can
affect runtime and bitwise output.
- A passing test suite validates stated software contracts only; it is not a
proof of all mathematical claims or independent reproduction of the paper.

## ✅ Reporting discipline

When using this repository, report:

1. the route and configuration;
2. the data source and lawful access conditions;
3. the exact training, validation, and evaluation calendars;
4. the selected or unavailable dimension status;
5. the comparison-specific common sample;
6. failed and unavailable cases;
7. whether uncertainty is conditional or full-chain;
8. whether the result is confirmatory, sensitivity, or exploratory evidence.

This information is necessary to interpret a generated number as scientific evidence rather than as an isolated software output.
