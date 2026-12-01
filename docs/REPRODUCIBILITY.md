# 🔁 Reproducibility Guide

> **Purpose.** This page gives an executable route from a fresh checkout to synthetic validation, registered experiment planning, staged execution, auditing, and publication export. Commands use PowerShell unless marked otherwise.

**Navigation:** [README](../README.md) · [Methods and implementation](METHODS_AND_IMPLEMENTATION.md) · [Paper-to-code](PAPER_TO_CODE.md) · [Data and limitations](DATA_AND_LIMITATIONS.md)

## 🎚️ Reproduction levels

| Level | Data requirement | Goal |
|---|---|---|
| Source check | None | Parse, lint, and run automated tests |
| Synthetic demo | None | Exercise operator measurement and compression on generated data |
| Public route | Public French files | Rebuild and run the overlapping-portfolio experiment |
| Full paper workflow | Public plus authorized security histories | Execute all registered routes, simulations, bootstraps, transfers, and exports |

The synthetic demo is an implementation check. The public route does not replicate the security-separated design. Full reproduction depends on lawful access to restricted inputs.

## 1️⃣ Environment setup

Requirements:

- Python 3.12 or newer;
- a NumPy/SciPy-compatible BLAS and LAPACK backend;
- sufficient memory and disk for selected stages;
- DuckDB and Tushare for China data conversion;
- provider credentials and permissions for restricted data routes.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,tushare]"
```

Prevent nested numerical threading when process workers are enabled:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

## 2️⃣ Source and synthetic checks

```powershell
python -m ruff check src scripts tests
python -m pytest -q
python -m src demo --output artifacts/demo
python -m src simulate `
  --config configs/simulation_smoke.yaml `
  --mode measured `
  --output artifacts/smoke
```

Success means that the commands terminate normally and create the declared synthetic outputs. It does not establish empirical validity.

## 3️⃣ Input layout

The registered graph expects processed bundles at these locations:

```text
data/
  canonical/                       # public US route
    manifest.json
  separated/                       # authorized US security-separated route
    manifest.json
  separated/ashare_2007_2025/      # authorized China route
    manifest.json
```

Input construction and exact schemas are documented in [data/README.md](../data/README.md), with scientific boundaries summarized in [DATA_AND_LIMITATIONS.md](DATA_AND_LIMITATIONS.md). The registered analysis graph does not download or rebuild market data; it treats the prepared bundles as inputs.

## 4️⃣ Public-data construction

The public route can be downloaded and canonicalized with:

```powershell
python -m src download --config configs/public.yaml
```

The command downloads declared files from the Kenneth R. French Data Library, parses the required blocks, converts percent values to decimal returns, aligns the risk-free series, and writes `data/canonical`.

## 5️⃣ Licensed US construction

The repository supplies a streaming CRSP/Compustat adapter but does not supply the source histories:

```powershell
python scripts/build_wrds_inputs.py --help
python -m src build-wrds --help
```

Follow the [WRDS export and conversion recipe](../data/README.md#convert-wrds-exports) for the exact fields, paths, and commands. Confirm provider field definitions and units before execution.

## 6️⃣ China construction

China preparation is staged so downloads and out-of-core conversion can resume:

```powershell
python -m src preflight-china --config configs/china.yaml
python -m src download-china --config configs/china.yaml
python -m src build-china --config configs/china.yaml
python -m src build-china-bundle --config configs/china.yaml
```

The Tushare token is read from the configured environment variable and must not be stored in configuration, logs, or committed files.

## 7️⃣ Plan the registered graph

Choose one run root and ask the runner to validate inputs and resolve the job graph without launching scientific jobs:

```powershell
$RunRoot = "artifacts/paper_run"
python scripts/run_registered.py --output $RunRoot
python scripts/run_registered.py --output $RunRoot --list-stages
```

The stage list contains calibration, estimation, supplement, simulation, bootstrap, transfer, historical transfer, publication, and manuscript asset installation. Planning reports missing inputs before expensive work begins.

## 8️⃣ Execute the main stages

For public US results, prepare the public bundle and run the two public jobs. The runner includes their calibration dependency. Use the same run root to continue with the other routes later.

```powershell
python scripts/run_registered.py --output $RunRoot --only P P49
python scripts/run_registered.py --output $RunRoot --resume --execute --only P P49
python scripts/export_results.py --results "$RunRoot/estimation/P" --output "$RunRoot/publication/P"
```

For the full paper workflow, prepare all three bundles and run one top-level stage at a time.

```powershell
python scripts/run_registered.py --output $RunRoot --resume --execute --stage calibration
python scripts/run_registered.py --output $RunRoot --resume --execute --stage estimation
python scripts/run_registered.py --output $RunRoot --resume --execute --stage supplement
python scripts/run_registered.py --output $RunRoot --resume --execute --stage simulation
python scripts/run_registered.py --output $RunRoot --resume --execute --stage bootstrap
python scripts/run_registered.py --output $RunRoot --resume --execute --stage transfer
python scripts/run_registered.py --output $RunRoot --resume --execute --stage publication
```

The supplement stage reruns all four routes under the appendix eligibility rules. Its S outputs supply reported pricing intervals, Euler distances, rank diagnostics, shrinkage comparisons, and omission bounds.

The historical US–China matrix uses periods previously examined during development. It requires an explicit exploratory opt-in:

```powershell
python scripts/run_registered.py --output $RunRoot --resume --execute `
  --stage historical_transfer --include-historical-test-use
```

## 9️⃣ Stage dependencies and outputs

| Stage | Main jobs | Principal output |
|---|---|---|
| Calibration | conditional pricing calibration | `calibration/conditional_pricing` |
| Estimation | `P`, `S`, `P49`, `China` | `estimation/<route>` |
| Supplement | four isolated sensitivity routes | `supplement/<route>` |
| Simulation | measured and economic worlds | `simulation/` |
| Bootstrap | four full-chain resampling routes | `bootstrap/<route>` |
| Transfer | US-to-China common refits | `transfer/` |
| Publication | canonical export | `publication/canonical` |

The estimation jobs depend on calibration. Bootstrap jobs depend on their corresponding estimation route. Transfer jobs depend on both source and China estimation. Publication waits for all required evidence producers.

## 🔄 Resume behavior

`--resume` is the normal recovery mechanism.

- completed jobs are skipped;
- simulation, calibration, and bootstrap continue missing addressable units;
- interrupted jobs with supported checkpoints keep their partial output;
- failed units retain their failure status and traceback;
- unrelated files under the run root are left untouched.

Do not merge two independently started run roots by hand. Their status files and replicate addresses may describe different scientific executions.

## 🔍 Audit completed routes

```powershell
python scripts/audit_protocol.py `
  --run P=$RunRoot/estimation/P `
  --run S=$RunRoot/estimation/S `
  --run P49=$RunRoot/estimation/P49 `
  --run China=$RunRoot/estimation/China `
  --output $RunRoot/audit --strict
```

The audit checks required artifacts, candidate-grid coverage, passage labels, and numerical contracts. A passed audit confirms internal consistency within the implemented protocol; it is not external replication.

## 📊 Export tables and figures

The registered publication stage reads saved evidence without refitting models:

```powershell
python scripts/run_registered.py --output $RunRoot --resume --execute --stage publication
```

For a single route, use the generic exporter:

```powershell
python scripts/export_results.py `
  --results $RunRoot/estimation/P `
  --simulation $RunRoot/simulation/measured_full `
  --output $RunRoot/publication/P
```

Canonical tables and figures are generated from saved CSV/JSON/NPZ evidence. Do not enter paper-facing numerical results manually.

### Export the paper assets

After estimation, supplement, simulation, calibration, bootstrap and transfer have produced the required evidence, run the following from the repository root. Use a fresh `$Paper` directory for each export.

```powershell
$Paper = "$RunRoot/publication/paper"
python scripts/paper/build_evidence_snapshot.py --run-root $RunRoot --output "$Paper/main"
python scripts/paper/plot_supplement_evidence.py --run-root $RunRoot --evidence "$Paper/main" --output "$Paper/supplement/figures"
python scripts/paper/plot_companion_panels.py --run-root $RunRoot --evidence "$Paper/main" --output "$Paper/figures"
python scripts/paper/plot_mechanism_evidence.py --run-root $RunRoot --evidence "$Paper/main" --output "$Paper/figures"
python scripts/paper/build_bootstrap_evidence.py --run-root $RunRoot --output "$Paper/bootstrap" --paper-sample
python scripts/paper/plot_partial_results.py --snapshot "$Paper/bootstrap/summary.json" --output "$Paper/figures/partial_bootstrap"
python scripts/paper/build_detailed_results.py --run-root $RunRoot --bootstrap-snapshot "$Paper/bootstrap/summary.json" --output "$Paper/details"
```

The registered publication stage produces a separate general-purpose export. Use the [results locator](PAPER_TO_CODE.md#paper-results-locator) to match regenerated panels and tables to the paper and to compare inline manuscript tables with experiment files. The public code release supplies experiment and figure-panel generation. Manuscript LaTeX assembly lives with the paper.

The paper’s P-49 resampling tables summarize 246 completed draws, with 157 passing. The `--paper-sample` option requires the exact included draw addresses and all 500 completed draws for each of P, S and China. To summarize all available checkpoints from a new campaign, run the export without that option into a separate directory. Additional draws can change denominators and quantiles. The original P-49 campaign had two failed draws outside the included sample.

Compare full-precision CSV or JSON values before rounding to the paper’s display precision. Match data coverage, phase, common assets and months, selected or fallback dimension, loss units, and the scope of uncertainty. Provider revisions or different numerical backends can change numerical results.

## 🎲 Randomness and parallel execution

- The main seed is declared in configuration or job arguments.
- Replicates use addressable child streams, so completion order does not choose
the random draw.
- Independent jobs may run concurrently.
- BLAS threads should remain at one when process-level parallelism is active.
- Floating-point reductions and optional backends can prevent bitwise agreement
across machines even when the scientific procedure is unchanged.

## ✅ Scientific success criteria

Command success and scientific passage are different:

| Layer | Criterion |
|---|---|
| Process | Command exits normally and required artifacts exist |
| Representation | Both held-out functional criteria pass |
| Pricing comparison | Models share the declared finite asset-month sample |
| Identification | Required design rank and constraints are satisfied |
| Omission | Complete-news and complement procedures meet their declared bounds |
| Calibration | Generated-estimator procedure satisfies its registered calibration rule |

Unavailable evidence must remain unavailable. It must not be converted to a zero, imputed statistic, or successful claim.

## 🧯 Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Missing bundle manifest | Data preparation incomplete or wrong path | Rebuild the relevant bundle and rerun planning |
| DuckDB import error | China optional dependency absent | Install `.[tushare]` |
| Memory pressure | Too many workers or large route | Reduce process workers and run one stage at a time |
| Output already exists | A nonresumable job owns that destination | Inspect the failure, choose a fresh destination, or use the registered runner |
| Empty comparison sample | Models do not share legal months/assets | Inspect the availability ledger; do not force alignment |
| No selected dimension | Held-out gates did not pass | Report non-passage; use diagnostics only with the fallback label |
| Interrupted bootstrap | Process stopped before all addresses completed | Rerun the same stage with `--resume` |

## ☑️ Reproduction checklist

- [ ] Create an isolated environment.
- [ ] Run lint, tests, and the synthetic demo.
- [ ] Confirm lawful access and required data fields.
- [ ] Construct the intended canonical bundles.
- [ ] Set numerical libraries to one thread per worker.
- [ ] Plan the graph and resolve every missing input.
- [ ] Run calibration before estimation.
- [ ] Keep route outputs under one run root.
- [ ] Preserve failures and unavailable comparisons.
- [ ] Audit completed estimation routes.
- [ ] Export tables and figures from saved evidence only.
- [ ] Label historical transfer and other development-period analyses exploratory.
