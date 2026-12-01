# Functional Compression of Time-Varying Industry Interactions

> **Open-source experimental code for the paper _Functional Compression of Time-Varying Industry Interactions: Return Propagation and Asset Pricing_ by Jiyu Mo and Dongyang Kuang.**

The public release is hosted at [SrarrySky/Industry-Interaction-Compression-and-Asset-Pricing](https://github.com/SrarrySky/Industry-Interaction-Compression-and-Asset-Pricing).

This repository implements a sequential empirical design for measuring time-varying financial interactions, compressing operator news in directions that preserve a prespecified propagation functional, and testing whether the retained information remains useful for economic interpretation and asset pricing. It is research software: successful execution is evidence that a computation completed, not proof that a scientific hypothesis is true.

## 💡 Core idea

![Core idea: functional compression and portfolio synthesis](docs/assets/CoreIdea.jpg)

_A fixed training basis targets return-propagation sensitivity in a high-dimensional industry interaction operator. A separate pricing analysis tests the retained news and examines the directions left out._

The implementation starts from rolling industry-return operators. It defines coefficient news relative to a past-only forecast, evaluates the sensitivity of a finite-horizon propagation functional, and learns a fixed basis from the training period. Retained and omitted news then enter separate representation, mechanism, pricing, and transfer analyses.

In market Validation, the functional screen selects 12 of 144 directions in public US portfolios (P), 83 of 144 in security-separated US portfolios (S), and 4 of 144 in China. The 49-industry route (P-49) has no passing dimension. US-trained bases also meet both functional tolerances in China when evaluated at their source-selected dimensions in common coordinates. Adding retained news to conventional factors yields no consistent pricing gain, and the paper leaves the economic cost of omission unresolved.

To understand the argument, start with [methods and implementation](docs/METHODS_AND_IMPLEMENTATION.md). To rerun it, follow [data preparation](data/README.md) and the [reproducibility guide](docs/REPRODUCIBILITY.md). To locate a result or implementation, use the [paper-to-code and results map](docs/PAPER_TO_CODE.md#paper-results-locator).

## 🧭 Research framework

![Research framework: operator measurement, compression, and sequential gates](docs/assets/FrameWork.jpg)

_The empirical pipeline separates operator measurement, functional compression, and three sequential sufficiency gates. The dimensions of the operator, functional, economic, and pricing objects are not assumed to be equal._

### Three evidence gates

1. **Representation** — does a fixed training basis preserve sensitivity and finite-function changes on held-out observations?
2. **Mechanism** — does the compressed message retain its relationship with the separately constructed economic benchmark?
3. **Pricing and omission** — does retained news preserve pricing performance, and how large could the cost of excluding the remaining directions be?

These gates are reported separately. Passing one gate does not imply passage of the others.

## 🚀 Quick start

From the repository root, create an isolated Python environment and install the project with development dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,tushare]"
```

Run the source checks and a synthetic demonstration that does not require licensed market data:

```powershell
python -m ruff check src scripts tests
python -m pytest -q
python -m src demo --output artifacts/demo
```

The demo verifies the computational path on generated data. It does not reproduce a paper table or establish an empirical claim.

## 🧩 Implementation at a glance

```text
daily returns
  -> rolling ridge VAR operators
  -> past-only coefficient-news forecast errors
  -> finite-horizon functional gradients
  -> training covariance metric and fixed sensitivity basis
  -> held-out representation gates
  -> economic bridge, pricing comparisons, omitted-complement tests
  -> fitted-model resampling and cross-market transfer
  -> canonical tables and figures
```

| Step | Main implementation | Scientific output |
|---|---|---|
| Operator measurement | `src/models/operators.py` | Monthly operators, diagnostics, coefficient news |
| Dimension and basis learning | `src/models/dimension_search.py`, `src/models/operators.py` | Spectrum, numerical rank, candidate dimensions, fixed basis |
| Sequential experiment | `src/experiments/pipeline.py` | Representation decisions and downstream analysis inputs |
| Economic benchmark | `src/models/equilibrium.py`, `src/experiments/economic_full.py` | Exact simulated economy and economic loading evidence |
| Pricing and omission | `src/models/pricing.py`, `src/experiments/pricing_audit.py` | Paired pricing losses, Euler diagnostics, complement evidence |
| Uncertainty | `src/experiments/inference.py`, `src/experiments/bootstrap_pipeline.py` | Conditional intervals and full-chain bootstrap summaries |
| Cross-market transfer | `src/equities/transfer.py`, `src/experiments/transfer_matrix.py` | Common-coordinate transfer diagnostics |
| Publication output | `src/publication/` | Canonical CSV, LaTeX, and figure inputs |

## 🗂️ Repository map

| Path | Purpose |
|---|---|
| `src/models/` | Operators, representations, benchmarks, equilibrium, and pricing estimators |
| `src/experiments/` | Calibration, pipeline orchestration, simulation, inference, and transfer experiments |
| `src/datasets/` | Public, WRDS, Tushare, and point-in-time data adapters |
| `src/equities/` | Security-separated portfolios and cross-market construction |
| `src/publication/` | Evidence extraction, canonical tables, and figures |
| `configs/` | Scientific settings and the registered stage graph |
| [`data/README.md`](data/README.md) | Data formats, local layout, download/preparation commands, and access restrictions; no data are distributed |
| `scripts/` | Staged runner, protocol audit, input construction, and result export |
| `tests/` | Numerical identities, chronology checks, failure modes, and workflow tests |
| `docs/` | Four focused research-software documents |

## 📚 Documentation

| Document | What it answers |
|---|---|
| [🧮 Methods and implementation](docs/METHODS_AND_IMPLEMENTATION.md) | What is computed, why each step exists, and how the algorithms are implemented |
| [🔗 Paper-to-code map](docs/PAPER_TO_CODE.md) | Where each paper component appears in code, configuration, execution, and output |
| [🔁 Reproducibility](docs/REPRODUCIBILITY.md) | How to install, check, plan, execute, resume, audit, and export the experiment |
| [🗃️ Data and limitations](docs/DATA_AND_LIMITATIONS.md) | Data routes, point-in-time rules, access conditions, output interpretation, and boundaries |

## 🧪 Experiment routes

| Route | Input design | Role |
|---|---|---|
| `P` | Public US portfolios with overlapping underlying securities | Main public-data measurement route |
| `S` | Security-separated US donor and test portfolios | Stronger asset-separation route |
| `P49` | Forty-nine US industries | Larger-operator sensitivity route |
| `China` | A-share donor/test portfolios with local CNY factors | Exploratory cross-market route |
| `S0`–`S7` | Generated measurement worlds | Operator and compression recovery |
| `E0`–`E7` | Generated exchange economies | Economic loading and pricing benchmark |

The licensed security histories required by `S` and `China` are not distributed. The public route can be constructed from the Kenneth R. French Data Library. See the dedicated [data directory guide](data/README.md) for exact schemas, provider files, local paths, and download or conversion commands. The public repository contains only that README under `data/`; all data files remain local.

## 🗃️ Data availability

No raw, processed, cached, or generated market data are included in the public repository. The [`data/README.md`](data/README.md) file documents:

- public French portfolio downloads and canonical output files;
- required WRDS/CRSP/Compustat fields for the security-separated US route;
- required Tushare endpoints and fields for the China route;
- canonical CSV schemas, units, date conventions, and missing-data rules;
- local validation, licensing boundaries, and files that must never be uploaded.

The `.gitignore` policy permits only `data/README.md` under the data directory.

## 🔁 Registered reproduction workflow

The registered runner reads `configs/registered_runs.yaml`, checks required inputs, resolves dependencies, and writes every stage below one run root.

```powershell
$RunRoot = "artifacts/paper_run"
python scripts/run_registered.py --output $RunRoot
python scripts/run_registered.py --output $RunRoot --resume --execute --stage calibration
python scripts/run_registered.py --output $RunRoot --resume --execute --stage estimation
python scripts/run_registered.py --output $RunRoot --resume --execute --stage supplement
python scripts/run_registered.py --output $RunRoot --resume --execute --stage simulation
python scripts/run_registered.py --output $RunRoot --resume --execute --stage bootstrap
python scripts/run_registered.py --output $RunRoot --resume --execute --stage transfer
python scripts/run_registered.py --output $RunRoot --resume --execute --stage publication
```

`--resume` continues addressable checkpoints and skips completed jobs. The public-only path uses `--only P P49` after preparing the public bundle. The supplementary stage supplies reported S endpoints and the eligibility comparisons. Follow the [paper asset export commands](docs/REPRODUCIBILITY.md#export-the-paper-assets) to regenerate the displayed panels and derived tables.

## 📦 Evidence produced by a run

An estimation route writes the resolved configuration, data-quality audit, operator path, dimension spectrum, representation diagnostics, pricing models, comparison-specific samples, conditional inference, and availability ledgers. Simulation and bootstrap stages retain replicate status, failures, summaries, and the inputs needed by publication reporting. Generated evidence belongs in the selected run root and is not committed to `docs/`.

## ⚠️ Interpretation boundaries

- The rolling return operator is a predictive measurement object, not a
structural production network.
- A low-dimensional functional basis is not automatically a low-dimensional
pricing model.
- Public portfolios overlap in their underlying securities; the `P` route is
not a donor/test separation design.
- China and historical transfer analyses are explicitly exploratory.
- Missing benchmarks, failed fits, and insufficient samples remain explicit;
they are not replaced by differently defined proxies.
- Reproducibility depends on lawful access to restricted data and adequate
computation. The repository does not claim independent reproduction.

## 🤝 Citation, license, and contribution

Use [CITATION.cff](CITATION.cff) for citation metadata and cite the accompanying paper when its public bibliographic record is available. Original code is released under the [MIT License](LICENSE); data providers and third-party components retain their own terms. See [CONTRIBUTING.md](CONTRIBUTING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before contributing or redistributing derived artifacts.
