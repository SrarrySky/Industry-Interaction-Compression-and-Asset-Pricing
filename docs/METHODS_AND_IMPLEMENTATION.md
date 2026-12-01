# 🧮 Methods and Implementation

> **Purpose.** This page explains the mathematical objects, statistical sequence, and concrete implementation choices used by the accompanying experimental code. It describes what the software computes; it does not turn numerical evidence into a theoretical guarantee.

**Navigation:** [README](../README.md) · [Paper-to-code](PAPER_TO_CODE.md) · [Reproducibility](REPRODUCIBILITY.md) · [Data and limitations](DATA_AND_LIMITATIONS.md)

## 🎯 Scientific question

The exchange-economy model links changes in fundamental interactions to consumption and marginal utility. The empirical analysis substitutes a measurable return-propagation functional and learns directions that preserve its response to coefficient news. The simulations provide a setting with known fundamental loadings, while security-separated portfolios, common-sample pricing comparisons and cross-market transfer probe distinct empirical implications. The paper finds compression useful for describing propagation, with the pricing value of retained news and the economic cost of omission still unresolved.

The paper asks whether high-dimensional, time-varying financial interactions can be summarized by a small fixed basis when the target is a specific economic functional rather than reconstruction of every operator coefficient. The code therefore keeps four dimensions conceptually separate:

| Dimension | Meaning |
|---|---|
| `d_op` | Degrees of freedom in the measured time-varying operator |
| `d_fun` | Directions needed to preserve the chosen propagation functional |
| `d_econ` | Directions associated with the external economic benchmark |
| `d_price` | Directions supported by the pricing and omission design |

No equality among these dimensions is imposed.

## 🔤 Notation-to-code dictionary

| Paper object | Code object | Meaning |
|---|---|---|
| `r_t` | daily/monthly return frames | Industry or portfolio simple returns |
| `A_t` | `OperatorPath.coefficients` | Rolling predictive interaction operator |
| `a_t = vec(A_t)` | `vec(matrix)` | Column-major coefficient vector |
| `u_t` | `NewsPath.news` | Coefficient realization minus its past-only forecast |
| `H(A,y,w)` | `propagation_value_gradient` | Discounted finite-horizon signed propagation |
| `g_t` | returned gradient | Sensitivity of `H` to operator coefficients |
| `Omega` | `Scale.covariance` | Regularized metric for coefficient news |
| `V_k` | `Directions.basis[:, :k]` | First `k` learned sensitivity directions |
| retained news | projected operator factors | Coordinates preserved by `V_k` |
| complement news | `fixed_complement` output | Prespecified omitted directions |

Arrays use decimal returns. Operator coefficients are vectorized in Fortran order, so target rows and source columns match the paper's matrix convention.

## 1️⃣ Sequential operator measurement

The main measurement routine is implemented in `src/models/operators.py::fit_monthly_operators` and orchestrated by `src/experiments/pipeline.py::run_analysis`.

1. Daily industry returns are centered and scaled using information available
through the training period.
2. For each monthly checkpoint, the code selects valid adjacent trading-day
pairs and fits a rolling ridge VAR.
3. Ridge strength is chosen on chronological training folds. The intercept is
not penalized.
4. Complete coefficient matrices are retained before any compression.
5. Stability, missingness, and nonfinite propagation are recorded as
diagnostics rather than silently clipped away.

The measured operator is predictive. It should not be interpreted as a structural production network or a causal input-output matrix.

## 2️⃣ Coefficient news

`src/models/operators.py::coefficient_news` forms operator news from the difference between the realized coefficient vector and a forecast based only on past coefficient observations. The primary forecast combines a coordinatewise historical autoregression with a random-walk prediction.

This definition differs from a raw first difference:

```text
operator news = realized coefficient vector - past-only forecast
```

The information cutoff is enforced before the current coefficient realization is scored. Estimated news can include measurement error from the rolling VAR.

## 3️⃣ Functional sensitivity

The prespecified finite-horizon functional is

\[ H(A,y,w)=\sum_{h=1}^{H}\delta^h w^\top A^h y. \]

`src/models/operators.py::propagation_value_gradient` evaluates both the functional and its exact adjoint gradient. The default experiment uses a 22-trading-day horizon and unit discounting. The function is signed: positive and negative propagation contributions are not replaced by absolute values.

The gradient identifies coefficient perturbations that matter locally for this particular functional. A direction that is small for `H` may still matter for a different target.

## 4️⃣ Metric, spectrum, and fixed basis

The learning stage is split across:

- `src/models/operators.py::covariance_scale`;
- `src/models/operators.py::learn_directions`;
- `src/models/dimension_search.py`.

Training news defines a positive-definite metric combining sample covariance, its diagonal, and a trace-scaled ridge. Gradients are scaled in the dual metric, and an uncentered singular-value decomposition yields candidate directions. The basis is frozen after training.

For each route, the executed integer grid is bounded by

```text
min(configured cap, coefficient dimension, training-gradient count, numerical rank).
```

The code records the reason for truncation. It does not pad unavailable directions from a numerical null space.

## 5️⃣ Held-out representation gates

Each candidate dimension is evaluated on held-out observations using two distinct criteria:

- a conditional upper bound for sensitivity loss;
- relative root-mean-square error in the finite functional change.

The selected dimension is the smallest candidate satisfying both declared thresholds. If no candidate passes, the scientific selection remains missing. A nearest candidate may be used for diagnostics, but it is not relabeled as a successful representation.

The main diagnostics are written by `src/experiments/functional_audit.py` and the central pipeline. Controls include operator PCA, return PCA, whitened-news PCA, RP-PCA, direct messages, predetermined response components, random subspaces, static operators, and annual basis updates.

## 6️⃣ Economic benchmark and mechanism bridge

The economic benchmark is implemented in `src/models/equilibrium.py`. It constructs exact simulated exchange economies with positive stochastic discount factors, market-clearing checks, and known economic loadings. The E0–E7 designs are executed by `src/experiments/economic_full.py` and related simulation routines.

`src/experiments/mechanism.py` estimates a low-degree-of-freedom bridge between the financial message and separately constructed economic targets. The bridge uses frozen controls and explicit sample support. It is evidence about a specified mechanism proxy, not a general causal identification result.

## 7️⃣ Sequential pricing implementation

Pricing code is concentrated in `src/models/pricing.py` and `src/experiments/pricing_audit.py`.

For each evaluation month:

1. test-asset betas use only preceding calendar observations;
2. donor assets estimate prices of risk or SDF coefficients;
3. the risk-free payoff anchors the SDF normalization when required;
4. realized test-asset errors are evaluated out of sample;
5. model comparisons are restricted to a common asset-month sample;
6. availability and identification failures remain visible.

`pricing_loss` squares each asset's time-averaged pricing error before averaging across assets. It is not the same quantity as realized-return forecast RMSE. Euler comparisons use a declared noncentered payoff second moment.

Implemented competitors include Fama–French factors, momentum, PCA-type representations, connectedness controls, donor shrinkage, IPCA, KNS, mimicking portfolios, and external benchmarks when an explicit data contract is supplied. Unavailable methods are never silently replaced by an internal proxy under the original method name.

## 8️⃣ Omitted-complement analysis

Compression creates both retained and omitted coordinates. The omitted side is tested rather than assumed harmless.

- `fixed_complement` selects prespecified complement directions.
- `h3_fullnews_audit` compares complete-news and compressed pricing paths.
- simultaneous alpha and max-statistic procedures control the declared family.
- unattainable mimicking constraints and missing common samples are explicit
outcomes.

Passing a retained-news comparison does not by itself establish that all omitted information is economically irrelevant.

## 9️⃣ Inference and resampling

`src/experiments/inference.py` contains conditional HAC, Wald, equivalence, noninferiority, multiplicity, and moving-block procedures. `src/experiments/bootstrap_pipeline.py` reruns the fitted measurement and pricing chain inside addressable bootstrap replicates.

Random streams are indexed by seed and replicate address, so scheduling order does not define the draw. Failed replicates remain in denominators where the procedure requires them. Conditional intervals and full-chain intervals are labeled separately because they answer different questions.

## 🔟 Cross-market coordinates and transfer

`src/models/representation.py` defines affine coordinate maps for operators, news, gradients, covariance metrics, and function weights. The transformations are designed to preserve the scalar functional when the supplied maps are valid.

`src/equities/transfer.py::common_refit_transfer` refits raw target returns in frozen US units, relearns the common function, and evaluates a fixed source basis on China validation data. `src/experiments/transfer_matrix.py` supplies the historical source-target matrix used only as an exploratory diagnostic.

## 🧪 Synthetic designs

`src/experiments/simulation.py` defines S0–S7 measured worlds, including static, low-rank, rotating, common-factor, and matched-spectrum counterexamples. `src/models/equilibrium.py` and `src/experiments/economic_full.py` define E0–E7 economic worlds. These designs separate:

- known truth from estimated recovery;
- functional dimension from global operator variation;
- matched eigenvalues from nonnormal propagation geometry;
- exact economic loading from financial proxy measurement.

## 🧱 Implementation boundaries

- No compression step modifies the complete fitted operator path.
- Missing dates and unavailable comparisons are not imputed into success.
- Test labels and historical-data opt-ins are enforced by the experiment
protocol rather than inferred from directory names.
- Numerical tests verify identities and chronology within their stated scope;
they do not prove universal correctness or empirical validity.
- Generated tables and figures are derived from saved evidence by
`src/publication/`, not entered manually.

For the exact path from manuscript sections to code and outputs, continue to [PAPER_TO_CODE.md](PAPER_TO_CODE.md).
