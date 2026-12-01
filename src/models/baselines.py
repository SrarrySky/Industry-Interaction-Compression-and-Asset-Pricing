"""Auditable past-information benchmarks and donor mimicking portfolios.

Named methods are implemented only when their inputs and defining estimators
are available. The registry distinguishes an exact method, a stated variant,
and an unavailable comparison. In particular, industry-return GFEVD is not
marketed as DNI or Dynamic Network Risk, and ridge SDF is not claimed to be
the exact Kozak--Nagel--Santosh Bayesian characteristic-portfolio estimator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .pricing import (
    PricingConfig,
    PricingResult,
    evaluate_pricing,
    monthly_frame,
    shrink_second_moment,
)

BASELINE_REGISTRY: dict[str, dict[str, str]] = {
    "ff3": {
        "status": "implemented",
        "method": "Fama-French supplied monthly Mkt-RF, SMB, HML",
        "source": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    },
    "ff5_mom": {
        "status": "implemented",
        "method": "Fama-French supplied monthly Mkt-RF, SMB, HML, RMW, CMA and MOM",
        "source": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    },
    "operator_pca": {
        "status": "implemented",
        "method": "past-only centered operator-innovation covariance, fixed input units",
        "source": "design section 11",
    },
    "return_pca": {
        "status": "implemented",
        "method": "past-only donor-return centered covariance; future realizations projected on past loadings",
        "source": "Bai (2003); design section 11",
    },
    "rp_pca": {
        "status": "implemented_variant",
        "method": "eigenvectors of E[RR'] + gamma E[R]E[R]'; gamma frozen before Test; past-only donor fits",
        "source": "Lettau and Pelger (2020), https://doi.org/10.1093/rfs/hhaa020",
    },
    "ridge_return_sdf": {
        "status": "implemented_variant",
        "method": "all donor excess returns as factors; normalized moment-GMM ridge SDF; exact RF anchor",
        "source": "KNS motivates high-dimensional shrinkage but this is not their characteristic-portfolio Bayesian prior",
    },
    "dy_gfevd": {
        "status": "implemented",
        "method": "Pesaran-Shin generalized FEVD and row-normalized DY connectedness, finite-horizon VAR",
        "source": "https://doi.org/10.1016/j.jeconom.2014.04.012",
    },
    "dni": {
        "status": "blocked",
        "method": "Not replaced by graph spectral or centrality proxies",
        "source": "Final signed-Laplacian network-change construction and implementation not independently verified; https://doi.org/10.1093/jjfinec/nbae010",
    },
    "dynamic_network_risk": {
        "status": "blocked",
        "method": "Original locally stationary volatility-network estimator and asset sorting not reproduced",
        "source": "https://arxiv.org/html/2006.04639v2 ; 5-minute RV input unavailable in free industry daily-return data; bilateral QBLL kernel incompatible with strict one-sided investment protocol",
    },
    "ipca": {
        "status": "implemented_variant_requires_inputs",
        "method": "src.models.ipca: unregularized no-intercept panel ALS; sequential donor-only fits; actual point-in-time stock characteristics required; separate command, not default public portfolio run",
        "source": "https://doi.org/10.1016/j.jfineco.2019.05.001",
    },
    "kns_original": {
        "status": "blocked",
        "method": "Exact original characteristic-portfolio estimator and prior not reproduced; ridge_return_sdf is explicitly separate",
        "source": "https://doi.org/10.1016/j.jfineco.2019.06.008",
    },
    "civ": {
        "status": "blocked",
        "method": "Requires stock-level idiosyncratic volatility estimation; public aggregate-industry returns insufficient",
        "source": "https://doi.org/10.1016/j.jfineco.2015.09.010",
    },
    "deep_sdf": {
        "status": "optional_unimplemented",
        "method": "Optional flexible-learning benchmark; no fabricated proxy",
        "source": "https://doi.org/10.1287/mnsc.2023.4695",
    },
    "dystage": {
        "status": "optional_unimplemented",
        "method": "Optional original deep-graph architecture and stock inputs unavailable",
        "source": "https://doi.org/10.1145/3677052.3698680",
    },
}


def write_baseline_registry(path: str | Path) -> None:
    """Implement the `write_baseline_registry` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(BASELINE_REGISTRY, indent=2), encoding="utf-8")


def factor_benchmarks(french_factors: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build FF3 and FF5+MOM from actual supplied decimal-return observations."""
    f = monthly_frame(french_factors, "french_factors")
    f.columns = [str(x).strip() for x in f.columns]
    if "Mom" in f and "MOM" not in f:
        f = f.rename(columns={"Mom": "MOM"})
    names = {
        "ff3": ["Mkt-RF", "SMB", "HML"],
        "ff5_mom": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"],
    }
    output = {}
    for model, columns in names.items():
        missing = set(columns) - set(f.columns)
        if missing:
            raise ValueError(f"{model}: missing actual source factors {sorted(missing)}")
        output[model] = f[columns].copy()
    return output


@dataclass
class FactorScoreResult:
    """Structured record or service object for the FactorScoreResult stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    scores: pd.DataFrame
    loadings: pd.DataFrame
    diagnostics: pd.DataFrame

    def save(self, directory: str | Path) -> None:
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param directory: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("scores", "loadings", "diagnostics"):
            getattr(self, name).to_csv(directory / f"{name}.csv")


def _orient_basis(vectors: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """Implement the `_orient_basis` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param vectors: Input argument used by this operation.
    :param previous: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if previous is not None:
        left, _, right = np.linalg.svd(vectors.T @ previous, full_matrices=False)
        return vectors @ left @ right
    result = vectors.copy()
    for j in range(result.shape[1]):
        anchor = int(np.argmax(np.abs(result[:, j])))
        if result[anchor, j] < 0:
            result[:, j] *= -1
    return result


def rolling_factor_scores(
    data: pd.DataFrame,
    k: int,
    method: str = "return_pca",
    window: int = 120,
    min_obs: int = 96,
    update: str = "monthly",
    training_end: str | pd.Timestamp | None = None,
    rp_gamma: float = 10.0,
    align_basis: bool = True,
) -> FactorScoreResult:
    """Fit on past observations, then score the next realized observation.

    Operator PCA centers innovations using the historical mean. Return PCA
    centers only the loading fit and projects raw donor returns, preserving
    portfolio interpretation. RP-PCA uses the uncentered second moment plus
    gamma times the mean outer product, matching the time-series + mean-pricing
    objective. gamma must be >= -1 and frozen on Train/Validation, not selected here.
    gamma=-1 equals centered return PCA; gamma=0 is uncentered return PCA.
    "update='frozen'" fits <= training_end and emits scores strictly after it.
    Annual updates occur each January and are Procrustes-aligned using only the
    prior basis. Scores are never refitted retrospectively.
    """
    if method not in {"return_pca", "rp_pca", "operator_pca"}:
        raise ValueError("Unknown PCA benchmark")
    if update not in {"monthly", "annual", "frozen"}:
        raise ValueError("update must be monthly, annual or frozen")
    if not 0 < k <= data.shape[1] or min_obs < 3 or window < min_obs or rp_gamma < -1:
        raise ValueError("Invalid factor dimension, sample threshold or RP penalty")
    frame = monthly_frame(data, "data")
    idx = pd.period_range(
        frame.index.min().to_period("M"), frame.index.max().to_period("M"), freq="M"
    ).to_timestamp("M")
    frame = frame.reindex(idx)
    cutoff = (
        None
        if training_end is None
        else pd.Timestamp(training_end).to_period("M").to_timestamp("M")
    )
    if update == "frozen" and cutoff is None:
        raise ValueError("Frozen factors require training_end")
    columns = [f"{method}_{j + 1}" for j in range(k)]
    scores = pd.DataFrame(np.nan, index=idx, columns=columns)
    loading_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    basis: np.ndarray | None = None
    mean: np.ndarray | None = None
    fitted_through: pd.Timestamp | None = None
    eigenvalues: np.ndarray | None = None
    train_n = 0
    for pos, month in enumerate(idx):
        if cutoff is not None and update == "frozen" and month <= cutoff:
            continue
        should_fit = (
            basis is None or update == "monthly" or (update == "annual" and month.month == 1)
        )
        if should_fit:
            if update == "frozen":
                history = frame.loc[frame.index <= cutoff].tail(window).dropna()
            else:
                history = frame.iloc[max(0, pos - window) : pos].dropna()
            if len(history) < min_obs:
                continue
            x = history.to_numpy(float)
            mean = x.mean(axis=0)
            if method == "rp_pca":
                gram = x.T @ x / len(x) + rp_gamma * np.outer(mean, mean)
            else:
                centered = x - mean
                gram = centered.T @ centered / len(x)
            eigenvalues, vectors = np.linalg.eigh((gram + gram.T) / 2)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = np.maximum(eigenvalues[order], 0)
            rank = int(np.sum(eigenvalues > max(1e-24, eigenvalues[0] * 1e-16)))
            if k > rank:
                basis = None
                diagnostic_rows.append(
                    dict(
                        month=month,
                        fit_through=history.index[-1],
                        past_n=len(history),
                        k=k,
                        actual_numerical_rank=rank,
                        status="unavailable_requested_dimension_exceeds_past_rank",
                    )
                )
                continue
            next_basis = vectors[:, order[:k]]
            basis = _orient_basis(next_basis, basis if align_basis else None)
            fitted_through = history.index[-1]
            train_n = len(history)
            for j, factor in enumerate(columns):
                for variable, value in zip(frame.columns, basis[:, j]):
                    loading_rows.append(
                        {
                            "month": month,
                            "factor": factor,
                            "variable": variable,
                            "loading": float(value),
                            "fit_through": fitted_through,
                        }
                    )
        assert basis is not None and mean is not None and eigenvalues is not None
        assert fitted_through is not None and fitted_through < month
        realized = frame.loc[month].to_numpy(float)
        if np.isfinite(realized).all():
            scores.loc[month] = (realized - mean if method == "operator_pca" else realized) @ basis
        diagnostic_rows.append(
            {
                "month": month,
                "fit_through": fitted_through,
                "past_n": train_n,
                "retained_eigen_share": float(
                    eigenvalues[:k].sum() / max(eigenvalues.sum(), 1e-15)
                ),
                "k": k,
                "actual_numerical_rank": rank,
                "status": "fitted",
                "rp_gamma": rp_gamma if method == "rp_pca" else 0.0,
            }
        )
    loadings = pd.DataFrame(
        loading_rows, columns=["month", "factor", "variable", "loading", "fit_through"]
    )
    diagnostics = pd.DataFrame(
        diagnostic_rows,
        columns=[
            "month",
            "fit_through",
            "past_n",
            "retained_eigen_share",
            "k",
            "rp_gamma",
            "actual_numerical_rank",
            "status",
        ],
    )
    if len(loadings):
        loadings = loadings.set_index(["month", "factor", "variable"])
    if len(diagnostics):
        diagnostics = diagnostics.set_index("month")
    return FactorScoreResult(scores, loadings, diagnostics)


def shrunk_return_sdf(
    donor_excess: pd.DataFrame,
    test_excess: pd.DataFrame,
    rf: pd.Series,
    state: pd.Series | None = None,
    evaluation_start: str | None = None,
    evaluation_end: str | None = None,
    config: PricingConfig | None = None,
    shared_cache=None,
    retain_parameter_histories: bool = True,
) -> PricingResult:
    """High-dimensional normalized ridge SDF on the donor return span.

    This baseline keeps every donor direction and uses GMM regularization,
    not retained-operator scores. It is deliberately called ridge_return_sdf,
    not the exact KNS Bayesian estimator. Predicted risk-price diagnostics may
    be unavailable if the number of donor return factors exhausts the donor
    cross-section; SDF and Euler moments are still estimable with shrinkage.
    """
    factors = donor_excess.rename(columns=lambda x: f"donor_return:{x}")
    return evaluate_pricing(
        donor_excess,
        test_excess,
        factors,
        rf,
        state,
        evaluation_start,
        evaluation_end,
        None,
        config=config,
        shared_cache=shared_cache,
        retain_parameter_histories=retain_parameter_histories,
    )


def generalized_fevd(
    coefficients: np.ndarray, covariance: np.ndarray, horizon: int = 20, normalize: bool = True
) -> np.ndarray:
    """Generalized FEVD of a VAR(p), recipient rows and shock-source columns.

    A_l convention is x_t = sum_l A_l x_(t-l) + eps_t. For shock j:
      theta_ij = sigma_jj^-1 sum_h (e_i' Phi_h Sigma e_j)^2 /
                  sum_h (Phi_h Sigma Phi_h')_ii, h=0,...,H-1.
    Row normalization follows DY. Correlated shocks make raw row sums differ
    from one; diagonal covariance and horizon=1 give zero connectedness.
    """
    a = np.asarray(coefficients, float)
    sigma = np.asarray(covariance, float)
    if a.ndim == 2:
        a = a[None, :, :]
    if a.ndim != 3 or a.shape[1] != a.shape[2] or sigma.shape != a.shape[1:]:
        raise ValueError("Require A[p,N,N] (or A[N,N]) and Sigma[N,N]")
    if horizon < 1 or not np.isfinite(a).all() or not np.isfinite(sigma).all():
        raise ValueError("Invalid FEVD horizon or matrices")
    if not np.allclose(sigma, sigma.T, atol=1e-10) or np.linalg.eigvalsh(sigma).min() <= 0:
        raise ValueError("Innovation covariance must be symmetric positive definite")
    n, lags = a.shape[1], a.shape[0]
    phi = [np.eye(n)]
    numerator = np.zeros((n, n))
    denominator = np.zeros(n)
    for h in range(horizon):
        if h:
            phi.append(
                sum(
                    (a[ell - 1] @ phi[h - ell] for ell in range(1, min(lags, h) + 1)),
                    np.zeros((n, n)),
                )
            )
        response = phi[h] @ sigma
        numerator += response**2 / np.diag(sigma)[None, :]
        denominator += np.diag(response @ phi[h].T)
    result = numerator / np.maximum(denominator[:, None], 1e-15)
    if normalize:
        result /= np.maximum(result.sum(axis=1, keepdims=True), 1e-15)
    return result


def connectedness_summary(fevd: np.ndarray, names: Sequence[str] | None = None) -> dict[str, Any]:
    """DY total and directional connectedness, percentage units."""
    theta = np.asarray(fevd, float)
    if theta.ndim != 2 or theta.shape[0] != theta.shape[1] or not np.isfinite(theta).all():
        raise ValueError("Require a square finite FEVD")
    if not np.allclose(theta.sum(axis=1), 1, atol=1e-7):
        raise ValueError("Connectedness requires row-normalized FEVD")
    labels = list(names) if names is not None else [str(j) for j in range(len(theta))]
    if len(labels) != len(theta):
        raise ValueError("Invalid asset labels")
    off = theta.copy()
    np.fill_diagonal(off, 0.0)
    received = 100 * off.sum(axis=1)
    transmitted = 100 * off.sum(axis=0)
    return {
        "total_percent": float(100 * off.sum() / len(theta)),
        "from_others_percent": dict(zip(labels, received.tolist())),
        "to_others_percent": dict(zip(labels, transmitted.tolist())),
        "net_to_others_percent": dict(zip(labels, (transmitted - received).tolist())),
    }


def sequential_spanning(
    target: pd.DataFrame,
    benchmark: pd.DataFrame,
    window: int = 120,
    min_obs: int = 96,
    ridge: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Past-only linear projection residuals of nontraded news.

    Intercepts describe the news projection; they are not trading alphas.
    Future residual covariance and subsequent pricing must be evaluated
    separately. No full-Test residualization is performed.
    """
    t = monthly_frame(target, "target")
    b = monthly_frame(benchmark, "benchmark").reindex(t.index)
    if min_obs < 3 or window < min_obs or ridge < 0:
        raise ValueError("Invalid spanning configuration")
    residual = pd.DataFrame(np.nan, index=t.index, columns=t.columns)
    coeff_rows: list[dict[str, Any]] = []
    for pos, month in enumerate(t.index):
        past = pd.concat(
            {"t": t.iloc[max(0, pos - window) : pos], "b": b.iloc[max(0, pos - window) : pos]},
            axis=1,
        ).dropna()
        if len(past) < max(min_obs, b.shape[1] + 2):
            continue
        x = past["b"].to_numpy(float)
        mean = x.mean(axis=0)
        scale = np.maximum(x.std(axis=0), 1e-12)
        xx = (x - mean) / scale
        y = past["t"].to_numpy(float)
        coef = (
            np.linalg.lstsq(
                xx.T @ xx / len(xx) + ridge * np.eye(b.shape[1]),
                xx.T @ (y - y.mean(axis=0)) / len(xx),
                rcond=1e-12,
            )[0]
            / scale[:, None]
        )
        intercept = y.mean(axis=0) - mean @ coef
        if np.isfinite(t.loc[month]).all() and np.isfinite(b.loc[month]).all():
            residual.loc[month] = (
                t.loc[month].to_numpy() - intercept - b.loc[month].to_numpy() @ coef
            )
        for j, name in enumerate(t.columns):
            coeff_rows.append(
                {
                    "month": month,
                    "target": name,
                    "intercept_not_alpha": float(intercept[j]),
                    "past_n": len(past),
                    "fit_through": past.index[-1],
                    **{str(c): float(coef[ell, j]) for ell, c in enumerate(b.columns)},
                }
            )
    return residual, pd.DataFrame(coeff_rows)


@dataclass
class MimickingResult:
    """Structured record or service object for the MimickingResult stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    gross_returns: pd.DataFrame
    net_returns: dict[int, pd.DataFrame]
    weights: pd.DataFrame
    diagnostics: pd.DataFrame

    def save(self, directory: str | Path) -> None:
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param directory: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.gross_returns.to_csv(directory / "gross_returns.csv")
        self.weights.to_csv(directory / "weights.csv")
        self.diagnostics.to_csv(directory / "diagnostics.csv")
        for cost, frame in self.net_returns.items():
            frame.to_csv(directory / f"net_returns_{cost}bps.csv")


def sequential_mimicking_portfolios(
    donor_excess: pd.DataFrame,
    news: pd.DataFrame,
    window: int = 120,
    min_obs: int = 96,
    annual_target_vol: float = 0.10,
    max_gross_leverage: float = 3.0,
    costs_bps: Sequence[int] = (10, 25, 50),
    shrinkage: float = 0.10,
    zero_net: bool = True,
    benchmark_returns: pd.DataFrame | None = None,
    risk_budget: pd.Series | None = None,
    minimum_correlation: float = 0.10,
) -> MimickingResult:
    """Past-covariance donor mimicking portfolios with explicit failures.

    A frozen Train risk budget is supplied as "risk_budget" (one scale per
    news direction). Without it, the function reports a past-volatility-target
    exploratory variant, rather than a frozen-budget confirmatory portfolio.
    Equality constraints impose zero net investment and optional zero past
    benchmark beta. If target risk or leverage cannot be met, a missing return
    marks failure; positions are not shrunk to manufacture negligible alphas.
    Costs are researcher scenarios, charged on one-way absolute traded weights
    versus drifted prior weights in the investable donor portfolio units. Public
    industry portfolios omit within-portfolio trading costs and short frictions.
    """
    r = monthly_frame(donor_excess, "donor_excess")
    f = monthly_frame(news, "news").reindex(r.index)
    benchmarks = (
        None
        if benchmark_returns is None
        else monthly_frame(benchmark_returns, "benchmark_returns").reindex(r.index)
    )
    if min_obs < 3 or window < min_obs or annual_target_vol <= 0 or max_gross_leverage <= 0:
        raise ValueError("Invalid mimicking configuration")
    if any(cost < 0 for cost in costs_bps) or not 0 <= minimum_correlation <= 1:
        raise ValueError("Invalid transaction costs or correlation threshold")
    if risk_budget is not None and (
        not set(f.columns).issubset(risk_budget.index)
        or (risk_budget.reindex(f.columns) <= 0).any()
    ):
        raise ValueError("Frozen Train risk_budget must have a positive scale for each direction")
    gross = pd.DataFrame(np.nan, index=r.index, columns=f.columns)
    nets = {int(cost): gross.copy() for cost in costs_bps}
    weight_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    previous = {name: np.zeros(r.shape[1]) for name in f.columns}
    budget_cutoff = None if risk_budget is None else risk_budget.attrs.get("training_end")
    for pos, month in enumerate(r.index):
        if budget_cutoff is not None and month <= pd.Timestamp(budget_cutoff):
            continue
        sl = slice(max(0, pos - window), pos)
        history = pd.concat({"returns": r.iloc[sl], "news": f.iloc[sl]}, axis=1)
        if benchmarks is not None:
            history = pd.concat(
                [history, pd.concat({"benchmark": benchmarks.iloc[sl]}, axis=1)], axis=1
            )
        history = history.dropna()
        if len(history) < min_obs:
            continue
        rr, ff = history["returns"].to_numpy(), history["news"].to_numpy()
        centered_r, centered_f = rr - rr.mean(axis=0), ff - ff.mean(axis=0)
        sigma = shrink_second_moment(rr, shrinkage, centered=True)
        cov_rf = centered_r.T @ centered_f / len(rr)
        invsigma = np.linalg.pinv(sigma, rcond=1e-12)
        constraints: list[np.ndarray] = [np.ones(r.shape[1])] if zero_net else []
        if benchmarks is not None:
            bb = history["benchmark"].to_numpy()
            centered_b = bb - bb.mean(axis=0)
            benchmark_beta = np.linalg.lstsq(centered_b, centered_r, rcond=1e-12)[0]
            constraints.extend(benchmark_beta)
        constraint = np.stack(constraints) if constraints else np.empty((0, r.shape[1]))
        for j, name in enumerate(f.columns):
            w = invsigma @ cov_rf[:, j]
            if len(constraint):
                w -= (
                    invsigma
                    @ constraint.T
                    @ np.linalg.pinv(constraint @ invsigma @ constraint.T, rcond=1e-12)
                    @ constraint
                    @ w
                )
            raw_vol = float(np.sqrt(max(0.0, w @ sigma @ w) * 12))
            scale = (
                float(risk_budget[name])
                if risk_budget is not None
                else annual_target_vol / max(raw_vol, 1e-14)
            )
            w = w * scale
            vol = float(np.sqrt(max(0.0, w @ sigma @ w) * 12))
            historical_portfolio = centered_r @ w
            corr_denom = np.std(historical_portfolio) * np.std(ff[:, j])
            correlation = (
                float(np.mean(historical_portfolio * centered_f[:, j]) / corr_denom)
                if corr_denom > 1e-14
                else 0.0
            )
            leverage = float(np.abs(w).sum())
            status = "fitted"
            if raw_vol < 1e-12:
                status = "failed_zero_exposure"
            elif leverage > max_gross_leverage + 1e-9:
                status = "failed_leverage_cap"
            elif correlation < minimum_correlation:
                status = "failed_minimum_exposure_correlation"
            elif len(constraint) and np.max(np.abs(constraint @ w)) > 1e-7:
                status = "failed_constraint_accuracy"
            prior = previous[name]
            # Drift positions through the preceding realized donor return.
            if pos and np.isfinite(r.iloc[pos - 1]).all():
                last_return = r.iloc[pos - 1].to_numpy(float)
                denom = 1 + float(prior @ last_return)
                drifted = prior * (1 + last_return) / denom if denom > 0 else prior
            else:
                drifted = prior
            feasible_weights = w if status == "fitted" else np.zeros_like(w)
            traded = float(np.abs(feasible_weights - drifted).sum())
            realized = r.loc[month].to_numpy()
            if status == "fitted" and np.isfinite(realized).all():
                gross.loc[month, name] = float(w @ realized)
                for cost, net in nets.items():
                    net.loc[month, name] = gross.loc[month, name] - cost / 10_000 * traded
            previous[name] = feasible_weights
            diag_rows.append(
                {
                    "month": month,
                    "direction": name,
                    "fit_through": history.index[-1],
                    "past_n": len(history),
                    "status": status,
                    "gross_leverage": leverage,
                    "past_annualized_vol": vol,
                    "past_news_correlation": correlation,
                    "past_target_exposure": float(w @ cov_rf[:, j]),
                    "turnover_one_way_abs": traded,
                    "risk_budget_type": "frozen_train"
                    if risk_budget is not None
                    else "exploratory_past_vol_target",
                }
            )
            for asset, value in zip(r.columns, feasible_weights):
                weight_rows.append(
                    {"month": month, "direction": name, "asset": asset, "weight": float(value)}
                )
    weights = pd.DataFrame(weight_rows, columns=["month", "direction", "asset", "weight"])
    diagnostics = pd.DataFrame(diag_rows)
    if len(weights):
        weights = weights.set_index(["month", "direction", "asset"])
    if len(diagnostics):
        diagnostics = diagnostics.set_index(["month", "direction"])
    return MimickingResult(gross, nets, weights, diagnostics)


def freeze_mimicking_risk_budget(
    donor_excess: pd.DataFrame,
    news: pd.DataFrame,
    training_end: str | pd.Timestamp,
    annual_target_vol: float = 0.10,
    max_gross_leverage: float = 3.0,
    window: int = 120,
    min_obs: int = 96,
    shrinkage: float = 0.10,
    zero_net: bool = True,
    benchmark_returns: pd.DataFrame | None = None,
    minimum_correlation: float = 0.10,
) -> pd.Series:
    """Freeze per-direction scale on Train for confirmatory complement portfolios.

    Raises for unattainable Train risk/exposure targets. Neither directions nor
    budgets use observations after training_end. The returned positive scale is
    supplied to "sequential_mimicking_portfolios(risk_budget=...)" unchanged.
    """
    r = monthly_frame(donor_excess, "donor_excess")
    f = monthly_frame(news, "news").reindex(r.index)
    cutoff = pd.Timestamp(training_end).to_period("M").to_timestamp("M")
    history = pd.concat(
        {
            "returns": r.loc[r.index <= cutoff].tail(window),
            "news": f.loc[f.index <= cutoff].tail(window),
        },
        axis=1,
    )
    if benchmark_returns is not None:
        b = monthly_frame(benchmark_returns, "benchmark_returns").reindex(r.index)
        history = pd.concat(
            [history, pd.concat({"benchmark": b.loc[b.index <= cutoff].tail(window)}, axis=1)],
            axis=1,
        )
    history = history.dropna()
    if len(history) < min_obs or annual_target_vol <= 0 or max_gross_leverage <= 0:
        raise ValueError("Insufficient Train history or invalid target risk/leverage")
    rr, ff = history["returns"].to_numpy(), history["news"].to_numpy()
    centered_r, centered_f = rr - rr.mean(axis=0), ff - ff.mean(axis=0)
    sigma = shrink_second_moment(rr, shrinkage, centered=True)
    cov = centered_r.T @ centered_f / len(rr)
    invsigma = np.linalg.pinv(sigma, rcond=1e-12)
    constraints = [np.ones(r.shape[1])] if zero_net else []
    if benchmark_returns is not None:
        bb = history["benchmark"].to_numpy()
        constraints.extend(np.linalg.lstsq(bb - bb.mean(axis=0), centered_r, rcond=1e-12)[0])
    constraint = np.stack(constraints) if constraints else np.empty((0, r.shape[1]))
    budgets = {}
    for j, direction in enumerate(f.columns):
        weight = invsigma @ cov[:, j]
        if len(constraint):
            weight -= (
                invsigma
                @ constraint.T
                @ np.linalg.pinv(constraint @ invsigma @ constraint.T, rcond=1e-12)
                @ constraint
                @ weight
            )
        vol = float(np.sqrt(max(0, weight @ sigma @ weight) * 12))
        if vol <= 1e-12:
            raise ValueError(f"Train direction {direction}: zero mimicking exposure")
        scale = annual_target_vol / vol
        feasible = weight * scale
        portfolio = centered_r @ feasible
        denominator = np.std(portfolio) * np.std(ff[:, j])
        correlation = (
            float(np.mean(portfolio * centered_f[:, j]) / denominator)
            if denominator > 1e-14
            else 0.0
        )
        if np.abs(feasible).sum() > max_gross_leverage or correlation < minimum_correlation:
            raise ValueError(
                f"Train direction {direction}: risk target/exposure infeasible at leverage cap"
            )
        budgets[direction] = scale
    result = pd.Series(budgets, name="frozen_train_risk_scale")
    result.attrs["training_end"] = cutoff.isoformat()
    result.attrs["annual_target_vol"] = annual_target_vol
    return result
