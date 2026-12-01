"""Panel least-squares IPCA with donor-only sequential factor extraction.

The objective is sum_{it}(r_it-z_{i,t-1}'Gamma f_t)^2. ALS updates
Gamma and factors, with QR normalization preserving fitted values. This is an
explicit unregularized, no-intercept IPCA specification; it is not a claim that
the authors' original data or numerical tables have been reproduced.
Reference implementation: https://bkelly-lab.github.io/ipca/ .
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class IPCAFit:
    """Structured record or service object for the IPCAFit stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    gamma: np.ndarray
    factors: pd.DataFrame
    objective: float
    iterations: int
    converged: bool
    characteristics: tuple[str, ...]


def validate_panel(panel, characteristics):
    """Implement the `validate_panel` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param panel: Input argument used by this operation.
    :param characteristics: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    required = {"month", "asset", "return", "characteristics_asof", *characteristics}
    if not required.issubset(panel):
        raise ValueError(f"IPCA panel requires {sorted(required)}")
    x = panel.copy()
    x["month"] = pd.PeriodIndex(x.month, freq="M")
    x["characteristics_asof"] = pd.to_datetime(x.characteristics_asof, format="mixed")
    cutoff = (x.month - 1).dt.to_timestamp("M") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    if x.duplicated(["asset", "month"]).any() or (x.characteristics_asof > cutoff).any():
        raise ValueError("Duplicate panel rows or future characteristics")
    if not np.isfinite(x[["return", *characteristics]].to_numpy(float)).all():
        raise ValueError("Select a declared complete panel before IPCA; no implicit imputation")
    return x.sort_values(["month", "asset"])


def fit_ipca(panel, characteristics, *, rank=3, tolerance=1e-7, max_iter=1000, seed=42):
    """Implement the `fit_ipca` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param panel: Input argument used by this operation.
    :param characteristics: Input argument used by this operation.
    :param rank: Input argument used by this operation.
    :param tolerance: Input argument used by this operation.
    :param max_iter: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = validate_panel(panel, characteristics)
    n_characteristics = len(characteristics)
    if not 1 <= rank <= n_characteristics:
        raise ValueError("IPCA rank cannot exceed characteristic count")
    groups = list(x.groupby("month", sort=True))
    if len(groups) < rank + 3 or min(len(g) for _, g in groups) < rank + 1:
        raise ValueError("IPCA lacks independent months or cross-sectional observations")
    rng = np.random.default_rng(seed)
    gamma = np.linalg.qr(rng.normal(size=(n_characteristics, rank)))[0]
    previous, objective, converged = np.inf, np.inf, False
    factor_values = np.zeros((len(groups), rank))
    for iteration in range(1, max_iter + 1):
        normal, rhs = (
            np.zeros((n_characteristics * rank, n_characteristics * rank)),
            np.zeros(n_characteristics * rank),
        )
        for t, (_, g) in enumerate(groups):
            z, r = g[list(characteristics)].to_numpy(float), g["return"].to_numpy(float)
            loading = z @ gamma
            if np.linalg.matrix_rank(loading) < rank:
                raise ValueError("IPCA month has weak/rank-deficient characteristic exposures")
            f = np.linalg.lstsq(loading, r, rcond=None)[0]
            factor_values[t] = f
            design = np.einsum("ik,j->ikj", z, f).reshape(len(z), -1, order="C")
            normal += design.T @ design
            rhs += design.T @ r
        if np.linalg.matrix_rank(normal) < n_characteristics * rank:
            raise ValueError("IPCA Gamma moment map is unidentified")
        gamma = np.linalg.solve(normal, rhs).reshape(n_characteristics, rank)
        gamma, rotation = np.linalg.qr(gamma)
        factor_values = factor_values @ rotation.T
        objective = sum(
            np.sum(
                (
                    g["return"].to_numpy()
                    - g[list(characteristics)].to_numpy() @ gamma @ factor_values[t]
                )
                ** 2
            )
            for t, (_, g) in enumerate(groups)
        ) / len(x)
        if np.isfinite(previous) and abs(previous - objective) <= tolerance * max(previous, 1e-12):
            converged = True
            break
        if objective > previous + max(1e-10, abs(previous) * 1e-7):
            raise ValueError("IPCA ALS objective increased; retain failed fit")
        previous = objective
    factors = pd.DataFrame(
        factor_values, index=[m for m, _ in groups], columns=[f"IPCA{j + 1}" for j in range(rank)]
    )
    return IPCAFit(gamma, factors, float(objective), iteration, converged, tuple(characteristics))


def sequential_ipca(
    donor, test, characteristics, *, rank=3, window=120, min_obs=96, start=None, end=None, seed=42
):
    """Implement the `sequential_ipca` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param donor: Input argument used by this operation.
    :param test: Input argument used by this operation.
    :param characteristics: Input argument used by this operation.
    :param rank: Input argument used by this operation.
    :param window: Input argument used by this operation.
    :param min_obs: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    donor, test = (validate_panel(x, characteristics) for x in (donor, test))
    if set(donor.asset) & set(test.asset):
        raise ValueError("IPCA donor/test permanent identifiers overlap")
    months = sorted(set(test.month))
    rows, factors, diagnostics = [], [], []
    for month in months:
        if (start is not None and month < pd.Period(start, "M")) or (
            end is not None and month > pd.Period(end, "M")
        ):
            continue
        history = donor[(donor.month < month) & (donor.month >= month - window)]
        if history.month.nunique() < min_obs:
            diagnostics.append(dict(month=str(month), status="insufficient_history"))
            continue
        fit = fit_ipca(history, characteristics, rank=rank, seed=seed)
        if not fit.converged:
            diagnostics.append(dict(month=str(month), status="not_converged"))
            continue
        current = donor[donor.month == month]
        if len(current) < rank + 1:
            diagnostics.append(dict(month=str(month), status="missing_realized_donor"))
            continue
        loading = current[list(characteristics)].to_numpy() @ fit.gamma
        realized = np.linalg.lstsq(loading, current["return"], rcond=None)[0]
        factors.append(dict(month=str(month), **dict(zip(fit.factors.columns, realized))))
        mean_factor = fit.factors.mean().to_numpy()
        for _, asset in test[test.month == month].iterrows():
            prediction = float(
                asset[list(characteristics)].to_numpy(float) @ fit.gamma @ mean_factor
            )
            rows.append(
                dict(
                    month=str(month),
                    asset=asset.asset,
                    prediction=prediction,
                    realized=asset["return"],
                    residual=asset["return"] - prediction,
                )
            )
        diagnostics.append(
            dict(
                month=str(month),
                status="ok",
                fit_end=str(history.month.max()),
                training_months=history.month.nunique(),
                iterations=fit.iterations,
                objective=fit.objective,
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(factors), pd.DataFrame(diagnostics)
