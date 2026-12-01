"""One-sided VAR measurement and finite-horizon signed propagation.

Coefficient coordinates ALWAYS use column-major vectorization. No common
low-rank restriction or stability clipping is imposed on the primary estimator.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh


def vec(matrix):
    """Implement the `vec` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param matrix: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return np.asarray(matrix).reshape(-1, order="F")


def unvec(coefficients, n):
    """Implement the `unvec` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param coefficients: Input argument used by this operation.
    :param n: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return np.asarray(coefficients).reshape(n, n, order="F")


def propagation_value_gradient(matrix, state, weights, horizon=22, discount=1.0):
    """Exact VAR(1) adjoint derivative in O(H N²), with signed contributions."""
    a, y, w = map(np.asarray, (matrix, state, weights))
    if a.shape != (len(y), len(y)) or w.shape != y.shape:
        raise ValueError("Incompatible operator/state/weight dimensions")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1 or discount <= 0:
        raise ValueError("Positive integer horizon and positive discount required")
    states = [y.astype(float)]
    value = 0.0
    with np.errstate(over="raise", invalid="raise"):
        for h in range(1, horizon + 1):
            states.append(a @ states[-1])
            value += discount**h * (w @ states[-1])
        adjoint = np.zeros_like(y, dtype=float)
        gradient = np.zeros_like(a, dtype=float)
        for h in range(horizon, 0, -1):
            adjoint = discount**h * w + a.T @ adjoint
            gradient += np.outer(adjoint, states[h - 1])
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise FloatingPointError("Finite propagation overflow; retain this failure in audit")
    return float(value), vec(gradient)


def ridge_var(lags, targets, ridge):
    """Minimize average squared error + lambda ||A||_F²; intercept unpenalized."""
    x, y = np.asarray(lags), np.asarray(targets)
    if ridge < 0 or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Finite observations and nonnegative ridge required")
    xc, yc = x - x.mean(0), y - y.mean(0)
    gram = xc.T @ xc / len(x) + ridge * np.eye(x.shape[1])
    a = np.linalg.solve(gram, xc.T @ yc / len(x)).T
    return y.mean(0) - a @ x.mean(0), a


def adjacent_pairs(daily, calendar=None):
    """Positions of target rows with truly adjacent exchange-calendar observations."""
    dates = pd.DatetimeIndex(daily.index)
    reference = pd.DatetimeIndex(
        calendar if calendar is not None else daily.attrs.get("trading_calendar", dates)
    )
    if reference.has_duplicates or not reference.is_monotonic_increasing:
        raise ValueError("Trading calendar must be sorted and unique")
    locations = reference.get_indexer(dates)
    if (locations < 0).any():
        raise ValueError("Observed dates are absent from the frozen exchange calendar")
    return np.flatnonzero(np.r_[False, np.diff(locations) == 1])


def select_ridge(
    daily, train_start, train_end, window=756, grid=None, centre=None, scale=None, calendar=None
):
    """Chronological folds using only registered adjacent trading-day pairs."""
    grid = list(grid or [1e-4, 1e-3, 1e-2, 0.1, 1, 10])
    train = daily.loc[: str(pd.Period(train_end, "M").end_time.date())]
    raw = train.to_numpy(float)
    mask = train.index.to_period("M") >= pd.Period(train_start, "M")
    centre = raw[mask].mean(0) if centre is None else np.asarray(centre)
    scale = raw[mask].std(0, ddof=1) if scale is None else np.asarray(scale)
    if (scale <= 0).any():
        raise ValueError("Degenerate industry scale")
    x = (raw - centre) / scale
    pairs = adjacent_pairs(train, calendar)
    if len(pairs) < window + 64:
        raise ValueError("Insufficient adjacent Train pairs for chronological ridge selection")
    origins = np.linspace(window, len(pairs) - 22, 8, dtype=int)
    scores = []
    for lam in grid:
        errors = []
        for origin in origins:
            past, future = pairs[origin - window : origin], pairs[origin : origin + 21]
            c, a = ridge_var(x[past - 1], x[past], lam)
            errors.append(float(np.mean((x[future] - x[future - 1] @ a.T - c) ** 2)))
        scores.append(
            dict(
                ridge=float(lam),
                train_one_step_mse=float(np.mean(errors)),
                valid_training_pairs=len(pairs),
            )
        )
    return min(scores, key=lambda item: item["train_one_step_mse"])["ridge"], scores


@dataclass
class OperatorPath:
    """Structured record or service object for the OperatorPath stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    index: pd.PeriodIndex
    matrices: np.ndarray
    states: np.ndarray
    intercepts: np.ndarray
    centre: np.ndarray
    scale: np.ndarray
    diagnostics: pd.DataFrame
    filtered_covariance: np.ndarray | None = None
    predicted_covariance: np.ndarray | None = None


def fit_monthly_operators(
    daily,
    train_end="1999-12",
    window=756,
    ridge=0.01,
    method="rolling",
    train_start="1973-01",
    process_variance=1e-5,
    observation_variance=1.0,
    fixed_centre=None,
    fixed_scale=None,
    calendar=None,
    controls=None,
):
    """Measure complete monthly VAR coefficients using only days <= checkpoint.

    Train scaling is a learned nuisance parameter frozen for Validation/Test.
    Training checkpoints are retrospective training diagnostics, not historical
    pre-Train investment claims. Filter uses separate covariance per equation.
    """
    if method not in {"rolling", "filter", "static"}:
        raise ValueError("method must be rolling, filter, or static")
    if process_variance < 0 or observation_variance <= 0:
        raise ValueError("State noise must be nonnegative and observation variance positive")
    if not daily.index.is_monotonic_increasing or daily.index.has_duplicates:
        raise ValueError("Daily timestamps must be unique and sorted")
    train_mask = (daily.index.to_period("M") >= pd.Period(train_start, "M")) & (
        daily.index.to_period("M") <= pd.Period(train_end, "M")
    )
    if train_mask.sum() < 30:
        raise ValueError("No usable training sample")
    centre = (
        daily.loc[train_mask].mean().to_numpy()
        if fixed_centre is None
        else np.asarray(fixed_centre, float)
    )
    scale = (
        daily.loc[train_mask].std().to_numpy()
        if fixed_scale is None
        else np.asarray(fixed_scale, float)
    )
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Degenerate Train industry scale")
    x = (daily.to_numpy(float) - centre) / scale
    if not np.isfinite(x).all():
        raise ValueError("Industry missing observations require explicit coverage handling")
    n = x.shape[1]
    periods = daily.index.to_period("M")
    last_positions = np.flatnonzero(np.r_[periods[:-1] != periods[1:], True])
    pairs = adjacent_pairs(daily, calendar)
    last_positions = last_positions[np.searchsorted(pairs, last_positions, side="right") >= window]
    control_values = None if controls is None else controls.reindex(daily.index).to_numpy(float)
    if control_values is not None and not np.isfinite(control_values).all():
        raise ValueError("Factor-controlled operators require complete contemporaneous controls")
    if controls is not None and method != "rolling":
        raise ValueError("Factor-control branch currently requires rolling measurement")
    matrices, intercepts, states, rows = [], [], [], []
    filtered_covariances, predicted_covariances = [], []
    theta = np.zeros((n, n))
    cov = np.repeat(np.eye(n)[None], n, axis=0)
    filt_last = window
    pair_set = set(pairs.tolist())
    static = None
    for pos in last_positions:
        selected = pairs[pairs <= pos][-window:]
        if method == "rolling":
            if control_values is None:
                c, a = ridge_var(x[selected - 1], x[selected], ridge)
            else:
                design = np.column_stack(
                    [np.ones(len(selected)), x[selected - 1], control_values[selected]]
                )
                penalty = np.diag(
                    np.r_[0.0, np.repeat(ridge, n), np.zeros(control_values.shape[1])]
                )
                coefficient = np.linalg.lstsq(
                    design.T @ design / len(design) + penalty,
                    design.T @ x[selected] / len(design),
                    rcond=None,
                )[0]
                c, a = coefficient[0], coefficient[1 : 1 + n].T
        elif method == "static":
            if static is None:
                static = ridge_var(x[pairs[:window] - 1], x[pairs[:window]], ridge)
            c, a = static
        else:
            if matrices == []:
                initial = pairs[:window]
                c, theta = ridge_var(x[initial - 1], x[initial], ridge)
                filt_last = int(initial[-1])
            # The month-origin prediction and update use identical fixed
            # hyperparameters. This is a filter covariance, not a frequentist
            # confidence set for the economic proxy or its generated news.
            origin_covariance = cov.copy()
            calendar_steps = pos - filt_last
            predicted_covariances.append(
                origin_covariance + calendar_steps * process_variance * np.eye(n)[None]
            )
            for d in range(filt_last + 1, pos + 1):
                cov += process_variance * np.eye(n)[None]
                if d not in pair_set:
                    continue
                reg = x[d - 1]
                pred_var = np.einsum("i,nij,j->n", reg, cov, reg) + observation_variance
                gain = np.einsum("nij,j->ni", cov, reg) / pred_var[:, None]
                theta += gain * (x[d] - c - theta @ reg)[:, None]
                # Joseph form protects positive semidefiniteness in finite precision.
                update = np.eye(n)[None] - gain[:, :, None] * reg[None, None, :]
                cov = update @ cov @ update.transpose(0, 2, 1) + (
                    observation_variance * gain[:, :, None] * gain[:, None, :]
                )
            filt_last = pos
            a = theta.copy()
            filtered_covariances.append(cov.copy())
        eigen = np.linalg.eigvals(a)
        residual = x[pos] - c - a @ x[pos - 1]
        matrices.append(a.copy())
        states.append(x[pos].copy())
        intercepts.append(c.copy())
        rows.append(
            {
                "period": str(periods[pos]),
                "first_pair_lag_date": str(daily.index[selected[0] - 1].date()),
                "last_pair_target_date": str(daily.index[selected[-1]].date()),
                "n_adjacent_pairs": len(selected),
                "dropped_nonadjacent_pairs": int(pos - np.searchsorted(pairs, pos, side="right")),
                "factor_control_count": 0 if controls is None else controls.shape[1],
                "last_date": str(daily.index[pos].date()),
                "spectral_radius": float(np.max(np.abs(eigen))),
                "operator_norm": float(np.linalg.norm(a, 2)),
                "last_residual_rms": float(np.sqrt(np.mean(residual**2))),
                "method": method,
                "ridge": ridge,
                "process_variance": process_variance if method == "filter" else 0.0,
            }
        )
    if not matrices:
        raise ValueError("No monthly checkpoint after required preheat")
    return OperatorPath(
        periods[last_positions],
        np.asarray(matrices),
        np.asarray(states),
        np.asarray(intercepts),
        centre,
        scale,
        pd.DataFrame(rows),
        np.asarray(filtered_covariances) if method == "filter" else None,
        np.asarray(predicted_covariances) if method == "filter" else None,
    )


@dataclass
class NewsPath:
    """Structured record or service object for the NewsPath stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    index: pd.PeriodIndex
    observed: np.ndarray
    predictions: np.ndarray
    news: np.ndarray
    delta: np.ndarray
    reference_matrices: np.ndarray
    states: np.ndarray


def coefficient_news(path, history=60, shrink=0.8):
    """Past-only per-coefficient AR forecast shrunk toward random walk.

    This rolling-parameter prediction error remains a generated information
    update; it is not an identified economic or physical network shock.
    """
    if not 0 <= shrink <= 1:
        raise ValueError("Random-walk shrink weight must lie in [0,1]")
    a = np.array([vec(v) for v in path.matrices])
    predictions, positions = [], []
    for t in range(1, len(a)):
        if path.index[t].ordinal - path.index[t - 1].ordinal != 1:
            # A two-month update cannot be labelled as one-month news with
            # an invented origin state. Preserve the gap in the output calendar.
            continue
        window = path.index[:t] >= path.index[t] - history - 1
        past = a[:t][window]
        past_dates = path.index[:t][window]
        forecast = past[-1].copy()
        if len(past) >= 13 and path.diagnostics.iloc[t]["method"] != "filter":
            adjacent = np.diff(past_dates.asi8) == 1
            xp, yp = past[:-1][adjacent], past[1:][adjacent]
            if len(xp) < 12:
                predictions.append(forecast)
                positions.append(t)
                continue
            xc, yc = xp - xp.mean(0), yp - yp.mean(0)
            denom = np.sum(xc**2, 0)
            beta = np.divide(
                np.sum(xc * yc, 0), denom, out=np.ones_like(denom), where=denom > 1e-14
            )
            beta = np.clip(beta, -1, 1)
            fitted = yp.mean(0) + beta * (past[-1] - xp.mean(0))
            forecast = shrink * past[-1] + (1 - shrink) * fitted
        predictions.append(forecast)
        positions.append(t)
    if not positions:
        raise ValueError("No adjacent monthly checkpoints can form one-month news")
    positions = np.asarray(positions, dtype=int)
    predictions = np.asarray(predictions)
    n = path.matrices.shape[1]
    return NewsPath(
        path.index[positions],
        a[positions],
        predictions,
        a[positions] - predictions,
        a[positions] - a[positions - 1],
        np.array([unvec(v, n) for v in predictions]),
        path.states[positions - 1],
    )


@dataclass
class Scale:
    """Structured record or service object for the Scale stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    covariance: np.ndarray
    sqrt: np.ndarray
    invsqrt: np.ndarray


def covariance_scale(news, eta=0.5, kappa=1e-6):
    """Implement the `covariance_scale` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param news: Input argument used by this operation.
    :param eta: Input argument used by this operation.
    :param kappa: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    u = np.asarray(news)
    if len(u) < 3 or not 0 <= eta <= 1 or kappa <= 0:
        raise ValueError("Usable Train news and valid shrinkage required")
    s = np.cov(u, rowvar=False)
    mean_variance = np.trace(s) / len(s)
    if not np.isfinite(s).all() or mean_variance <= 1e-20:
        raise ValueError("Degenerate news: no risk scale can be learned")
    omega = (1 - eta) * s + eta * np.diag(np.diag(s)) + kappa * mean_variance * np.eye(len(s))
    eigenvalues, vectors = eigh(omega)
    if eigenvalues[0] <= 0:
        raise ValueError("Risk scale is not positive definite")
    return Scale(
        omega,
        (vectors * np.sqrt(eigenvalues)) @ vectors.T,
        (vectors / np.sqrt(eigenvalues)) @ vectors.T,
    )


@dataclass
class Directions:
    """Structured record or service object for the Directions stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    basis: np.ndarray
    eigenvalues: np.ndarray
    requested_rank: int = 0
    actual_rank: int = 0


def learn_directions(gradients, scale, rank=8, *, abs_tol=0.0, rel_tol=1e-8):
    """UNCENTERED dual-whitened gradient second moment via thin SVD.

    ``actual_rank`` records how many directions the training matrix can supply;
    requesting more than ``min(p, T_g)`` is truncated explicitly rather than
    silently padded from the training null space.
    """
    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("Requested direction count must be a positive integer")
    s = np.asarray(gradients) @ scale.sqrt
    if not np.isfinite(s).all() or np.sum(s**2) <= 1e-24:
        raise ValueError("Economic sensitivity has negligible measured scale")
    _, singular, vt = np.linalg.svd(s / np.sqrt(len(s)), full_matrices=False)
    if abs_tol < 0 or not 0 <= rel_tol < 1:
        raise ValueError("Invalid numerical-rank tolerances")
    numerical_rank = int(np.sum(singular > max(abs_tol, rel_tol * singular[0])))
    actual = int(min(rank, numerical_rank))
    if not actual:
        raise ValueError("No numerically identifiable gradient direction")
    basis = vt[:actual].T.copy()
    for j in range(basis.shape[1]):
        if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    return Directions(basis, singular**2, int(rank), actual)


def retention_loss(sensitivities, basis):
    """Implement the `retention_loss` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param sensitivities: Input argument used by this operation.
    :param basis: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    s, v = np.asarray(sensitivities), np.asarray(basis)
    total = np.sum(s**2)
    if total <= 1e-24:
        return float("nan")
    residual = s - (s @ v) @ v.T
    return float(np.sum(residual**2) / total)


def finite_function_reference(news_path, weights, horizon=22, discount=1):
    """Cache k-invariant propagation values for a finite-function menu."""
    wrows = (
        np.repeat(np.asarray(weights)[None], len(news_path.news), axis=0)
        if np.asarray(weights).ndim == 1
        else np.asarray(weights)
    )
    baseline, full, linear, curvature = [], [], [], []
    for a0, y, u, w in zip(
        news_path.reference_matrices,
        news_path.states,
        news_path.news,
        wrows,
        strict=True,
    ):
        h0, gradient = propagation_value_gradient(a0, y, w, horizon, discount)
        h1, _ = propagation_value_gradient(a0 + unvec(u, len(y)), y, w, horizon, discount)
        baseline.append(h0)
        full.append(h1 - h0)
        linear.append(gradient @ u)
        curvature.append(h1 - h0 - gradient @ u)
    return {
        "baseline": np.asarray(baseline, float),
        "full": np.asarray(full, float),
        "linear": np.asarray(linear, float),
        "curvature": np.asarray(curvature, float),
    }


def finite_function_errors(
    news_path,
    scale,
    basis,
    weights,
    horizon=22,
    discount=1,
    *,
    reference=None,
    compressed_news=None,
):
    """Finite propagation errors for one retained coordinate.

    ``reference`` may provide the k-invariant baseline/full/linear values and
    ``compressed_news`` may provide the already accumulated raw-coordinate
    projection.  These execution caches do not alter the retained perturbation
    or any reported statistic.
    """
    whitened = news_path.news @ scale.invsqrt
    if compressed_news is not None:
        compressed = np.asarray(compressed_news, float)
        if compressed.shape != news_path.news.shape or not np.isfinite(compressed).all():
            raise ValueError("Cached compressed news must match the finite-function panel")
    elif np.asarray(basis).ndim == 3:
        scores = np.einsum("tp,tpk->tk", whitened, basis)
        compressed = np.einsum("tk,tpk->tp", scores, basis) @ scale.sqrt
    else:
        compressed = ((whitened @ basis) @ basis.T) @ scale.sqrt
    retained = []
    wrows = (
        np.repeat(np.asarray(weights)[None], len(whitened), axis=0)
        if np.asarray(weights).ndim == 1
        else np.asarray(weights)
    )
    reference = (
        finite_function_reference(news_path, weights, horizon, discount)
        if reference is None
        else reference
    )
    required = {"baseline", "full", "linear", "curvature"}
    if set(reference) != required or any(len(reference[key]) != len(whitened) for key in required):
        raise ValueError("Finite-function reference cache has an incompatible contract")
    for a0, y, uk, w, h0 in zip(
        news_path.reference_matrices,
        news_path.states,
        compressed,
        wrows,
        np.asarray(reference["baseline"], float),
        strict=True,
    ):
        hk, _ = propagation_value_gradient(a0 + unvec(uk, len(y)), y, w, horizon, discount)
        retained.append(hk - h0)
    return pd.DataFrame(
        {
            "full": np.asarray(reference["full"], float),
            "retained": retained,
            "linear": np.asarray(reference["linear"], float),
            "curvature": np.asarray(reference["curvature"], float),
        },
        index=news_path.index,
    )


def fixed_complement(sensitivity_basis, whitened_train_news, k, max_directions=5):
    """Three omitted sensitivity and two residual variation directions, frozen."""
    retained = sensitivity_basis[:, :k]
    candidates = [sensitivity_basis[:, j] for j in range(k, min(k + 3, sensitivity_basis.shape[1]))]
    residual = whitened_train_news - (whitened_train_news @ retained) @ retained.T
    _, singular, vt = np.linalg.svd(residual, full_matrices=False)
    raw_scale = np.linalg.norm(whitened_train_news, ord=2)
    positive = singular > max(1e-12, raw_scale * 1e-8)
    candidates += list(vt[positive][:2])
    chosen = []
    for candidate in candidates:
        v = candidate - retained @ (retained.T @ candidate)
        for prev in chosen:
            v -= prev * (prev @ v)
        norm = np.linalg.norm(v)
        if norm > 1e-10:
            chosen.append(v / norm)
        if len(chosen) == max_directions:
            break
    return np.column_stack(chosen) if chosen else np.empty((len(retained), 0))


def ordered_propagation(matrices, state, weights, discount=1.0):
    """Realized ordered path, strictly ex-post diagnostic, not an ex-ante feature."""
    y, value = np.asarray(state).copy(), 0.0
    for h, a in enumerate(matrices, 1):
        y = a @ y
        value += discount**h * (np.asarray(weights) @ y)
    return float(value)
