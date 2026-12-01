"""Finite-VMA generalized FEVD decomposed into disjoint frequency bands.

This is a frequency-connectedness control on the declared input VAR. It is NOT
Barunik--Ellington's stock-RV / QBLL Dynamic Network Risk portfolio estimator.
The bands sum exactly to the finite-horizon row-normalized generalized FEVD
(up to FFT roundoff); within-band and frequency-weighted measures are separate.
"""

from __future__ import annotations

import numpy as np


def frequency_fevd(coefficients, covariance, *, horizon=256, n_fft=1024, split_period=5):
    """Implement the `frequency_fevd` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param coefficients: Input argument used by this operation.
    :param covariance: Input argument used by this operation.
    :param horizon: Input argument used by this operation.
    :param n_fft: Input argument used by this operation.
    :param split_period: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    a, sigma = np.asarray(coefficients, float), np.asarray(covariance, float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[1] != a.shape[2] or sigma.shape != a.shape[1:]:
        raise ValueError("VAR and covariance dimensions disagree")
    if horizon < 1 or n_fft < horizon or n_fft % 2 or split_period <= 2:
        raise ValueError("Require even FFT length >= finite VMA horizon and split period >2")
    if not np.isfinite(a).all() or not np.isfinite(sigma).all():
        raise ValueError("Finite VAR and covariance required")
    if not np.allclose(sigma, sigma.T) or np.linalg.eigvalsh(sigma).min() <= 0:
        raise ValueError("Positive definite symmetric innovation covariance required")
    n, lags = a.shape[1], len(a)
    phi = np.zeros((horizon, n, n))
    phi[0] = np.eye(n)
    with np.errstate(over="raise", invalid="raise"):
        for h in range(1, horizon):
            phi[h] = sum(
                (a[j - 1] @ phi[h - j] for j in range(1, min(h, lags) + 1)), np.zeros((n, n))
            )
        spectrum = np.fft.rfft(phi, n=n_fft, axis=0) @ sigma
        density = np.abs(spectrum) ** 2 / np.diag(sigma)[None, None, :]
    # Real-valued VMA: combine negative frequencies and positive conjugates.
    quadrature = np.full(len(density), 2.0 / n_fft)
    quadrature[[0, -1]] = 1.0 / n_fft
    mass = density * quadrature[:, None, None]
    full = mass.sum(axis=0)
    row_total = full.sum(axis=1)
    if (row_total <= 0).any() or not np.isfinite(full).all():
        raise ValueError("Degenerate or overflowing frequency mass")
    frequency = np.fft.rfftfreq(n_fft) * 2 * np.pi
    cutoff = 2 * np.pi / split_period
    selectors = {"long": frequency < cutoff, "short": frequency >= cutoff}
    result = {name: mass[mask].sum(axis=0) / row_total[:, None] for name, mask in selectors.items()}
    result["full"] = full / row_total[:, None]
    return result


def band_summary(theta):
    """Implement the `band_summary` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param theta: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    values = np.asarray(theta, float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Square finite frequency contribution required")
    off = values.copy()
    np.fill_diagonal(off, 0)
    total = values.sum()
    return dict(
        frequency_weighted_total_percent=float(100 * off.sum() / len(values)),
        within_band_total_percent=float(100 * off.sum() / total) if total > 0 else None,
        band_variance_weight=float(total / len(values)),
        received_percent=(100 * off.sum(1)).tolist(),
        transmitted_percent=(100 * off.sum(0)).tolist(),
    )
