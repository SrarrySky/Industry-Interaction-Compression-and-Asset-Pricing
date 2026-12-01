"""Regression tests for the test kns component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd

from src.models.kns import l2_coefficients, sequential_kns_l2


def test_verified_author_l2_covariance_and_penalty_formula():
    """Verify the registered contract `test_verified_author_l2_covariance_and_penalty_formula` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(4)
    r = rng.normal(size=(120, 10)) * 0.03 + 0.005
    b, meta = l2_coefficients(r, 0.3)
    s = np.cov(r, rowvar=False)
    a = 10 / 130
    x = a * np.trace(s) / 10 * np.eye(10) + (1 - a) * s
    penalty = 12 * np.trace(x) / (120 * 0.3**2)
    np.testing.assert_allclose(b, np.linalg.solve(x + penalty * np.eye(10), r.mean(0)))
    assert np.isclose(meta["lambda"], penalty)


def test_sequential_kns_future_payoffs_cannot_fit_earlier_sdf():
    """Verify the registered contract `test_sequential_kns_future_payoffs_cannot_fit_earlier_sdf` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(8)
    idx = pd.period_range("1980-01", periods=180, freq="M")
    f = pd.DataFrame(rng.normal(size=(180, 8)) * 0.03 + 0.003, index=idx)
    market = pd.Series(rng.normal(size=180) * 0.04 + 0.004, index=idx)
    test = pd.DataFrame(rng.normal(size=(180, 5)) * 0.04, index=idx)
    rf = pd.Series(0.002, index=idx)
    a = sequential_kns_l2(f, test, market, rf, evaluation_start="1990-01")
    changed = test.copy()
    changed.loc["1992-01":] += 12
    b = sequential_kns_l2(f, changed, market, rf, evaluation_start="1990-01")
    np.testing.assert_allclose(a.sdf, b.sdf)
    assert len(a.sdf.dropna()) == 60
    assert a.diagnostics.rf_training_error.abs().max() < 1e-12
