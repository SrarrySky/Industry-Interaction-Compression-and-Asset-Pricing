"""Regression tests for the test operators component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd

from src.models.operators import (
    NewsPath,
    coefficient_news,
    covariance_scale,
    finite_function_errors,
    fit_monthly_operators,
    learn_directions,
    ordered_propagation,
    propagation_value_gradient,
    retention_loss,
    unvec,
    vec,
)


def test_adjoint_matches_signed_finite_difference():
    """Verify the registered contract `test_adjoint_matches_signed_finite_difference` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(4)
    a = rng.normal(size=(4, 4)) * 0.16
    y = rng.normal(size=4)
    w = np.array([0.2, -0.1, 0.3, 0.6])
    value, g = propagation_value_gradient(a, y, w, 22, 0.97)
    perturb = rng.normal(size=(4, 4))
    hi = propagation_value_gradient(a + 1e-6 * perturb, y, w, 22, 0.97)[0]
    lo = propagation_value_gradient(a - 1e-6 * perturb, y, w, 22, 0.97)[0]
    np.testing.assert_allclose((hi - lo) / 2e-6, g @ vec(perturb), rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(unvec(vec(a), 4), a)
    assert np.isfinite(value)


def test_whitened_dual_coordinate_invariance():
    """Verify the registered contract `test_whitened_dual_coordinate_invariance` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(14)
    u = rng.normal(size=(90, 9))
    g = rng.normal(size=(90, 9))
    scale = covariance_scale(u)
    t = rng.normal(size=(9, 9)) + 3 * np.eye(9)
    transformed = t @ scale.covariance @ t.T
    e, v = np.linalg.eigh(transformed)
    root = (v * np.sqrt(e)) @ v.T
    inv = (v / np.sqrt(e)) @ v.T
    o = inv @ t @ scale.sqrt
    np.testing.assert_allclose(o @ o.T, np.eye(9), atol=1e-11)
    dual = g @ scale.sqrt
    dual_star = (g @ np.linalg.inv(t)) @ root
    np.testing.assert_allclose(dual_star, dual @ o.T, atol=1e-10)
    basis = learn_directions(g, scale, 3).basis
    np.testing.assert_allclose(
        retention_loss(dual, basis), retention_loss(dual_star, o @ basis), atol=1e-12
    )


def test_future_observations_cannot_change_past_checkpoints():
    """Verify the registered contract `test_future_observations_cannot_change_past_checkpoints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(88)
    index = pd.bdate_range("1997-01-01", periods=1200)
    d = pd.DataFrame(rng.normal(size=(1200, 3)) * 0.01, index=index)
    modified = d.copy()
    modified.loc["2000-01-01":] *= 12
    for method in ["rolling", "filter"]:
        first = fit_monthly_operators(d, train_end="1998-12", window=120, method=method)
        second = fit_monthly_operators(modified, train_end="1998-12", window=120, method=method)
        mask = first.index < "2000-01"
        np.testing.assert_allclose(first.matrices[mask], second.matrices[mask])
        n1, n2 = coefficient_news(first), coefficient_news(second)
        mask = n1.index < "2000-01"
        np.testing.assert_allclose(n1.predictions[mask], n2.predictions[mask])


def test_uncentered_gradient_preserves_constant_sensitive_direction():
    """Verify the registered contract `test_uncentered_gradient_preserves_constant_sensitive_direction` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(42)
    scale = covariance_scale(rng.normal(size=(100, 9)))
    g = np.repeat(np.arange(1, 10, dtype=float)[None], 50, axis=0)
    learned = learn_directions(g, scale, 3)
    assert retention_loss(g @ scale.sqrt, learned.basis[:, :1]) < 1e-20
    assert learned.eigenvalues[1] < 1e-20


def test_noncommuting_order_diagnostic_is_not_frozen():
    """Verify the registered contract `test_noncommuting_order_diagnostic_is_not_frozen` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    a = np.array([[0.5, 0.4], [0, 0.5]])
    b = np.array([[0.5, 0], [0.4, 0.5]])
    y = np.array([1.0, 0.0])
    w = np.array([1.0, 0.0])
    assert not np.isclose(ordered_propagation([a, b], y, w), ordered_propagation([b, a], y, w))


def test_finite_function_execution_cache_preserves_every_value():
    """Verify the registered contract `test_finite_function_execution_cache_preserves_every_value` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1104)
    n, periods = 3, 12
    news = rng.normal(scale=0.015, size=(periods, n * n))
    matrices = rng.normal(scale=0.04, size=(periods, n, n))
    states = rng.normal(size=(periods, n))
    path = NewsPath(
        pd.period_range("2001-01", periods=periods, freq="M"),
        np.zeros_like(news),
        np.zeros_like(news),
        news,
        np.zeros_like(news),
        matrices,
        states,
    )
    scale = covariance_scale(news)
    basis = np.linalg.qr(rng.normal(size=(n * n, 4)))[0]
    weights = rng.normal(size=n)
    original = finite_function_errors(path, scale, basis, weights, horizon=6, discount=0.98)
    whitened = news @ scale.invsqrt
    compressed = ((whitened @ basis) @ basis.T) @ scale.sqrt
    baselines = np.array(
        [
            propagation_value_gradient(a, y, weights, 6, 0.98)[0]
            for a, y in zip(matrices, states, strict=True)
        ]
    )
    reference = {
        "baseline": baselines,
        "full": original["full"].to_numpy(),
        "linear": original["linear"].to_numpy(),
        "curvature": original["curvature"].to_numpy(),
    }
    cached = finite_function_errors(
        path,
        scale,
        basis,
        weights,
        horizon=6,
        discount=0.98,
        reference=reference,
        compressed_news=compressed,
    )
    pd.testing.assert_frame_equal(original, cached)


def test_finite_function_reference_helper_preserves_every_value():
    """Verify the registered contract `test_finite_function_reference_helper_preserves_every_value` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    from src.models.operators import finite_function_reference

    rng = np.random.default_rng(1105)
    n, periods = 3, 10
    news = rng.normal(scale=0.015, size=(periods, n * n))
    path = NewsPath(
        pd.period_range("2002-01", periods=periods, freq="M"),
        np.zeros_like(news),
        np.zeros_like(news),
        news,
        np.zeros_like(news),
        rng.normal(scale=0.04, size=(periods, n, n)),
        rng.normal(size=(periods, n)),
    )
    scale = covariance_scale(news)
    basis = np.linalg.qr(rng.normal(size=(n * n, 3)))[0]
    weights = rng.normal(size=n)
    original = finite_function_errors(path, scale, basis, weights, horizon=5, discount=0.97)
    reference = finite_function_reference(path, weights, horizon=5, discount=0.97)
    whitened = news @ scale.invsqrt
    compressed = ((whitened @ basis) @ basis.T) @ scale.sqrt
    cached = finite_function_errors(
        path,
        scale,
        basis,
        weights,
        horizon=5,
        discount=0.97,
        reference=reference,
        compressed_news=compressed,
    )
    pd.testing.assert_frame_equal(original, cached)
