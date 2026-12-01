"""Regression tests for the test representation component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pytest

from src.models.operators import propagation_value_gradient, vec
from src.models.representation import (
    coordinate_map,
    eigen_gap,
    projection_distance,
    source_aging_decomposition,
    symmetric_sqrt,
    transform_covariance,
    transform_gradient,
    transform_news,
    transform_operator,
    transform_weights,
    weighted_overlap,
    whitened_basis_map,
)


def _mapping(n=5, seed=11, shift=False):
    """Build the controlled fixture required by `_mapping`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param n: Input argument used by this operation.
    :param seed: Input argument used by this operation.
    :param shift: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(seed)
    target_scale = 0.4 + rng.random(n)
    common_scale = 0.8 + rng.random(n)
    centre = rng.normal(size=n)
    target_centre = centre + (rng.normal(size=n) if shift else 0.0)
    return coordinate_map(target_centre, target_scale, centre, common_scale)


def test_operator_news_gradient_and_weight_transforms_preserve_the_function():
    """Verify the registered contract `test_operator_news_gradient_and_weight_transforms_preserve_the_function` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    n = 5
    rng = np.random.default_rng(4)
    mapping = _mapping(n)
    matrix = rng.normal(size=(n, n)) * 0.1
    state = rng.normal(size=n)
    weights = rng.random(n) + 0.1
    transformed_matrix, _ = transform_operator(matrix, np.zeros(n), mapping)
    transformed_state = mapping.matrix @ state
    transformed_weights = transform_weights(weights, mapping)
    value, gradient = propagation_value_gradient(matrix, state, weights, horizon=8)
    star_value, star_gradient = propagation_value_gradient(
        transformed_matrix, transformed_state, transformed_weights, horizon=8
    )
    np.testing.assert_allclose(star_value, value, rtol=1e-10, atol=1e-12)
    perturb = rng.normal(size=(n, n))
    np.testing.assert_allclose(
        star_gradient @ transform_news(vec(perturb), mapping),
        gradient @ vec(perturb),
        rtol=1e-10,
        atol=1e-12,
    )


def test_affine_intercept_transport_satisfies_the_recursion():
    """Verify the registered contract `test_affine_intercept_transport_satisfies_the_recursion` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    n = 4
    rng = np.random.default_rng(9)
    mapping = _mapping(n, shift=True)
    matrix = rng.normal(size=(n, n)) * 0.1
    intercept = rng.normal(size=n) * 0.01
    state = rng.normal(size=n)
    transformed_matrix, transformed_intercept = transform_operator(matrix, intercept, mapping)
    transformed_state = mapping.matrix @ state + mapping.shift
    left = transformed_intercept + transformed_matrix @ transformed_state
    right = mapping.matrix @ (intercept + matrix @ state) + mapping.shift
    np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-13)


def test_whitened_basis_map_is_orthogonal_and_preserves_retention():
    """Verify the registered contract `test_whitened_basis_map_is_orthogonal_and_preserves_retention` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    n = 4
    rng = np.random.default_rng(12)
    mapping = _mapping(n)
    covariance = rng.normal(size=(n * n, n * n))
    covariance = covariance @ covariance.T / (n * n)
    transported = transform_covariance(covariance, mapping)
    mapped = whitened_basis_map(mapping, transported, covariance)
    np.testing.assert_allclose(mapped @ mapped.T, np.eye(len(mapped)), atol=1e-10)
    local_sensitivity = rng.normal(size=(30, n * n))
    common_sensitivity = transform_gradient(local_sensitivity, mapping)
    basis = np.linalg.qr(rng.normal(size=(n * n, 2)))[0]
    from src.models.operators import retention_loss

    local = retention_loss(local_sensitivity @ symmetric_sqrt(covariance), basis)
    common = retention_loss(common_sensitivity @ symmetric_sqrt(transported), mapped @ basis)
    assert local == pytest.approx(common, abs=1e-11)


def test_weighted_overlap_separates_angle_from_mass():
    # Two local directions with 99:1 target mass; the source only retains the
    # strong direction and replaces the weak one with an orthogonal direction.
    """Verify the registered contract `test_weighted_overlap_separates_angle_from_mass` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    local = np.eye(3, 2)
    source = np.column_stack([np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])])
    mass = np.diag([0.99, 0.01, 1e-12])
    result = weighted_overlap(source, local, mass)
    assert result["overlap"] == pytest.approx(0.99, abs=1e-8)
    assert result["local_mass"] == pytest.approx(1.0 - 1e-12)
    assert result["full_retention"] == pytest.approx(0.99, abs=1e-8)


def test_projection_distance_and_eigengap_are_reported_on_a_common_scale():
    """Verify the registered contract `test_projection_distance_and_eigengap_are_reported_on_a_common_scale` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    basis = np.eye(4, 2)
    assert projection_distance(basis, basis) == pytest.approx(0.0)
    root = 1 / np.sqrt(2)
    rotated = np.array([[root, 0.0], [0.0, 1.0], [root, 0.0], [0.0, 0.0]])
    # ||A'B||_F^2 = 1.5, so the normalized distance is sqrt(4-3)/2 = 0.5.
    assert projection_distance(basis, rotated) == pytest.approx(0.5)
    assert eigen_gap(np.array([5.0, 3.0, 1.0]), 1) == 2.0


def test_source_aging_decomposition_reconciles_exactly():
    """Verify the registered contract `test_source_aging_decomposition_reconciles_exactly` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    result = source_aging_decomposition(0.12, 0.09, 0.05)
    assert result["reconciliation_error"] < 1e-14
    assert result["source_aging"] == pytest.approx(0.03)
    assert result["contemporaneous_source"] == pytest.approx(0.04)
