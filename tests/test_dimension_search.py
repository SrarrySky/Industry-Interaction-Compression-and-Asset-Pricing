"""Regression tests for the test dimension search component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pytest

from src.models.dimension_search import (
    budget_report,
    candidate_values,
    dimension_manifest,
    first_order_structural_rank,
    first_order_structural_space,
    orthogonal_residual_fraction,
    pricing_identification_count,
    rank_threshold,
    resolve_candidates,
)
from src.models.operators import covariance_scale


def _scale(p: int, periods: int = 80) -> object:
    """Build the controlled fixture required by `_scale`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param p: Input argument used by this operation.
    :param periods: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(3)
    return covariance_scale(rng.normal(size=(periods, p)))


def test_full_integer_grid_is_truncated_by_training_columns():
    """Verify the registered contract `test_full_integer_grid_is_truncated_by_training_columns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1)
    p = 144
    gradients = rng.normal(size=(50, p))
    manifest = dimension_manifest("P", gradients, _scale(p), 144)
    assert manifest.execution_limit == 50
    assert manifest.truncated_by == "n_gradient_columns"
    assert resolve_candidates(144, manifest.execution_limit) == list(range(1, 51))
    assert candidate_values(144)[-1] == 144


def test_explicit_sparse_grid_cannot_exceed_the_execution_limit():
    """Verify the registered contract `test_explicit_sparse_grid_cannot_exceed_the_execution_limit` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    values = resolve_candidates([1, 5, 12, 80], 50)
    assert values == [1, 5, 12]
    with pytest.raises(ValueError, match="inside the actual execution limit"):
        resolve_candidates([60, 80], 50)


def test_zero_sensitivity_is_not_runable():
    """Verify the registered contract `test_zero_sensitivity_is_not_runable` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    p = 9
    gradients = np.zeros((40, p))
    with pytest.raises(ValueError, match="numerically zero"):
        dimension_manifest("P", gradients, _scale(p), 9)


def test_rank_threshold_uses_absolute_and_relative_floors():
    """Verify the registered contract `test_rank_threshold_uses_absolute_and_relative_floors` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    singular = np.array([10.0, 1.0, 1e-9])
    assert rank_threshold(singular, 0.0, 1e-8) == pytest.approx(1e-7)
    assert rank_threshold(singular, 0.5, 1e-8) == 0.5


def test_uncentered_constant_gradients_have_rank_one_not_t_minus_one():
    """Verify the registered contract `test_uncentered_constant_gradients_have_rank_one_not_t_minus_one` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    p = 4
    gradients = np.repeat(np.arange(1, 5, dtype=float)[None], 30, axis=0)
    manifest = dimension_manifest("P", gradients, _scale(p), 10)
    assert manifest.numerical_rank == 1
    assert manifest.execution_limit == 1


def test_three_budget_conventions_are_reported_together():
    """Verify the registered contract `test_three_budget_conventions_are_reported_together` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    report = budget_report(12, 12, 144)
    assert report["k_over_n"] == pytest.approx(1.0)
    assert report["k_over_p"] == pytest.approx(12 / 144)


def test_first_order_structural_space_has_rank_n_and_removes_h1_sensitivity():
    """Verify the registered contract `test_first_order_structural_space_has_rank_n_and_removes_h1_sensitivity` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    n = 5
    rng = np.random.default_rng(7)
    omega = rng.normal(size=(n * n, n * n))
    omega = omega @ omega.T
    values, vectors = np.linalg.eigh(omega)
    omega_sqrt = (vectors * np.sqrt(values)) @ vectors.T
    weights = rng.random(n)
    basis = first_order_structural_space(omega_sqrt, weights)
    assert basis.shape[1] == n
    assert first_order_structural_rank(n) == n
    states = rng.normal(size=(40, n))
    gradients = states @ np.kron(np.eye(n), weights[:, None]).T @ omega_sqrt.T
    assert orthogonal_residual_fraction(gradients, basis) < 1e-20


def test_pricing_count_bound_matches_the_declared_asset_menu():
    """Verify the registered contract `test_pricing_count_bound_matches_the_declared_asset_menu` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    bound = pricing_identification_count(25, 6, 17)
    assert bound["max_k_full_rank"] == 18
    assert bound["max_k_with_residual_df"] == 17
    assert bound["full_column_rank_feasible"]
    assert pricing_identification_count(25, 4, 19)["max_k_with_residual_df"] == 19
    assert pricing_identification_count(25, 4, 20)["max_k_full_rank"] == 20
    assert not pricing_identification_count(12, 6, 12)["full_column_rank_feasible"]
