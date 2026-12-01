"""Regression tests for the test pipeline component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd
import pytest

from src.experiments.inference import moving_block_indices
from src.experiments.pipeline import (
    _annual_directions,
    _dimension_decision,
    apply_industry_missing_policy,
    ratio_bound,
    run_public,
)
from src.models.operators import covariance_scale, learn_directions


def test_dimension_decision_uses_smallest_passing_candidate():
    """Verify the registered contract `test_dimension_decision_uses_smallest_passing_candidate` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    selection = [
        {
            "k": 5,
            "sensitivity_upper_conditional": 0.08,
            "functional_rms_relative": 0.07,
            "passes_provisional_validation": True,
        },
        {
            "k": 3,
            "sensitivity_upper_conditional": 0.09,
            "functional_rms_relative": 0.09,
            "passes_provisional_validation": True,
        },
    ]
    assert _dimension_decision(selection, 0.1, 0.1) == (
        3,
        None,
        3,
        "selected_passing_candidate",
    )


def test_dimension_decision_uses_nearest_failed_candidate_downstream():
    """Verify the registered contract `test_dimension_decision_uses_nearest_failed_candidate_downstream` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    selection = [
        {
            "k": 20,
            "sensitivity_upper_conditional": 0.105,
            "functional_rms_relative": 0.116,
            "passes_provisional_validation": False,
        },
        {
            "k": 21,
            "sensitivity_upper_conditional": 0.0894,
            "functional_rms_relative": 0.1158,
            "passes_provisional_validation": False,
        },
        {
            "k": 36,
            "sensitivity_upper_conditional": 0.0541,
            "functional_rms_relative": 0.1391,
            "passes_provisional_validation": False,
        },
    ]
    assert _dimension_decision(selection, 0.1, 0.1) == (
        None,
        21,
        21,
        "nearest_candidate_fallback",
    )


def test_calendar_annual_update_cannot_use_future_year_sensitivities():
    """Verify the registered contract `test_calendar_annual_update_cannot_use_future_year_sensitivities` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(70)
    dates = pd.period_range("1990-01", periods=240, freq="M")
    g = rng.normal(size=(240, 16))
    scale = covariance_scale(rng.normal(size=(150, 16)))
    initial = learn_directions(g[dates < "2000-01"], scale, 3).basis
    a = _annual_directions(g, dates, scale, initial, 3, "2000-01")
    changed = g.copy()
    changed[dates >= "2005-01"] *= 17
    b = _annual_directions(changed, dates, scale, initial, 3, "2000-01")
    np.testing.assert_allclose(a[dates < "2005-01"], b[dates < "2005-01"])


def test_zero_economic_function_cannot_pass_by_arbitrary_ratio_denominator():
    """Verify the registered contract `test_zero_economic_function_cannot_pass_by_arbitrary_ratio_denominator` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    bound = ratio_bound(np.zeros((120, 2)), 12, 100, np.random.default_rng(1))
    assert np.isnan(bound)


def test_vectorized_ratio_bound_preserves_scalar_block_protocol():
    """Verify the registered contract `test_vectorized_ratio_bound_preserves_scalar_block_protocol` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(1115)
    components = rng.uniform(0.01, 2.0, size=(80, 2))
    actual = ratio_bound(components, 8, 47, np.random.default_rng(42), kind="functional")
    reference_rng = np.random.default_rng(42)
    draws = []
    for _ in range(47):
        index = moving_block_indices(len(components), 8, reference_rng)
        ratio = components[index, 0].sum() / components[index, 1].sum()
        draws.append(np.sqrt(ratio))
    estimate = np.sqrt(components[:, 0].sum() / components[:, 1].sum())
    expected = 2 * estimate - np.quantile(draws, 0.05, method="linear")
    assert actual == pytest.approx(expected, rel=1e-14, abs=1e-15)


def test_registered_industry_missing_row_is_dropped_and_audited():
    """Verify the registered contract `test_registered_industry_missing_row_is_dropped_and_audited` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    dates = pd.to_datetime(["1971-03-10", "1971-03-11", "1971-03-12"])
    daily = pd.DataFrame({"Softw": [0.01, np.nan, 0.02], "Other": [0.0, 0.01, 0.0]}, index=dates)
    config = {
        "data_quality": {
            "industry_daily_missing": {
                "policy": "drop_rows",
                "expected_locations": [{"date": "1971-03-11", "column": "Softw"}],
            }
        }
    }
    cleaned, audit = apply_industry_missing_policy(daily, config)
    assert cleaned.index.tolist() == [dates[0], dates[2]]
    assert audit["missing_cells"] == 1
    assert audit["dropped_dates"] == ["1971-03-11"]


def test_industry_missing_policy_rejects_unregistered_change():
    """Verify the registered contract `test_industry_missing_policy_rejects_unregistered_change` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    daily = pd.DataFrame({"Softw": [np.nan]}, index=pd.to_datetime(["1971-03-12"]))
    config = {
        "data_quality": {
            "industry_daily_missing": {
                "policy": "drop_rows",
                "expected_locations": [{"date": "1971-03-11", "column": "Softw"}],
            }
        }
    }
    with pytest.raises(ValueError, match="differ"):
        apply_industry_missing_policy(daily, config)


def test_real_test_requires_explicit_label_before_any_computation(tmp_path):
    """Verify the registered contract `test_real_test_requires_explicit_label_before_any_computation` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with pytest.raises(ValueError, match="explicit"):
        run_public(None, {}, tmp_path / "missing-label", phase="test")
    with pytest.raises(ValueError, match="registered"):
        run_public(None, {}, tmp_path / "missing-freeze", phase="test", test_mode="confirmatory")
