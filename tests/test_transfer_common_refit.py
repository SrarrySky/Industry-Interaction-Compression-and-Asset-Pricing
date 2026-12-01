"""Regression tests for the test transfer common refit component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.datasets.ashare import COMMON_INDUSTRIES
from src.equities.transfer import (
    _moving_block_index_matrix,
    common_refit_transfer,
    component_interval,
    coordinate_invariance_audit,
)
from src.experiments.inference import moving_block_indices


def test_coordinate_invariance_audit_passes_the_declared_contract():
    """Verify the registered contract `test_coordinate_invariance_audit_passes_the_declared_contract` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    audit = coordinate_invariance_audit(seed=5)
    assert audit["max_abs_function_value_error"] < 1e-10
    assert audit["max_abs_directional_derivative_error"] < 1e-12
    assert audit["max_abs_affine_recursion_error"] < 1e-12
    assert audit["max_abs_whitened_map_orthogonality"] < 1e-10
    assert audit["max_abs_retention_invariance"] < 1e-10


def test_vectorized_transfer_resamples_match_scalar_addresses_and_joint_bounds():
    """Verify the registered contract `test_vectorized_transfer_resamples_match_scalar_addresses_and_joint_bounds` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    periods, block_length, repetitions, seed = 36, 6, 199, 17
    scalar_rng = np.random.default_rng(seed)
    scalar_indices = np.array(
        [
            moving_block_indices(periods, block_length, scalar_rng)
            for _ in range(repetitions)
        ]
    )
    vector_indices = _moving_block_index_matrix(
        periods, block_length, repetitions, np.random.default_rng(seed)
    )
    np.testing.assert_array_equal(vector_indices, scalar_indices)

    rng = np.random.default_rng(23)
    components = pd.DataFrame(
        {
            "month": pd.period_range("2010-01", periods=periods, freq="M").astype(str),
            "sensitivity_numerator": rng.random(periods),
            "sensitivity_denominator": rng.random(periods) + 1,
            "functional_numerator": rng.random(periods),
            "functional_denominator": rng.random(periods) + 1,
        }
    )
    result = component_interval(
        components,
        block_length=block_length,
        repetitions=repetitions,
        seed=seed,
        sensitivity_tolerance=float("inf"),
        functional_tolerance=float("inf"),
    )
    values = components.iloc[:, 1:].to_numpy(float)
    sampled = values[scalar_indices].sum(axis=1)
    draws = np.column_stack(
        [sampled[:, 0] / sampled[:, 1], np.sqrt(sampled[:, 2] / sampled[:, 3])]
    )
    total = values.sum(axis=0)
    estimate = np.array([total[0] / total[1], np.sqrt(total[2] / total[3])])
    expected = estimate - np.quantile(draws - estimate, 0.025, axis=0)
    np.testing.assert_allclose(
        [result["sensitivity_upper"], result["functional_upper"]], expected
    )
    assert result["joint_pass"] is True
    rejected = component_interval(
        components,
        block_length=block_length,
        repetitions=repetitions,
        seed=seed,
        sensitivity_tolerance=float("inf"),
        functional_tolerance=result["functional_upper"] - 1e-12,
    )
    assert rejected["joint_pass"] is False


def _synthetic_paths(tmp_path, n=12, months=48):
    """Build the controlled fixture required by `_synthetic_paths`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param tmp_path: Input argument used by this operation.
    :param n: Input argument used by this operation.
    :param months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(8)
    p = n * n
    index = pd.period_range("2000-01", periods=months, freq="M")
    us_dir, cn_dir, bundle_dir = tmp_path / "us", tmp_path / "cn", tmp_path / "bundle"
    for directory in (us_dir, cn_dir, bundle_dir):
        directory.mkdir()
    basis = np.linalg.qr(rng.normal(size=(p, 4)))[0]
    np.savez_compressed(
        us_dir / "operator_path.npz",
        basis=basis,
        omega=np.eye(p),
        omega_sqrt=np.eye(p),
        omega_invsqrt=np.eye(p),
        centre=np.full(n, 0.01),
        industry_scale=np.full(n, 0.02),
    )
    (us_dir / "configuration.json").write_text(json.dumps({"functional": {"weights": "equal"}}))
    (us_dir / "summary.json").write_text(
        json.dumps(
            {
                "selected_k": 2,
                "fallback_k": None,
                "downstream_k": 2,
                "h1_status": "provisional_conditional_validation",
                "test_months_accessed": 0,
            }
        )
    )
    (us_dir / "input_manifest.json").write_text(
        json.dumps({"canonical_files": {"industry_daily": {"columns": list(COMMON_INDUSTRIES)}}})
    )
    matrices = rng.normal(size=(months + 1, n, n)) * 0.1
    intercepts = rng.normal(size=(months + 1, n)) * 0.01
    states = rng.normal(size=(months + 1, n))
    news = rng.normal(scale=1e-4, size=(months, p))
    np.savez_compressed(
        cn_dir / "operator_path.npz",
        centre=np.full(n, 0.02),
        industry_scale=np.full(n, 0.03),
        matrices=matrices,
        intercepts=intercepts,
        states=states,
        news=news,
        predictions=np.zeros_like(news),
        delta=news,
        gradients=rng.normal(size=(months, p)),
        months=index.astype(str).to_numpy(dtype="U7"),
    )
    (cn_dir / "configuration.json").write_text(json.dumps({"splits": {"train_end": "2001-12"}}))
    (cn_dir / "summary.json").write_text(json.dumps({"test_months_accessed": 0}))
    (bundle_dir / "manifest.json").write_text(json.dumps({"schema_version": 1}))
    weights = pd.DataFrame(
        1 / n, index=pd.period_range("1999-12", periods=months, freq="M"), columns=COMMON_INDUSTRIES
    )
    bundle = SimpleNamespace(
        industry_daily=pd.DataFrame(columns=COMMON_INDUSTRIES),
        aggregation_weights_monthly=weights,
    )
    return us_dir, cn_dir, bundle_dir, bundle, index


def test_common_refit_refuses_old_fitted_cache_without_raw_returns(tmp_path, monkeypatch):
    """Verify the registered contract `test_common_refit_refuses_old_fitted_cache_without_raw_returns` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    us_dir, cn_dir, bundle_dir, bundle, index = _synthetic_paths(tmp_path)
    monkeypatch.setattr("src.equities.stock_project.load_separated_bundle", lambda _: bundle)
    with pytest.raises(ValueError, match="fresh operator path"):
        common_refit_transfer(
            us_dir,
            cn_dir,
            bundle_dir,
            tmp_path / "transfer",
            candidates=[1, 2],
            validation_start="2002-01",
            validation_end="2003-12",
            horizon=2,
        )


def test_common_refit_reestimates_raw_returns_and_both_same_function_endpoints(
    tmp_path, monkeypatch
):
    """Verify the registered contract `test_common_refit_reestimates_raw_returns_and_both_same_function_endpoints` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    us_dir, cn_dir, bundle_dir, bundle, index = _synthetic_paths(tmp_path)
    dates = pd.bdate_range("2000-01-01", "2003-12-31")
    rng = np.random.default_rng(42)
    raw = rng.normal(scale=0.01, size=(len(dates), 12))
    for t in range(1, len(raw)):
        raw[t] += 0.2 * raw[t - 1]
    np.savez_compressed(
        us_dir / "operator_path.npz",
        industry_daily_values=raw,
        industry_daily_dates=dates.to_numpy(),
        industry_names=np.array(COMMON_INDUSTRIES),
    )
    config = dict(
        splits=dict(
            train_start="2000-01",
            train_end="2001-12",
            validation_start="2002-01",
            validation_end="2003-12",
        ),
        operator=dict(
            window=60,
            ridge_grid=[0.01, 0.1],
            method="rolling",
            news_history=12,
            news_shrink_to_rw=0.8,
        ),
        functional=dict(horizon=2, discount=1.0, weights="equal"),
        directions=dict(eta=0.5, kappa=1e-6, configuration_cap=4),
    )
    for path in (us_dir, cn_dir):
        (path / "configuration.json").write_text(json.dumps(config))
    bundle.industry_daily = pd.DataFrame(raw * 1.7 + 0.001, index=dates, columns=COMMON_INDUSTRIES)
    bundle.aggregation_weights_monthly = pd.DataFrame(
        np.ones((len(index) + 1, 12)) / 12,
        index=pd.period_range("1999-12", periods=len(index) + 1, freq="M"),
        columns=COMMON_INDUSTRIES,
    )
    monkeypatch.setattr("src.equities.stock_project.load_separated_bundle", lambda _: bundle)
    # A refit consumes completed parents without hashing their model outputs.
    for parent in (us_dir, cn_dir):
        (parent / "run_manifest.json").write_text(
            json.dumps(dict(status="completed"))
        )
    destination = tmp_path / "transfer"
    curve = common_refit_transfer(
        us_dir,
        cn_dir,
        bundle_dir,
        destination,
        candidates=[1, 2],
        validation_start="2002-01",
        validation_end="2003-12",
        horizon=2,
        repetitions=19,
        workers=4,
    )
    frame = pd.read_csv(curve)
    assert set(frame.branch) == {"common_function", "local_weights"}
    assert frame.sensitivity_loss.between(0, 1).all()
    assert np.isfinite(frame.functional_relative_rms).all()
    manifest = json.loads((destination / "transfer_manifest.json").read_text())
    assert manifest["source_common_function_relearned"]
    saved = np.load(destination / "common_refit_objects.npz")
    assert saved["target_matrices"].shape[1:] == (12, 12)
    assert (destination / "transfer_monthly_components.csv").is_file()
