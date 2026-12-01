"""Regression tests for the test data component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.datasets.data import (
    SOURCES,
    PublicDataBundle,
    compound_daily_returns,
    download_source,
    excess_returns,
    load_public_bundle,
    parse_french_csv,
    save_public_bundle,
)


def test_french_selects_value_block_converts_units_and_codes():
    """Verify the registered contract `test_french_selects_value_block_converts_units_and_codes` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    content = """Header snapshot
 Average Value Weighted Returns -- Monthly
,A,B
200001,1.25,-99.99
200002,-100,-999

 Average Equal Weighted Returns -- Monthly
,A,B
200001,99,99

 Annual Returns
,A,B
2000,88,88
"""
    result = parse_french_csv(content, frequency="monthly", section="value", expected_columns=2)
    assert result.index.equals(pd.period_range("2000-01", "2000-02", freq="M", name="date"))
    assert result.iloc[0, 0] == 0.0125
    assert result.iloc[1, 0] == -1
    assert result.B.isna().all()
    assert len(result) == 2


@pytest.mark.parametrize(
    "content",
    [
        ",A\n200001,1\n200001,2\n",
        ",A\n200002,1\n200001,2\n",
        ",A\n200001,not-a-number\n",
        ",A\n200001,1,2\n",
        ",A\n200013,1\n",
        ",A\n200001,inf\n",
    ],
)
def test_french_rejects_schema_or_time_corruption(content):
    """Verify the registered contract `test_french_rejects_schema_or_time_corruption` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param content: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with pytest.raises(ValueError):
        parse_french_csv(content, frequency="monthly")


def test_daily_compounding_requires_complete_month():
    """Verify the registered contract `test_daily_compounding_requires_complete_month` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    index = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"])
    frame = pd.DataFrame({"A": [0.1, -0.1, 0.05], "B": [0.1, np.nan, 0.05]}, index=index)
    monthly = compound_daily_returns(frame)
    assert monthly.loc["2020-01", "A"] == pytest.approx(-0.01)
    assert np.isnan(monthly.loc["2020-01", "B"])
    assert monthly.loc["2020-02", "B"] == pytest.approx(0.05)


def test_rf_alignment_missing_and_no_implicit_percent_conversion():
    """Verify the registered contract `test_rf_alignment_missing_and_no_implicit_percent_conversion` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    index = pd.period_range("2020-01", periods=2, freq="M")
    returns = pd.DataFrame({"A": [0.1, 0.2]}, index=index)
    rf = pd.Series([0.01, 0.02], index=index)
    assert excess_returns(returns, rf).A.tolist() == pytest.approx([0.09, 0.18])
    with pytest.raises(ValueError, match="missing"):
        excess_returns(returns, rf.iloc[:1])


def test_cache_checksum_failure_closes_without_network(tmp_path):
    """Verify the registered contract `test_cache_checksum_failure_closes_without_network` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    spec = SOURCES["industry_daily"]
    path = tmp_path / spec.filename
    path.write_bytes(b"tampered")
    path.with_name(path.name + ".json").write_text(
        json.dumps({"url": "different", "sha256": "invalid"})
    )
    with pytest.raises(ValueError, match="mismatch"):
        download_source(spec, tmp_path)


def test_canonical_roundtrip_and_tamper_detection(tmp_path):
    """Verify the registered contract `test_canonical_roundtrip_and_tamper_detection` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    daily = pd.DataFrame(
        {"A": [0.1, -0.1]}, index=pd.date_range("2000-01-03", periods=2, name="date")
    )
    monthly = pd.DataFrame(
        {"A": [0.01, 0.02]}, index=pd.period_range("2000-01", periods=2, freq="M", name="date")
    )
    bundle = PublicDataBundle(daily, monthly, monthly.copy(), monthly.copy(), {"schema_version": 1})
    save_public_bundle(bundle, tmp_path)
    loaded = load_public_bundle(tmp_path)
    pd.testing.assert_frame_equal(loaded.industry_daily, daily, check_freq=False)
    pd.testing.assert_frame_equal(loaded.factors_monthly, monthly)
    path = tmp_path / "industry_daily.csv"
    path.write_text(path.read_text().replace("0.1", "0.9"))
    with pytest.raises(ValueError, match="checksum"):
        load_public_bundle(tmp_path)
