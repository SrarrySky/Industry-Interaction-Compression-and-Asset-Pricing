"""Regression tests for the test stocks component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd
import pytest

from src.equities.stocks import (
    aggregate_monthly_stocks,
    asof_classification,
    asof_disclosures,
    assign_groups,
    build_characteristic_portfolios,
    build_industry_returns,
    compound_delisting,
    prepare_stock_panel,
)


def test_security_hash_stable_under_history_expansion_and_role_swap():
    """Verify the registered contract `test_security_hash_stable_under_history_expansion_and_role_swap` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    original = pd.Series(["0001", "0002", "0001"])
    roles = assign_groups(original, salt="frozen-v1")
    assert roles.iloc[0] == roles.iloc[2]
    expanded = assign_groups(pd.Series(["NEW", "0002", "0001"]), salt="frozen-v1")
    assert roles.iloc[0] == expanded.iloc[2]
    assert roles.iloc[1] == expanded.iloc[1]
    swapped = assign_groups(original, salt="frozen-v1", swap=True)
    assert swapped.eq(roles.map({"donor": "test", "test": "donor"})).all()
    with pytest.raises(ValueError, match="strings"):
        assign_groups(pd.Series([1, 2]), salt="v1")


def test_delisting_compounded_once_and_missing_not_ignored():
    """Verify the registered contract `test_delisting_compounded_once_and_missing_not_ignored` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    ret = pd.Series([0.1, np.nan, -0.1, 0.1])
    dlret = pd.Series([-0.5, -1, np.nan, np.nan])
    flags = pd.Series([True, True, False, True])
    with pytest.raises(ValueError, match="missing DLRET"):
        compound_delisting(ret, dlret, delisted=flags)
    result = compound_delisting(ret, dlret, delisted=flags, missing_delisting="nan")
    assert result.iloc[0] == pytest.approx(-0.45)
    assert result.iloc[1] == -1
    assert result.iloc[2] == -0.1
    assert np.isnan(result.iloc[3])
    already = compound_delisting(ret, dlret, delisted=flags, returns_include_delisting=True)
    pd.testing.assert_series_equal(already, ret.rename("total_return"))


def test_future_effective_classification_and_later_revision_do_not_leak():
    """Verify the registered contract `test_future_effective_classification_and_later_revision_do_not_leak` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    observations = pd.DataFrame(
        {
            "permanent_id": ["A"] * 4,
            "date": ["2020-01-15", "2020-02-05", "2020-02-15", "2020-03-01"],
        }
    )
    history = pd.DataFrame(
        {
            "permanent_id": ["A", "A"],
            "valid_from": ["2019-01-01", "2020-02-01"],
            "valid_to": [None, None],
            "published_at": ["2019-01-01", "2020-02-10"],
            "industry": ["OLD", "NEW"],
        }
    )
    attached = asof_classification(observations, history)
    assert attached.industry.tolist() == ["OLD", "OLD", "NEW", "NEW"]


def test_disclosure_not_available_before_announcement_and_restatement():
    """Verify the registered contract `test_disclosure_not_available_before_announcement_and_restatement` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    observations = pd.DataFrame(
        {"permanent_id": ["A"] * 3, "date": ["2020-03-01", "2020-04-01", "2021-01-01"]}
    )
    disclosures = pd.DataFrame(
        {
            "permanent_id": ["A", "A"],
            "fiscal_period_end": ["2019-12-31"] * 2,
            "published_at": ["2020-03-15", "2020-12-15"],
            "book_equity": [10.0, 12.0],
        }
    )
    attached = asof_disclosures(observations, disclosures, value_columns=["book_equity"])
    assert np.isnan(attached.book_equity.iloc[0])
    assert attached.book_equity.iloc[1:].tolist() == [10.0, 12.0]
    missing_date = disclosures.copy()
    missing_date.loc[0, "published_at"] = None
    with pytest.raises(ValueError, match="publication"):
        asof_disclosures(observations, missing_date, value_columns=["book_equity"])


def test_industry_weights_prior_cap_not_realized_cap_and_coverage():
    """Verify the registered contract `test_industry_weights_prior_cap_not_realized_cap_and_coverage` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    prepared = pd.DataFrame(
        {
            "permanent_id": ["A", "B", "C", "D"],
            "date": pd.to_datetime(["2020-01-03"] * 4),
            "group": ["donor", "donor", "test", "test"],
            "industry": ["I"] * 4,
            "eligible": [True] * 4,
            "total_return": [0.1, -0.1, 0.1, np.nan],
            "market_cap": [1000.0, 1.0, 1.0, 1000.0],
            "lagged_market_cap": [1.0, 3.0, 1.0, 3.0],
        }
    )
    result = build_industry_returns(prepared, industries=["I"], minimum_stocks=2)
    assert result.returns.loc["2020-01-03", ("donor", "I")] == pytest.approx(-0.05)
    assert np.isnan(result.returns.loc["2020-01-03", ("test", "I")])
    test_coverage = result.coverage.query("group == 'test'").iloc[0]
    assert test_coverage.observed_cap_fraction == 0.25
    complete = build_industry_returns(prepared, industries=["I", "MISSING"], minimum_stocks=2)
    assert complete.returns.isna().all().all()


def test_preparation_requires_fresh_previous_observation_and_preserves_delisted():
    """Verify the registered contract `test_preparation_requires_fresh_previous_observation_and_preserves_delisted` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    panel = pd.DataFrame(
        {
            "permanent_id": ["A"] * 3,
            "date": ["2020-01-02", "2020-01-03", "2020-02-03"],
            "ret": [0.1, -0.1, 0.0],
            "dlret": [np.nan, np.nan, -1.0],
            "delisted": [False, False, True],
            "market_cap": [10.0, 9.0, 0.0],
            "exchange_code": [1] * 3,
            "share_code": [10] * 3,
        }
    )
    classifications = pd.DataFrame(
        {
            "permanent_id": ["A"],
            "valid_from": ["2019-01-01"],
            "valid_to": [None],
            "published_at": ["2019-01-01"],
            "industry": ["I"],
        }
    )
    prepared = prepare_stock_panel(panel, classifications, salt="v1")
    assert np.isnan(prepared.lagged_market_cap.iloc[0])
    assert prepared.lagged_market_cap.iloc[1] == 10
    assert np.isnan(prepared.lagged_market_cap.iloc[2])
    assert prepared.total_return.iloc[2] == -1
    monthly = aggregate_monthly_stocks(prepared)
    assert monthly.loc[monthly.month == pd.Period("2020-02", freq="M"), "ret"].iloc[0] == -1
    assert not monthly.iloc[-1].eligible


def test_market_cap_age_uses_actual_provider_observation_date():
    """Verify the registered contract `test_market_cap_age_uses_actual_provider_observation_date` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    panel = pd.DataFrame(
        {
            "permanent_id": ["A"] * 3,
            "date": ["2020-01-02", "2020-01-03", "2020-01-20"],
            "ret": [0.0, 0.0, 0.0],
            "dlret": [np.nan] * 3,
            "delisted": [False] * 3,
            "market_cap": [10.0, 10.0, 10.0],
            "market_cap_observed_date": ["2020-01-02"] * 3,
            "exchange_code": [1] * 3,
            "share_code": [10] * 3,
        }
    )
    classifications = pd.DataFrame(
        {
            "permanent_id": ["A"],
            "valid_from": ["2019-01-01"],
            "valid_to": [None],
            "published_at": ["2019-01-01"],
            "industry": ["I"],
        }
    )
    prepared = prepare_stock_panel(panel, classifications, salt="v1", maximum_weight_age_days=7)
    assert prepared.loc[1, "lagged_market_cap"] == 10
    assert pd.isna(prepared.loc[2, "market_cap"])
    assert pd.isna(prepared.loc[2, "lagged_market_cap"])


def test_identified_suspension_can_be_marked_at_zero_without_filling_first_return():
    """Verify the registered contract `test_identified_suspension_can_be_marked_at_zero_without_filling_first_return` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    panel = pd.DataFrame(
        {
            "permanent_id": ["A"] * 3,
            "date": ["2020-01-02", "2020-01-03", "2020-01-06"],
            "ret": [np.nan, np.nan, 0.10],
            "dlret": [np.nan] * 3,
            "delisted": [False] * 3,
            "market_cap": [10.0, 10.0, 11.0],
            "market_cap_observed_date": ["2020-01-02", "2020-01-02", "2020-01-06"],
            "exchange_code": [1] * 3,
            "share_code": [10] * 3,
        }
    )
    classifications = pd.DataFrame(
        {
            "permanent_id": ["A"],
            "valid_from": ["2019-01-01"],
            "valid_to": [None],
            "published_at": ["2019-01-01"],
            "industry": ["I"],
        }
    )

    panel["suspension_verified"] = [False, True, False]
    prepared = prepare_stock_panel(
        panel,
        classifications,
        salt="v1",
        mark_suspension_returns_zero=True,
    )

    assert np.isnan(prepared.loc[0, "total_return"])
    assert prepared.loc[1, "total_return"] == 0.0
    assert prepared.loc[2, "total_return"] == pytest.approx(0.10)
    assert prepared["suspension_marked_zero"].tolist() == [False, True, False]


def test_momentum_window_excludes_latest_month_and_uses_eleven_months():
    """Verify the registered contract `test_momentum_window_excludes_latest_month_and_uses_eleven_months` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    dates = pd.date_range("2020-01-31", periods=14, freq="ME")
    prepared = pd.DataFrame(
        {
            "permanent_id": ["A"] * len(dates),
            "date": dates,
            "group": ["donor"] * len(dates),
            "total_return": [0.01] * 12 + [0.9, 0.8],
            "market_cap": [10.0] * len(dates),
            "industry": ["I"] * len(dates),
            "eligible": [True] * len(dates),
            "exchange_code": [1] * len(dates),
        }
    )
    monthly = aggregate_monthly_stocks(prepared)
    # Formation at Jan 2021 earns Feb 2021: use Feb-Dec 2020, omitting Jan 2021.
    assert monthly.loc[monthly.month == pd.Period("2021-01", freq="M"), "momentum"].iloc[
        0
    ] == pytest.approx(1.01**11 - 1)


def test_monthly_return_compounds_observed_changes_across_suspension_rows():
    """Verify the registered contract `test_monthly_return_compounds_observed_changes_across_suspension_rows` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    prepared = pd.DataFrame(
        {
            "permanent_id": ["A"] * 4 + ["B"] * 2,
            "date": pd.to_datetime(
                [
                    "2020-01-02",
                    "2020-01-03",
                    "2020-01-06",
                    "2020-01-31",
                    "2020-01-02",
                    "2020-01-31",
                ]
            ),
            "group": ["donor"] * 6,
            "total_return": [0.10, np.nan, 0.20, 0.05, np.nan, np.nan],
            "market_cap": [10.0] * 6,
            "industry": ["I"] * 6,
            "eligible": [True] * 6,
            "exchange_code": [1] * 6,
        }
    )

    monthly = aggregate_monthly_stocks(prepared).set_index("permanent_id")

    assert monthly.loc["A", "ret"] == pytest.approx(1.10 * 1.20 * 1.05 - 1)
    assert monthly.loc["A", "missing_daily_returns"] == 1
    assert np.isnan(monthly.loc["B", "ret"])
    assert monthly.loc["B", "missing_daily_returns"] == 2


def test_portfolio_membership_uses_prior_month_and_keeps_future_missing():
    """Verify the registered contract `test_portfolio_membership_uses_prior_month_and_keeps_future_missing` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    rows = []
    for month in ["2020-01", "2020-02"]:
        for i in range(8):
            rows.append(
                {
                    "permanent_id": str(i),
                    "month": month,
                    "group": "donor" if i < 4 else "test",
                    "market_cap": float(i + 1) if month == "2020-01" else float(1000 - i),
                    "ret": 0.1 if i != 7 else np.nan,
                    "eligible": True,
                    "exchange_code": 1,
                    "book_to_market": float(i + 1),
                }
            )
    result = build_characteristic_portfolios(
        pd.DataFrame(rows),
        size_bins=1,
        characteristic_bins=1,
        minimum_stocks=1,
        minimum_breakpoint_stocks=4,
    )
    formation = result.membership.query("permanent_id == '7'").iloc[0]
    assert formation.lagged_market_cap == 8
    assert pd.isna(formation.total_return)
    assert formation.return_month == pd.Period("2020-02", freq="M")
    assert result.returns.loc["2020-02", ("donor", "S1C1")] == pytest.approx(0.1)
    assert np.isnan(result.returns.loc["2020-02", ("test", "S1C1")])
    assert (
        len(
            result.membership.loc[
                result.membership.formation_month == pd.Period("2020-01", freq="M")
            ]
        )
        == 8
    )


def test_unresolved_terminal_return_invalidates_the_stock_month():
    """Verify the registered contract `test_unresolved_terminal_return_invalidates_the_stock_month` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    panel = pd.DataFrame(
        {
            "permanent_id": ["A"] * 3,
            "date": pd.to_datetime(["2020-01-02", "2020-01-06", "2020-01-31"]),
            "ret": [0.10, 0.05, np.nan],
            "dlret": [np.nan, np.nan, np.nan],
            "delisted": [False, False, True],
            "market_cap": [10.0, 10.5, 0.0],
            "exchange_code": [1] * 3,
            "share_code": [10] * 3,
        }
    )
    classifications = pd.DataFrame(
        {
            "permanent_id": ["A"],
            "valid_from": ["2019-01-01"],
            "valid_to": [None],
            "published_at": ["2019-01-01"],
            "industry": ["I"],
        }
    )
    prepared = prepare_stock_panel(panel, classifications, salt="v1", missing_delisting="nan")
    monthly = aggregate_monthly_stocks(prepared).set_index("permanent_id")
    assert monthly.loc["A", "unresolved_terminal_return"]
    assert np.isnan(monthly.loc["A", "ret"])
    assert monthly.loc["A", "eligible"] is False or not monthly.loc["A", "eligible"]
