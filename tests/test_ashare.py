"""Regression tests for the test ashare component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd
import pytest

from src.datasets.ashare import (
    COMMON_INDUSTRIES,
    apply_common_industry_map,
    board_of,
    build_disclosures,
    build_stock_panel,
    classify_security,
    total_return_from_adj,
)


def _daily(rows):
    """Build the controlled fixture required by `_daily`.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param rows: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.DataFrame(rows)


def test_board_of_classifies_boards_and_excludes_b_shares():
    """Verify the registered contract `test_board_of_classifies_boards_and_excludes_b_shares` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    assert board_of("600000.SH") == "main"
    assert board_of("000001.SZ") == "main"
    assert board_of("688981.SH") == "star"
    assert board_of("300750.SZ") == "chinext"
    assert board_of("830799.BJ") == "bse"
    assert board_of("900901.SH") is None  # 沪 B
    assert board_of("200011.SZ") is None  # 深 B


def test_classify_security_maps_to_canonical_codes():
    """Verify the registered contract `test_classify_security_maps_to_canonical_codes` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    assert classify_security("600000.SH") == (1, 10)
    assert classify_security("300750.SZ") == (2, 10)
    assert classify_security("688981.SH") == (2, 10)
    assert classify_security("830799.BJ") == (3, 10)
    assert classify_security("900901.SH") == (None, None)


def test_total_return_from_adj_compounds_split():
    """Verify the registered contract `test_total_return_from_adj_compounds_split` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 3,
            "trade_date": ["20200102", "20200103", "20200106"],
            "close": [10.0, 10.5, 11.0],
        }
    )
    adj = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 3,
            "trade_date": ["20200102", "20200103", "20200106"],
            "adj_factor": [1.0, 1.0, 2.0],
        }
    )
    result = total_return_from_adj(daily, adj)
    assert np.isnan(result["ret"].iloc[0])
    assert result["ret"].iloc[1] == pytest.approx(0.05)
    assert result["ret"].iloc[2] == pytest.approx(22.0 / 10.5 - 1)


def test_total_return_requires_adjustment():
    """Verify the registered contract `test_total_return_requires_adjustment` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    daily = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20200102"], "close": [10.0]})
    adj = pd.DataFrame(columns=["ts_code", "trade_date", "adj_factor"])
    with pytest.raises(ValueError, match="adj_factor"):
        total_return_from_adj(daily, adj)


def test_build_stock_panel_schema_and_delisting():
    """Verify the registered contract `test_build_stock_panel_schema_and_delisting` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
            "trade_date": ["20200102", "20200103", "20200102", "20200103"],
            "close": [10.0, 10.5, 20.0, 21.0],
        }
    )
    adj = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
            "trade_date": ["20200102", "20200103", "20200102", "20200103"],
            "adj_factor": [1.0, 1.0, 1.0, 1.0],
        }
    )
    basic = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
            "trade_date": ["20200102", "20200103", "20200102", "20200103"],
            "total_mv": [1e6, 1e6, 5e5, 5e5],
        }
    )
    stock_basic = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000002.SZ"],
            "list_status": ["L", "D"],
            "delist_date": [None, "20200103"],
        }
    )
    panel = build_stock_panel(daily, adj, basic, stock_basic)
    assert list(panel.columns) == [
        "permanent_id",
        "date",
        "ret",
        "dlret",
        "delisted",
        "market_cap",
        "exchange_code",
        "share_code",
    ]
    active = panel[panel["permanent_id"] == "000001.SZ"]
    assert active["delisted"].eq(False).all()
    delisted = panel[panel["permanent_id"] == "000002.SZ"]
    assert delisted.loc[delisted["date"] == pd.Timestamp("2020-01-03"), "delisted"].all()
    assert delisted.loc[delisted["date"] == pd.Timestamp("2020-01-02"), "delisted"].eq(False).all()
    assert panel["exchange_code"].isin([1, 2, 3]).all()
    assert panel["share_code"].eq(10).all()
    assert panel.loc[0, "market_cap"] == pytest.approx(1e10)  # total_mv 万元 -> CNY


def test_build_disclosures_uses_actual_publication_date():
    """Verify the registered contract `test_build_disclosures_uses_actual_publication_date` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    balance = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "end_date": ["20201231", "20211231"],
            "total_hldr_eqy_exc_min_int": [1e9, 1.1e9],
            "f_ann_date": ["20210331", "20220331"],
        }
    )
    result = build_disclosures(balance)
    assert result["book_equity"].iloc[0] == pytest.approx(1e9)
    assert result["published_at"].iloc[0] == pd.Timestamp("2021-03-31")
    assert result["fiscal_period_end"].iloc[0] == pd.Timestamp("2020-12-31")


def test_apply_common_industry_map_and_reject_unknown():
    """Verify the registered contract `test_apply_common_industry_map_and_reject_unknown` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    classifications = pd.DataFrame({"permanent_id": ["A", "B"], "industry": ["银行", "汽车"]})
    mapping = {"银行": "Money", "汽车": "Manuf"}
    mapped, audit = apply_common_industry_map(classifications, mapping)
    assert mapped["industry"].tolist() == ["Money", "Manuf"]
    assert set(audit["industry"]).issubset(COMMON_INDUSTRIES)
    with pytest.raises(ValueError, match="Unmapped"):
        apply_common_industry_map(classifications, {"银行": "Money"})
