"""Regression tests for the WRDS component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import json

import pandas as pd
import pytest

from src.datasets.wrds import build_wrds_inputs, sic_to_ff12
from src.equities.stocks import validate_stock_panel


def test_sic_to_ff12_uses_frozen_menu():
    """Verify the registered contract on a controlled fixture."""
    assert sic_to_ff12(2011) == "NoDur"
    assert sic_to_ff12(3571) == "BusEq"
    assert sic_to_ff12(6020) == "Money"
    assert sic_to_ff12(9999) == "Other"
    assert sic_to_ff12(None) is None


def test_wrds_conversion_builds_canonical_s_tables(tmp_path):
    """Verify the registered contract `test_wrds_conversion_builds_canonical_s_tables` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(
        {
            "permno": ["10001", "10001", "10002", "10002"],
            "date": ["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"],
            "exchcd": [1, 1, 3, 3],
            "shrcd": [10, 10, 11, 11],
            "prc": [-10.0, 9.0, 20.0, 21.0],
            "ret": [0.01, -0.1, 0.02, 0.05],
            "shrout": [100, 100, 200, 200],
            "vol": [1000, 2000, 3000, 4000],
        }
    ).to_csv(raw / "dsf.csv", index=False)
    pd.DataFrame(
        {
            "permno": ["10002"],
            "dlstcd": [500],
            "dlret": [-0.5],
            "dlpdt": ["2020-01-04"],
            "dlstdt": ["2020-01-04"],
        }
    ).to_csv(raw / "delist.csv", index=False)
    pd.DataFrame(
        {
            "permno": ["10001", "10002"],
            "siccd": [2000, 2834],
            "hsiccd": [3571, None],
            "namedt": ["2019-01-01", "2019-01-01"],
            "nameenddt": ["2020-12-31", None],
        }
    ).to_csv(raw / "names.csv", index=False)
    accounting = {
        "gvkey": ["001", "002"],
        "datadate": ["2020-12-31", "2020-12-31"],
        "rdq": [None, "2021-03-01"],
        "seq": [10.0, None],
        "ceq": [8.0, 8.0],
        "pstk": [2.0, None],
        "pstkrv": [None, 1.0],
        "pstkl": [None, None],
        "txdb": [1.0, None],
        "itcb": [None, None],
        "revt": [20.0, 30.0],
        "cogs": [10.0, 15.0],
        "xsga": [2.0, 3.0],
        "xint": [1.0, 1.0],
        "oiadp": [7.0, 11.0],
        "at": [50.0, 60.0],
        "capx": [2.0, 3.0],
        "ib": [4.0, 5.0],
        "ni": [3.0, 4.0],
        "dp": [1.0, 1.0],
        "oancf": [None, 7.0],
        "sic": [3571, 2834],
    }
    pd.DataFrame(accounting).to_csv(raw / "funda.csv", index=False)
    pd.DataFrame(
        {"gvkey": ["001"], "datadate": ["2020-12-31"], "fqtr": [4], "rdq": ["2021-02-15"]}
    ).to_csv(raw / "fundq.csv", index=False)
    pd.DataFrame(
        {
            "gvkey": ["001", "002"],
            "permno": ["10001", "10002"],
            "linkdt": ["2010-01-01", "2010-01-01"],
            "linkenddt": [None, None],
            "linktype": ["LU", "LC"],
            "linkprim": ["P", "C"],
        }
    ).to_csv(raw / "links.csv", index=False)

    output = tmp_path / "canonical"
    manifest_path = build_wrds_inputs(
        raw / "dsf.csv",
        raw / "delist.csv",
        raw / "names.csv",
        raw / "funda.csv",
        raw / "links.csv",
        output,
        quarterly_path=raw / "fundq.csv",
        start="2020-01-01",
        end="2021-12-31",
        stock_chunk_rows=2,
        funda_chunk_rows=1,
    )

    stocks = pd.read_csv(output / "stocks.csv", dtype={"permanent_id": str})
    validate_stock_panel(stocks)
    delisted = stocks.loc[stocks["delisted"]].iloc[0]
    assert delisted["permanent_id"] == "10002"
    assert delisted["date"] == "2020-01-03"
    assert delisted["dlret"] == pytest.approx(-0.5)
    assert stocks.loc[0, "market_cap"] == pytest.approx(1_000_000)

    classifications = pd.read_csv(output / "classifications.csv", dtype={"permanent_id": str})
    assert classifications["industry"].tolist() == ["BusEq", "Hlth"]
    assert classifications.loc[0, "valid_to"] == "2021-01-01"

    disclosures = pd.read_csv(output / "disclosures.csv", dtype={"permanent_id": str})
    assert disclosures["published_at"].tolist() == ["2021-02-15", "2021-03-01"]
    assert disclosures["book_equity"].tolist() == pytest.approx([9_000_000, 8_000_000])
    assert disclosures.loc[0, "cash_flow"] == pytest.approx(5_000_000)

    manifest = json.loads(manifest_path.read_text())
    assert manifest["audits"]["stocks"]["rows"] == 4
    assert manifest["audits"]["disclosures"]["rdq_filled_from_quarterly"] == 1
    assert manifest["outputs"]["stocks"]["sha256"]


def test_wrds_conversion_requires_fresh_output(tmp_path):
    """Verify the registered contract `test_wrds_conversion_requires_fresh_output` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    output = tmp_path / "canonical"
    output.mkdir()
    (output / "stocks.csv").write_text("existing")
    with pytest.raises((FileNotFoundError, FileExistsError)):
        build_wrds_inputs("missing", "missing", "missing", "missing", "missing", output)
