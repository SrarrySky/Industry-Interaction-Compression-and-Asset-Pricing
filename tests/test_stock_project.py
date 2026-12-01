"""Regression tests for the test stock project component.

Each case checks a declared numerical, temporal, or provenance invariant
on a controlled fixture; failures identify a contract violation rather than
silently changing the production estimator.
"""

import numpy as np
import pandas as pd
import pytest

from src.datasets.data import PublicDataBundle
from src.equities.stock_project import (
    _security_blocks,
    build_separated_bundle,
    load_separated_bundle,
)


def test_stream_keeps_full_security_history_across_chunk_boundaries(tmp_path):
    """Verify the registered contract `test_stream_keeps_full_security_history_across_chunk_boundaries` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path = tmp_path / "stocks.csv"
    pd.DataFrame({"permanent_id": ["1"] * 5 + ["10"] * 4 + ["2"] * 3, "date": range(12)}).to_csv(
        path, index=False
    )
    chunks = list(_security_blocks(path, chunk_rows=4, maximum_bytes=1024**2))
    assert len(chunks) == 3
    assert [chunk.permanent_id.unique().tolist() for chunk in chunks] == [["1"], ["10"], ["2"]]
    assert [len(chunk) for chunk in chunks] == [5, 4, 3]


def test_stream_rejects_interleaved_security_history(tmp_path):
    """Verify the registered contract `test_stream_rejects_interleaved_security_history` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path = tmp_path / "stocks.csv"
    pd.DataFrame({"permanent_id": ["A", "B", "A"], "date": range(3)}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="noncontiguous"):
        list(_security_blocks(path, chunk_rows=3, maximum_bytes=1024**2))


def test_separated_builder_preserves_hashes_lags_coverage_and_checksums(tmp_path, monkeypatch):
    # Fixture verifies construction, not genuine S-data availability or evidence.
    """Verify the registered contract `test_separated_builder_preserves_hashes_lags_coverage_and_checksums` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    months = pd.date_range("2019-01-31", periods=18, freq="ME")
    rows = []
    for identifier in range(24):
        for date in months:
            # Two adjacent observed trading dates per fixture month support fresh
            # prior-close weighting; actual market calendar completeness is external.
            for trading_date in [date - pd.Timedelta(days=1), date]:
                rows.append(
                    {
                        "permanent_id": f"ID{identifier:03}",
                        "date": trading_date,
                        "ret": 0.01 + identifier * 0.00001,
                        # A zero-cap observation is retained for coverage audit
                        # but must not crash or enter book-to-market sorting.
                        "market_cap": identifier,
                        "exchange_code": 1,
                        "share_code": 10,
                        "delisted": False,
                        "dlret": np.nan,
                    }
                )
    stock = tmp_path / "stocks.csv"
    pd.DataFrame(rows).to_csv(stock, index=False)
    classification = tmp_path / "classification.csv"
    pd.DataFrame(
        {
            "permanent_id": [f"ID{i:03}" for i in range(24)],
            "valid_from": ["2010-01-01"] * 24,
            "valid_to": [None] * 24,
            "published_at": ["2010-01-01"] * 24,
            "industry": ["I"] * 24,
        }
    ).to_csv(classification, index=False)
    disclosure = tmp_path / "disclosure.csv"
    pd.DataFrame(
        {
            "permanent_id": [f"ID{i:03}" for i in range(24)],
            "fiscal_period_end": ["2018-12-31"] * 24,
            "published_at": ["2019-01-15"] * 24,
            "book_equity": [1 + i * i for i in range(24)],
        }
    ).to_csv(disclosure, index=False)
    monthly_index = pd.period_range("2019-01", "2020-06", freq="M", name="date")
    factors = pd.DataFrame(
        0.0, index=monthly_index, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "MOM"]
    )
    public = PublicDataBundle(
        pd.DataFrame(index=pd.DatetimeIndex(months, name="date")),
        factors,
        pd.DataFrame(index=monthly_index),
        pd.DataFrame(index=monthly_index),
        {"schema_version": 1, "sources": {}, "path": "P_public_overlap"},
    )
    monkeypatch.setattr(
        "src.equities.stock_project.download_public_bundle", lambda *args, **kwargs: public
    )
    output = tmp_path / "canonical"
    bundle = build_separated_bundle(
        stock,
        classification,
        disclosure,
        output,
        tmp_path / "cache",
        salt="pre-frozen",
        industries=["I"],
        start="2019-01-01",
        end="2020-06-30",
        chunk_rows=100,
        memory_mb=128,
        minimum_industry_stocks=1,
        minimum_portfolio_stocks=1,
        minimum_breakpoint_stocks=3,
    )
    assert bundle.size_bm_monthly.shape == (18, 25)
    assert bundle.momentum_monthly.shape == (18, 10)
    assert bundle.donor_monthly.shape == (18, 36)
    assert bundle.separation_manifest["resources"]["dense_covariance_paths"] is False
    assert bundle.separation_manifest["thresholds"]["cap_coverage"] == 0.99
    assert sum(bundle.separation_manifest["group_security_counts"].values()) == 24
    assert len(bundle.separation_manifest["permanent_identifier_hashes"]) == 24
    assert set(bundle.aggregation_weights_monthly.dropna().I) == {1.0}
    # Loading uses the complete signed-by-checksum construction manifest.
    loaded = load_separated_bundle(output)
    pd.testing.assert_frame_equal(bundle.donor_monthly, loaded.donor_monthly)
    (output / "donor_monthly.csv").write_text("date,tampered\n2019-01,1\n")
    with pytest.raises(ValueError, match="checksum"):
        load_separated_bundle(output)
