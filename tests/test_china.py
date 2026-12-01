"""Regression tests for the test china component.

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
from src.datasets.tushare_download import CachedTushare, response_missing_rate
from src.equities.china import (
    SW_L1_TO_FF12,
    build_historical_classifications,
    china_benchmarks,
    cross_market_transfer,
    preflight_china_storage,
)


def test_historical_shenwan_mapping_is_right_open_and_complete():
    """Verify the registered contract `test_historical_shenwan_mapping_is_right_open_and_complete` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "600000.SH"],
            "l1_name": ["银行", "非银金融", "医药生物"],
            "in_date": ["20100101", "20200101", "20150101"],
            "out_date": ["20191231", None, None],
        }
    )
    result, audit = build_historical_classifications(raw)
    assert result["industry"].tolist() == ["Money", "Money", "Hlth"]
    assert result.loc[0, "valid_to"] == pd.Timestamp("2020-01-01")
    assert set(audit["l1_name"]) == {"银行", "非银金融", "医药生物"}
    assert len(SW_L1_TO_FF12) == 31


def test_historical_mapping_rejects_unknown_or_overlapping_intervals():
    """Verify the registered contract `test_historical_mapping_rejects_unknown_or_overlapping_intervals` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :return: Result produced by this operation.
    """
    unknown = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "l1_name": ["未来行业"],
            "in_date": ["20200101"],
            "out_date": [None],
        }
    )
    with pytest.raises(ValueError, match="Unmapped"):
        build_historical_classifications(unknown)
    overlap = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "l1_name": ["银行", "非银金融"],
            "in_date": ["20200101", "20200601"],
            "out_date": [None, None],
        }
    )
    with pytest.raises(ValueError, match="Overlapping"):
        build_historical_classifications(overlap)


def test_china_benchmarks_use_local_donor_returns_and_lagged_shibor(tmp_path):
    """Verify the registered contract `test_china_benchmarks_use_local_donor_returns_and_lagged_shibor` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    daily = pd.Series(
        [0.01, 0.02, -0.01, 0.03],
        index=pd.to_datetime(["2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"]),
        name="market",
    )
    months = pd.period_range("2020-02", "2020-03", freq="M")
    bm = pd.DataFrame(
        {f"S{s}C{c}": [s / 100 + c / 1000] * 2 for s in range(1, 3) for c in range(1, 4)},
        index=months,
    )
    mom = pd.DataFrame(
        {f"S{s}C{c}": [c / 100] * 2 for s in range(1, 3) for c in range(1, 4)},
        index=months,
    )
    shibor = tmp_path / "shibor.csv"
    pd.DataFrame({"date": ["20200131", "20200228"], "1m": [2.4, 3.6]}).to_csv(shibor, index=False)
    result = china_benchmarks(daily, bm, mom, shibor, "2020-02-01", "2020-03-31")
    assert list(result.columns) == ["Mkt-RF", "SMB", "HML", "MOM", "RF"]
    assert result.loc[pd.Period("2020-02"), "RF"] == pytest.approx((1.024 ** (1 / 12)) - 1)
    assert result.loc[pd.Period("2020-02"), "SMB"] == pytest.approx(-0.01)
    assert result.loc[pd.Period("2020-02"), "HML"] == pytest.approx(0.002)
    assert result.loc[pd.Period("2020-02"), "MOM"] == pytest.approx(0.02)


def test_china_benchmarks_preserve_coverage_gaps_without_changing_factor_legs(tmp_path):
    """Verify the registered contract `test_china_benchmarks_preserve_coverage_gaps_without_changing_factor_legs` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    days = pd.to_datetime(["2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"])
    daily = pd.Series([0.01, 0.02, np.nan, 0.03], index=days, name="market")
    months = pd.period_range("2020-02", "2020-03", freq="M")
    bm = pd.DataFrame(
        {f"S{s}C{c}": [s / 100 + c / 1000] * 2 for s in range(1, 3) for c in range(1, 4)},
        index=months,
    )
    mom = pd.DataFrame(
        {f"S{s}C{c}": [c / 100] * 2 for s in range(1, 3) for c in range(1, 4)},
        index=months,
    )
    bm.loc[pd.Period("2020-03"), "S1C2"] = np.nan
    mom.loc[pd.Period("2020-03"), "S2C3"] = np.nan
    shibor = tmp_path / "shibor.csv"
    pd.DataFrame({"date": ["20200131", "20200228"], "1m": [2.4, 3.6]}).to_csv(shibor, index=False)

    result = china_benchmarks(daily, bm, mom, shibor, "2020-02-01", "2020-03-31")

    march = pd.Period("2020-03")
    assert np.isnan(result.loc[march, "Mkt-RF"])
    assert np.isnan(result.loc[march, "SMB"])
    assert np.isnan(result.loc[march, "MOM"])
    assert np.isfinite(result.loc[march, "HML"])
    assert result.attrs["missing_months"] == {
        "Mkt-RF": ["2020-03"],
        "SMB": ["2020-03"],
        "MOM": ["2020-03"],
    }


class _FakePro:
    """Structured record or service object for the FakePro stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    def __init__(self):
        """Initialize the object with validated protocol state.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        self.calls = 0

    def shibor(self, **kwargs):
        """Build the controlled fixture required by `shibor`.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param kwargs: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        self.calls += 1
        rows = pd.DataFrame(
            {"date": ["20200101", "20200102", "20200103"], "on": [1, 1, 1], "1m": [2, 2, 2]}
        )
        return rows.iloc[kwargs["offset"] : kwargs["offset"] + kwargs["limit"]]


def test_cached_tushare_paginates_throttles_and_reuses_verified_cache(tmp_path, monkeypatch):
    """Verify the registered contract `test_cached_tushare_paginates_throttles_and_reuses_verified_cache` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    pro = _FakePro()
    sleeps = []
    monkeypatch.setattr("src.datasets.tushare_download.time.sleep", sleeps.append)
    client = CachedTushare(pro, tmp_path, pause=1.5, retries=0, page_size=2)
    first = client.fetch("shibor", start_date="20200101", end_date="20200131")
    calls = pro.calls
    second = client.fetch("shibor", start_date="20200101", end_date="20200131")
    assert len(first) == len(second) == 3
    assert pro.calls == calls
    assert sleeps == [1.5, 1.5]  # cache replay adds neither requests nor delays


def test_cached_tushare_refetches_unexpected_empty_first_page(tmp_path):
    """Verify the registered contract `test_cached_tushare_refetches_unexpected_empty_first_page` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    class EmptyPro:
        """Structured record or service object for the EmptyPro stage.

        The object keeps numerical outputs and provenance explicit so downstream
        analysis can distinguish unavailable evidence from a failed computation.
        """
        def shibor(self, **kwargs):
            """Build the controlled fixture required by `shibor`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param kwargs: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            return pd.DataFrame(columns=["date", "on", "1m"])

    class RecoveredPro:
        """Structured record or service object for the RecoveredPro stage.

        The object keeps numerical outputs and provenance explicit so downstream
        analysis can distinguish unavailable evidence from a failed computation.
        """
        def __init__(self):
            """Initialize the object with validated protocol state.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :return: Result produced by this operation.
            """
            self.calls = 0

        def shibor(self, **kwargs):
            """Build the controlled fixture required by `shibor`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param kwargs: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            self.calls += 1
            return pd.DataFrame({"date": ["20200102"], "on": [1.0], "1m": [2.0]})

    params = {"start_date": "20200101", "end_date": "20200131"}
    CachedTushare(EmptyPro(), tmp_path, pause=0, retries=0, page_size=2).fetch("shibor", **params)
    recovered = RecoveredPro()
    result = CachedTushare(recovered, tmp_path, pause=0, retries=0, page_size=2).fetch(
        "shibor", require_nonempty=True, **params
    )
    assert len(result) == 1
    assert recovered.calls == 1


def test_high_missing_rate_retries_three_times_then_marks_stable(tmp_path, monkeypatch):
    """Verify the registered contract `test_high_missing_rate_retries_three_times_then_marks_stable` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    class StableMissingPro:
        """Structured record or service object for the StableMissingPro stage.

        The object keeps numerical outputs and provenance explicit so downstream
        analysis can distinguish unavailable evidence from a failed computation.
        """
        def __init__(self):
            """Initialize the object with validated protocol state.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :return: Result produced by this operation.
            """
            self.calls = 0

        def shibor(self, **kwargs):
            """Build the controlled fixture required by `shibor`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param kwargs: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            self.calls += 1
            return pd.DataFrame({"date": ["20200102"], "on": [1.0], "1m": [None]})

    pro = StableMissingPro()
    sleeps = []
    monkeypatch.setattr("src.datasets.tushare_download.time.sleep", sleeps.append)
    client = CachedTushare(
        pro,
        tmp_path,
        pause=1.0,
        retries=0,
        page_size=2,
        missing_threshold=0.20,
        quality_retries=3,
    )
    result = client.fetch(
        "shibor",
        quality_fields=("date", "1m"),
        start_date="20200101",
        end_date="20200131",
    )
    assert response_missing_rate(result, ("date", "1m")) == pytest.approx(0.5)
    assert pro.calls == 4  # initial request plus exactly three quality re-requests
    assert sleeps == [1.0, 2.0, 1.0, 4.0, 1.0, 8.0, 1.0]
    quality = next(iter(client.records.values()))["quality"]
    assert quality["attempt_missing_rates"] == [0.5, 0.5, 0.5, 0.5]
    assert quality["classification"] == "stable_provider_missingness"


def test_quality_audit_applies_to_nonempty_later_pages(tmp_path, monkeypatch):
    """Verify the registered contract `test_quality_audit_applies_to_nonempty_later_pages` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    class LaterPageMissingPro:
        """Structured record or service object for the LaterPageMissingPro stage.

        The object keeps numerical outputs and provenance explicit so downstream
        analysis can distinguish unavailable evidence from a failed computation.
        """
        def __init__(self):
            """Initialize the object with validated protocol state.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :return: Result produced by this operation.
            """
            self.calls = []

        def shibor(self, **kwargs):
            """Build the controlled fixture required by `shibor`.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param kwargs: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            self.calls.append(kwargs["offset"])
            rows = pd.DataFrame(
                {
                    "date": ["20200101", "20200102", "20200103"],
                    "on": [1.0, 1.0, 1.0],
                    "1m": [2.0, 2.0, None],
                }
            )
            return rows.iloc[kwargs["offset"] : kwargs["offset"] + kwargs["limit"]]

    pro = LaterPageMissingPro()
    monkeypatch.setattr("src.datasets.tushare_download.time.sleep", lambda _: None)
    client = CachedTushare(pro, tmp_path, pause=0, retries=0, page_size=2, quality_retries=3)
    client.fetch("shibor", quality_fields=("date", "1m"))
    assert pro.calls == [0, 2, 2, 2, 2]
    second_page = [
        record for record in client.records.values() if record["request"]["offset"] == 2
    ][0]
    assert second_page["quality"]["classification"] == "stable_provider_missingness"
    assert len(second_page["quality"]["attempt_response_hashes"]) == 4


def test_china_storage_preflight_groups_shared_volume(tmp_path, monkeypatch):
    """Verify the registered contract `test_china_storage_preflight_groups_shared_volume` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    china = {
        key: str(tmp_path / key)
        for key in ("raw", "canonical", "separated", "validation_output", "transfer_output")
    }
    usage = SimpleNamespace(free=100 * 2**30)
    monkeypatch.setattr("src.equities.china.shutil.disk_usage", lambda _: usage)
    result = preflight_china_storage({"china": china})
    assert result["status"] == "passed"
    assert sum(record["required_gib"] for record in result["volumes"]) == 72
    monkeypatch.setattr(
        "src.equities.china.shutil.disk_usage", lambda _: SimpleNamespace(free=1 * 2**30)
    )
    with pytest.raises(RuntimeError, match="storage preflight failed"):
        preflight_china_storage({"china": china})






def test_cross_market_transfer_keeps_us_metric_and_writes_curve(tmp_path, monkeypatch):
    """Verify the registered contract `test_cross_market_transfer_keeps_us_metric_and_writes_curve` on a controlled fixture.

    The assertion isolates the relevant numerical or information-set boundary
    and records the expected invariant without changing production state.
    :param tmp_path: Input argument used by this operation.
    :param monkeypatch: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rng = np.random.default_rng(7)
    n, p = 12, 144
    months = pd.period_range("2000-01", periods=48, freq="M")
    us_dir, cn_dir = tmp_path / "us", tmp_path / "cn"
    us_dir.mkdir()
    cn_dir.mkdir()
    basis = np.linalg.qr(rng.normal(size=(p, 3)))[0]
    np.savez_compressed(
        us_dir / "operator_path.npz",
        basis=basis,
        omega=np.eye(p),
        omega_sqrt=np.eye(p),
        omega_invsqrt=np.eye(p),
    )
    (us_dir / "input_manifest.json").write_text(
        json.dumps({"canonical_files": {"industry_daily": {"columns": list(COMMON_INDUSTRIES)}}})
    )
    (us_dir / "summary.json").write_text(
        json.dumps(
            {
                "selected_k": 2,
                "fallback_k": None,
                "downstream_k": 2,
                "h1_status": "provisional_conditional_validation",
                "dimension_decision": "selected_passing_candidate",
                "test_months_accessed": 0,
            }
        )
    )
    news = rng.normal(scale=1e-4, size=(len(months), p))
    predictions = np.zeros_like(news)
    np.savez_compressed(
        cn_dir / "operator_path.npz",
        news=news,
        predictions=predictions,
        delta=news,
        gradients=rng.normal(size=(len(months), p)),
        states=rng.normal(size=(len(months) + 1, n)),
        months=months.astype(str).to_numpy(dtype="U7"),
        basis=basis,
    )
    (cn_dir / "configuration.json").write_text(json.dumps({"splits": {"train_end": "2001-12"}}))
    (cn_dir / "summary.json").write_text(json.dumps({"test_months_accessed": 0}))
    weight_index = pd.period_range("1999-12", periods=48, freq="M")
    bundle = SimpleNamespace(
        industry_daily=pd.DataFrame(columns=COMMON_INDUSTRIES),
        aggregation_weights_monthly=pd.DataFrame(
            1 / n, index=weight_index, columns=COMMON_INDUSTRIES
        ),
    )
    monkeypatch.setattr("src.equities.stock_project.load_separated_bundle", lambda _: bundle)
    bundle_dir = tmp_path / "unused_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "manifest.json").write_text(json.dumps({"schema_version": 1}))
    output = tmp_path / "transfer"
    curve = cross_market_transfer(
        us_dir,
        cn_dir,
        bundle_dir,
        output,
        candidates=[1, 2],
        validation_start="2002-01",
        validation_end="2003-12",
        horizon=2,
        us_route="P",
    )
    result = pd.read_csv(curve)
    assert result["k"].tolist() == [1, 2]
    assert result["us_fixed_sensitivity_loss"].between(0, 1).all()
    manifest = json.loads((output / "transfer_manifest.json").read_text())
    assert "not confirmatory" in manifest["claim_scope"]
    assert manifest["us_route"] == "P"
    assert manifest["us_validation_decision"]["selected_k"] == 2
    assert "us_operator_path" not in manifest["data_provenance_sha256"]
    assert "us_summary" not in manifest["data_provenance_sha256"]

    (us_dir / "summary.json").write_text(
        json.dumps(
            {
                "selected_k": None,
                "fallback_k": 1,
                "downstream_k": 1,
                "h1_status": "no_candidate_passed",
                "dimension_decision": "nearest_candidate_fallback",
                "test_months_accessed": 0,
            }
        )
    )
    fallback_output = tmp_path / "fallback_transfer"
    cross_market_transfer(
        us_dir,
        cn_dir,
        bundle_dir,
        fallback_output,
        candidates=[1, 2],
        validation_start="2002-01",
        validation_end="2003-12",
        horizon=2,
        us_route="S",
    )
    fallback_manifest = json.loads((fallback_output / "transfer_manifest.json").read_text())
    assert fallback_manifest["us_validation_decision"]["decision_role"] == ("diagnostic_fallback")
    assert "cannot establish" in fallback_manifest["evidence_interpretation"]
