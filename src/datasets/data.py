"""Versioned public data acquisition; all canonical returns are decimal.

The French library is a revised historical snapshot, not a point-in-time feed.
Public portfolio constituents overlap: this module produces P-path inputs only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
PARSER_VERSION = "french-csv-v1"
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class SourceSpec:
    """Structured record or service object for the SourceSpec stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    key: str
    filename: str
    frequency: Literal["daily", "monthly"]
    columns: int
    section: str | None = None


SOURCES = {
    "industry_daily": SourceSpec(
        "industry_daily", "12_Industry_Portfolios_daily_CSV.zip", "daily", 12, "value"
    ),
    "factors_monthly": SourceSpec(
        "factors_monthly", "F-F_Research_Data_5_Factors_2x3_CSV.zip", "monthly", 6
    ),
    "mom_factor_monthly": SourceSpec(
        "mom_factor_monthly", "F-F_Momentum_Factor_CSV.zip", "monthly", 1
    ),
    "size_bm_monthly": SourceSpec(
        "size_bm_monthly", "25_Portfolios_5x5_CSV.zip", "monthly", 25, "value"
    ),
    "momentum_monthly": SourceSpec(
        "momentum_monthly", "10_Portfolios_Prior_12_2_CSV.zip", "monthly", 10, "value"
    ),
    "industry49_daily": SourceSpec(
        "industry49_daily", "49_Industry_Portfolios_daily_CSV.zip", "daily", 49, "value"
    ),
}


@dataclass(frozen=True)
class PublicDataBundle:
    """Structured record or service object for the PublicDataBundle stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    industry_daily: pd.DataFrame
    factors_monthly: pd.DataFrame
    size_bm_monthly: pd.DataFrame
    momentum_monthly: pd.DataFrame
    manifest: dict
    industry49_daily: pd.DataFrame | None = None
    factors_daily: pd.DataFrame | None = None
    demand_weights_monthly: pd.DataFrame | None = None

    def frames(self) -> dict[str, pd.DataFrame]:
        """Implement the `frames` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        result = {
            key: getattr(self, key)
            for key in ("industry_daily", "factors_monthly", "size_bm_monthly", "momentum_monthly")
        }
        if self.industry49_daily is not None:
            result["industry49_daily"] = self.industry49_daily
        for key in ("factors_daily", "demand_weights_monthly"):
            if getattr(self, key) is not None:
                result[key] = getattr(self, key)
        return result


def sha256_bytes(value: bytes) -> str:
    """Implement the `sha256_bytes` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return hashlib.sha256(value).hexdigest()


def _utc_now() -> str:
    """Implement the `_utc_now` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :return: Result produced by this operation.
    """
    return datetime.now(UTC).isoformat()


def _atomic_bytes(path: Path, value: bytes) -> None:
    """Implement the `_atomic_bytes` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_source(
    spec: SourceSpec,
    cache_dir: str | Path,
    *,
    refresh: bool = False,
    timeout: float = 45,
    retries: int = 3,
) -> tuple[bytes, dict]:
    """Download only the registered primary endpoint or verify the pinned cache.

    A checksum mismatch fails closed. Use explicit refresh to select a new vintage.
    TLS verification and the execution environment's proxy remain enabled.
    """
    if timeout <= 0 or not 1 <= retries <= 6:
        raise ValueError("timeout must be positive; retries must be between 1 and 6")
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / spec.filename
    metadata_path = directory / f"{spec.filename}.json"
    url = FRENCH_BASE_URL + spec.filename
    if path.exists() or metadata_path.exists():
        if not (path.exists() and metadata_path.exists()):
            if not refresh:
                raise ValueError(f"Incomplete data cache for {spec.key}; explicitly refresh")
        else:
            raw = path.read_bytes()
            metadata = json.loads(metadata_path.read_text())
            valid = metadata.get("url") == url and metadata.get("sha256") == sha256_bytes(raw)
            if not valid and not refresh:
                raise ValueError(f"Checksum/source mismatch in cache for {spec.key}")
            if valid:
                vintage_dir = directory / "vintages" / metadata["sha256"]
                _atomic_bytes(vintage_dir / spec.filename, raw)
                _atomic_bytes(
                    vintage_dir / f"{spec.filename}.json", json.dumps(metadata, indent=2).encode()
                )
                if not refresh:
                    return raw, metadata
    last_error = "unavailable"
    for attempt in range(retries):
        try:
            request = Request(url, headers={"User-Agent": "PricingInteractionsResearch/0.1"})
            with urlopen(request, timeout=timeout) as response:
                raw = response.read(MAX_DOWNLOAD_BYTES + 1)
                if len(raw) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Public source exceeds the download size limit")
                metadata = {
                    "key": spec.key,
                    "url": url,
                    "retrieved_at_utc": _utc_now(),
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "sha256": sha256_bytes(raw),
                    "bytes": len(raw),
                    "parser_version": PARSER_VERSION,
                    "license": "source terms; no CRSP redistribution license implied",
                }
            if not zipfile.is_zipfile(io.BytesIO(raw)):
                raise ValueError(f"Expected a ZIP archive for {spec.key}")
            # Preserve every acquired vintage even when the current cache alias
            # is explicitly refreshed. Replication never depends on a mutable URL.
            vintage_dir = directory / "vintages" / metadata["sha256"]
            _atomic_bytes(vintage_dir / spec.filename, raw)
            _atomic_bytes(
                vintage_dir / f"{spec.filename}.json", json.dumps(metadata, indent=2).encode()
            )
            _atomic_bytes(path, raw)
            _atomic_bytes(metadata_path, json.dumps(metadata, indent=2).encode())
            return raw, metadata
        except (URLError, TimeoutError, OSError) as error:
            last_error = type(error).__name__
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                break
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Download failed for registered source {spec.key}: {last_error}")


def _archive_text(raw: bytes) -> tuple[str, str]:
    """Implement the `_archive_text` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param raw: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [item for item in archive.infolist() if item.filename.lower().endswith(".csv")]
        if len(members) != 1 or members[0].file_size > MAX_DOWNLOAD_BYTES:
            raise ValueError("Expected exactly one bounded CSV member")
        member = members[0]
        return archive.read(member).decode("utf-8-sig"), member.filename


def parse_french_csv(
    content: str | bytes,
    *,
    frequency: Literal["daily", "monthly"],
    section: str | None = None,
    expected_columns: int | None = None,
) -> pd.DataFrame:
    """Select one return block; exclude annual/EW/count/characteristic blocks.

    French percent returns are divided by 100 exactly once. Missing codes are
    recognized before conversion. Unexpected row widths or duplicate dates fail.
    """
    if frequency not in ("daily", "monthly"):
        raise ValueError("frequency must be daily or monthly")
    if section not in (None, "value", "equal"):
        raise ValueError("section must be value, equal, or None")
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    lines = text.splitlines()
    cursor = 0
    if section is not None:
        weight_pattern = (
            r"value[ -]weight(?:ed)?" if section == "value" else r"equal[ -]weight(?:ed)?"
        )
        matches = [
            i
            for i, line in enumerate(lines)
            if re.search(weight_pattern, line, re.IGNORECASE)
            and "return" in line.lower()
            and frequency in line.lower()
        ]
        if not matches:
            raise ValueError(f"Requested {section}-weighted {frequency} returns block absent")
        cursor = matches[0] + 1
    date_pattern = re.compile(r"^\d{8}$" if frequency == "daily" else r"^\d{6}$")
    header: list[str] | None = None
    records: list[list[float]] = []
    dates: list[str] = []
    for line in lines[cursor:]:
        fields = next(csv.reader([line]))
        if not fields:
            if records:
                break
            continue
        first = fields[0].strip()
        if date_pattern.fullmatch(first):
            if header is None:
                raise ValueError("Returns block has no column header")
            if len(fields) != len(header) + 1:
                raise ValueError(f"Unexpected row width on date {first}")
            values = []
            for item in fields[1:]:
                token = item.strip()
                if not token:
                    values.append(np.nan)
                    continue
                try:
                    number = float(token)
                except ValueError as error:
                    raise ValueError(f"Non-numeric return on date {first}") from error
                if not np.isfinite(number):
                    raise ValueError(f"Non-finite return on date {first}")
                values.append(np.nan if number in (-99.99, -999.0) else number / 100)
            dates.append(first)
            records.append(values)
        elif records:
            break
        elif first == "" and len(fields) > 1:
            header = [re.sub(r"\s+", " ", name.strip()) for name in fields[1:]]
    if not records or header is None:
        raise ValueError("No requested dated return rows found")
    if not all(header) or len(set(header)) != len(header):
        raise ValueError("Empty or duplicate source column names")
    if expected_columns is not None and len(header) != expected_columns:
        raise ValueError(f"Expected {expected_columns} columns, found {len(header)}")
    if frequency == "daily":
        index = pd.DatetimeIndex(
            pd.to_datetime(dates, format="%Y%m%d", errors="raise"), name="date"
        )
    else:
        index = pd.PeriodIndex(
            pd.to_datetime(dates, format="%Y%m", errors="raise"), freq="M", name="date"
        )
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Source dates must be unique and chronologically increasing")
    frame = pd.DataFrame(records, index=index, columns=header, dtype=float)
    if section is not None and (frame < -1).any().any():
        raise ValueError("A total simple portfolio return is below -100%")
    frame.attrs.update(
        {
            "units": "decimal_simple_return",
            "frequency": frequency,
            "parser_version": PARSER_VERSION,
            "section": section,
        }
    )
    return frame


def _slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Implement the `_slice` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    left, right = (pd.Timestamp(start), pd.Timestamp(end))
    if left > right:
        raise ValueError("start must be on or before end")
    if isinstance(frame.index, pd.PeriodIndex):
        left, right = left.to_period("M"), right.to_period("M")
    result = frame.loc[(frame.index >= left) & (frame.index <= right)].copy()
    if result.empty:
        raise ValueError("The requested date range has no source observations")
    return result


def download_public_bundle(
    cache_dir: str | Path,
    *,
    start: str = "1970-01-01",
    end: str = "2024-12-31",
    refresh: bool = False,
    include_49: bool = False,
    timeout: float = 45,
    retries: int = 3,
) -> PublicDataBundle:
    """Acquire the five preregistered P-path source archives with audited units."""
    keys = [
        "industry_daily",
        "factors_monthly",
        "mom_factor_monthly",
        "size_bm_monthly",
        "momentum_monthly",
    ]
    if include_49:
        keys.append("industry49_daily")
    frames, records = {}, {}
    for key in keys:
        spec = SOURCES[key]
        raw, metadata = download_source(
            spec, cache_dir, refresh=refresh, timeout=timeout, retries=retries
        )
        content, member = _archive_text(raw)
        full_frame = parse_french_csv(
            content, frequency=spec.frequency, section=spec.section, expected_columns=spec.columns
        )
        frame = _slice(full_frame, start, end)
        frames[key] = frame
        records[key] = {
            **metadata,
            "archive_member": member,
            "source_preamble": content.splitlines()[0],
            "source_start": str(full_frame.index[0]),
            "source_end": str(full_frame.index[-1]),
            "selected_start": str(frame.index[0]),
            "selected_end": str(frame.index[-1]),
            "rows": len(frame),
            "columns": list(frame.columns),
            "missing_cells": int(frame.isna().sum().sum()),
            "units": "decimal_simple_return",
        }
    mom = frames.pop("mom_factor_monthly").rename(columns={"Mom": "MOM"})
    if list(mom.columns) != ["MOM"]:
        raise ValueError("Momentum factor source schema changed")
    factors = frames["factors_monthly"]
    if list(factors.columns) != ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]:
        raise ValueError("FF5 factor source schema changed")
    if not factors.index.isin(mom.index).all():
        raise ValueError("Momentum factor is missing required FF5 months")
    frames["factors_monthly"] = factors.join(mom, how="left")
    required_months = frames["factors_monthly"].index
    for key in ("size_bm_monthly", "momentum_monthly"):
        if not required_months.isin(frames[key].index).all():
            raise ValueError(f"{key} is missing required common months; no silent intersection")
    manifest = {
        "schema_version": 1,
        "created_at_utc": _utc_now(),
        "parser_version": PARSER_VERSION,
        "requested_start": start,
        "requested_end": end,
        "path": "P_public_overlap",
        "historical_vintage": "revised snapshot; no real-time vintages",
        "sources": records,
    }
    return PublicDataBundle(manifest=manifest, **frames)


def excess_returns(total_returns: pd.DataFrame, risk_free: pd.Series) -> pd.DataFrame:
    """Subtract aligned RF once; do not compound or subtract RF from long-short factors."""
    if not total_returns.index.is_unique or not risk_free.index.is_unique:
        raise ValueError("Duplicate return/RF dates")
    if not total_returns.index.isin(risk_free.index).all():
        raise ValueError("RF missing required dates")
    rf = risk_free.reindex(total_returns.index)
    if rf.isna().any():
        raise ValueError("RF has missing required observations")
    result = total_returns.sub(rf, axis=0)
    result.attrs.update({"units": "decimal_simple_return", "return_type": "excess"})
    return result


def compound_daily_returns(daily: pd.DataFrame, *, minimum_coverage: float = 1.0) -> pd.DataFrame:
    """Compound by month, preserving gaps instead of silently treating them as zero.

    Coverage concerns supplied trading rows; this function cannot detect trading
    dates absent from every column. Audit a calendar upstream for stock-level data.
    """
    if not isinstance(daily.index, pd.DatetimeIndex) or not daily.index.is_unique:
        raise ValueError("daily requires a unique DatetimeIndex")
    if not 0 < minimum_coverage <= 1 or (daily < -1).any().any():
        raise ValueError("Invalid minimum coverage or simple returns")
    group = daily.groupby(daily.index.to_period("M"))
    count = group.count()
    size = group.size()
    result = (1 + daily).groupby(daily.index.to_period("M")).prod(min_count=1) - 1
    result = result.where(count.div(size, axis=0) >= minimum_coverage)
    result.index.name = "date"
    result.attrs.update({"units": "decimal_simple_return", "frequency": "monthly"})
    return result


def save_public_bundle(
    bundle: PublicDataBundle, output_dir: str | Path, *, format: str = "csv"
) -> Path:
    """Save canonical tables plus checksums. CSV needs no optional parquet engine."""
    if format not in ("csv", "parquet"):
        raise ValueError("format must be csv or parquet")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(bundle.manifest)
    files = {}
    for key, frame in bundle.frames().items():
        path = directory / f"{key}.{format}"
        serial = frame.copy()
        serial.index = serial.index.astype(str)
        serial.index.name = "date"
        if format == "csv":
            _atomic_bytes(path, serial.to_csv(float_format="%.12g", na_rep="").encode())
        else:
            with tempfile.NamedTemporaryFile(
                dir=directory, suffix=".parquet", delete=False
            ) as handle:
                temporary = Path(handle.name)
            try:
                serial.to_parquet(temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        files[key] = {
            "filename": path.name,
            "sha256": sha256_bytes(path.read_bytes()),
            "frequency": "monthly" if isinstance(frame.index, pd.PeriodIndex) else "daily",
            "rows": len(frame),
            "columns": list(frame.columns),
        }
        if "trading_calendar" in frame.attrs:
            calendar = pd.DatetimeIndex(frame.attrs["trading_calendar"])
            if (
                calendar.has_duplicates
                or not calendar.is_monotonic_increasing
                or not frame.index.isin(calendar).all()
            ):
                raise ValueError("Invalid explicit exchange calendar")
            files[key]["trading_calendar"] = calendar.strftime("%Y-%m-%d").tolist()
            files[key]["calendar_sha256"] = sha256_bytes(
                json.dumps(files[key]["trading_calendar"]).encode()
            )
    manifest["canonical_files"] = files
    manifest_path = directory / "manifest.json"
    _atomic_bytes(manifest_path, json.dumps(manifest, indent=2).encode())
    return manifest_path


def load_public_bundle(output_dir: str | Path) -> PublicDataBundle:
    """Implement the `load_public_bundle` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output_dir: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    directory = Path(output_dir)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported bundle schema version")
    frames = {}
    for key, metadata in manifest["canonical_files"].items():
        if (
            key not in SOURCES and key not in {"factors_daily", "demand_weights_monthly"}
        ) or key == "mom_factor_monthly":
            raise ValueError("Unknown canonical bundle table")
        filename = metadata["filename"]
        if Path(filename).name != filename:
            raise ValueError("Unsafe canonical table filename")
        path = directory / filename
        if sha256_bytes(path.read_bytes()) != metadata["sha256"]:
            raise ValueError(f"Canonical table checksum mismatch: {key}")
        if path.suffix == ".csv":
            frame = pd.read_csv(path, index_col="date")
        elif path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            raise ValueError("Unsupported canonical table format")
        if metadata["frequency"] == "monthly":
            frame.index = pd.PeriodIndex(frame.index.astype(str), freq="M", name="date")
        else:
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
        if len(frame) != metadata["rows"] or list(frame.columns) != metadata["columns"]:
            raise ValueError(f"Canonical table schema mismatch: {key}")
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError(f"Invalid canonical dates: {key}")
        frame.attrs.update(
            {
                "units": "aggregation_weight"
                if key == "demand_weights_monthly"
                else "decimal_simple_return",
                "frequency": metadata["frequency"],
            }
        )
        if "trading_calendar" in metadata:
            calendar_values = metadata["trading_calendar"]
            if sha256_bytes(json.dumps(calendar_values).encode()) != metadata.get(
                "calendar_sha256"
            ):
                raise ValueError("Frozen trading-calendar checksum mismatch")
            calendar = pd.DatetimeIndex(calendar_values)
            if (
                calendar.has_duplicates
                or not calendar.is_monotonic_increasing
                or not frame.index.isin(calendar).all()
            ):
                raise ValueError("Invalid canonical exchange calendar")
            frame.attrs["trading_calendar"] = calendar
        frames[key] = frame
    return PublicDataBundle(manifest=manifest, **frames)


def download_tushare_api(
    endpoint: str, params: dict, cache_dir: str | Path, *, token_env: str = "TUSHARE_TOKEN"
) -> Path:
    """Optional permission-dependent China adapter; credentials never enter metadata.

    Raw provider fields are preserved. This does not certify adjustment, historical
    classification, delisting completeness, or the S-path permanent-id requirements.
    Some APIs require points/paid permissions; they are not a default free input.
    """
    allowed = {
        "stock_basic",
        "daily",
        "daily_basic",
        "adj_factor",
        "fina_indicator",
        "income",
        "balancesheet",
    }
    if endpoint not in allowed or any("token" in key.lower() for key in params):
        raise ValueError("Unsupported Tushare endpoint or credential in parameters")
    token = os.getenv(token_env)
    if not token:
        raise RuntimeError(f"Set the credential environment variable {token_env}")
    try:
        import tushare as ts
    except ImportError as error:
        raise RuntimeError("Install the optional Tushare dependency first") from error
    try:
        result = getattr(ts.pro_api(token), endpoint)(**params)
    except Exception as error:  # noqa: BLE001 -- sanitize credential-bearing SDK errors
        raise RuntimeError(
            f"Tushare request failed ({type(error).__name__}); verify endpoint permission"
        ) from None
    if result is None or result.empty:
        raise ValueError("Tushare returned no observations")
    request = {"endpoint": endpoint, "params": params}
    serial = 0
    path = Path(cache_dir) / f"tushare_{endpoint}_request_{serial:06d}.csv"
    while path.exists():
        serial += 1
        path = Path(cache_dir) / f"tushare_{endpoint}_request_{serial:06d}.csv"
    raw = result.to_csv(index=False).encode()
    _atomic_bytes(path, raw)
    _atomic_bytes(
        path.with_suffix(".json"),
        json.dumps(
            {
                **request,
                "retrieved_at_utc": _utc_now(),
                "sha256": sha256_bytes(raw),
                "rows": len(result),
                "columns": list(result.columns),
                "license": "user must verify API permission and redistribution terms",
            },
            indent=2,
        ).encode(),
    )
    return path


def _tushare_pro(token_env: str):
    """Implement the `_tushare_pro` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param token_env: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    token = os.getenv(token_env)
    if not token:
        raise RuntimeError(f"Set the credential environment variable {token_env}")
    try:
        import tushare as ts
    except ImportError as error:
        raise RuntimeError("Install the optional Tushare dependency first") from error
    return ts.pro_api(token)


def _tushare_trade_dates(pro, start_date: str, end_date: str) -> list[str]:
    """Implement the `_tushare_trade_dates` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param pro: Input argument used by this operation.
    :param start_date: Input argument used by this operation.
    :param end_date: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    calendar = pro.trade_cal(exchange="SSE", start_date=start_date, end_date=end_date)
    if calendar is None or calendar.empty:
        raise ValueError("Tushare trade_cal returned no observations")
    dates = sorted(calendar.loc[calendar["is_open"] == 1, "cal_date"].astype(str).tolist())
    if not dates:
        raise ValueError("No open trading dates in the requested range")
    return dates


def _paginate_trade_dates(
    pro, endpoint: str, dates: Sequence[str], *, sleep: float
) -> pd.DataFrame:
    """Implement the `_paginate_trade_dates` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param pro: Input argument used by this operation.
    :param endpoint: Input argument used by this operation.
    :param dates: Input argument used by this operation.
    :param sleep: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frames = []
    for date in dates:
        result = getattr(pro, endpoint)(trade_date=date)
        if result is not None and not result.empty:
            frames.append(result)
        if sleep:
            time.sleep(sleep)
    if not frames:
        raise ValueError(f"{endpoint} returned no observations across the trade calendar")
    return pd.concat(frames, ignore_index=True)


def _report_periods(start_date: str, end_date: str) -> list[str]:
    """Implement the `_report_periods` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param start_date: Input argument used by this operation.
    :param end_date: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    periods = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        for month_day in ("0331", "0630", "0930", "1231"):
            period = f"{year}{month_day}"
            if start_date <= period <= end_date:
                periods.append(period)
    return periods


def _paginate_periods(pro, endpoint: str, periods: Sequence[str], *, sleep: float) -> pd.DataFrame:
    """Implement the `_paginate_periods` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param pro: Input argument used by this operation.
    :param endpoint: Input argument used by this operation.
    :param periods: Input argument used by this operation.
    :param sleep: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frames = []
    for period in periods:
        result = getattr(pro, endpoint)(period=period)
        if result is not None and not result.empty:
            frames.append(result)
        if sleep:
            time.sleep(sleep)
    if not frames:
        raise ValueError(f"{endpoint} returned no observations across the report periods")
    return pd.concat(frames, ignore_index=True)


def _stock_basic_all(pro, *, sleep: float) -> pd.DataFrame:
    """Implement the `_stock_basic_all` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param pro: Input argument used by this operation.
    :param sleep: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frames = []
    for status in ("L", "D"):
        result = pro.stock_basic(list_status=status)
        if result is not None and not result.empty:
            frames.append(result)
        if sleep:
            time.sleep(sleep)
    if not frames:
        raise ValueError("stock_basic returned no observations")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset="ts_code", keep="first")


def download_tushare_preset(
    cache_dir: str | Path,
    *,
    start_date: str = "20140101",
    end_date: str = "20261231",
    token_env: str = "TUSHARE_TOKEN",
    sleep: float = 0.2,
) -> Path:
    """Download the full A-share S-route input set into a consolidated cache.

    Covers the five endpoints "build-ashare" consumes: "stock_basic",
    "daily", "adj_factor", "daily_basic" and "balancesheet". "daily",
    "adj_factor" and "daily_basic" are paginated over the SSE trade
    calendar; "balancesheet" over report periods; "stock_basic" over listed
    and delisted statuses to avoid a survival screen. Raw provider fields are
    preserved; this does not certify adjustment or point-in-time classification.
    """
    if not (start_date <= end_date):
        raise ValueError("start_date must be on or before end_date")
    if sleep < 0:
        raise ValueError("sleep must be non-negative")
    pro = _tushare_pro(token_env)
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dates = _tushare_trade_dates(pro, start_date, end_date)
    tables = {
        "stock_basic": _stock_basic_all(pro, sleep=sleep),
        "daily": _paginate_trade_dates(pro, "daily", dates, sleep=sleep),
        "adj_factor": _paginate_trade_dates(pro, "adj_factor", dates, sleep=sleep),
        "daily_basic": _paginate_trade_dates(pro, "daily_basic", dates, sleep=sleep),
        "balancesheet": _paginate_periods(
            pro, "balancesheet", _report_periods(start_date, end_date), sleep=sleep
        ),
    }
    files = {}
    for name, frame in tables.items():
        path = directory / f"{name}.csv"
        raw = frame.to_csv(index=False).encode()
        _atomic_bytes(path, raw)
        files[name] = {
            "filename": path.name,
            "rows": len(frame),
            "sha256": sha256_bytes(raw),
            "columns": list(frame.columns),
        }
    manifest = {
        "schema_version": 1,
        "path": "A_share_tushare_preset",
        "market": "China A-share",
        "start_date": start_date,
        "end_date": end_date,
        "retrieved_at_utc": _utc_now(),
        "files": files,
        "license": "user must verify API permission and redistribution terms",
    }
    manifest_path = directory / "preset_manifest.json"
    _atomic_bytes(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False).encode())
    return manifest_path
