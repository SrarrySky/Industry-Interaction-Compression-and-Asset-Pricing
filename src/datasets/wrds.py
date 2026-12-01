"""Convert licensed CRSP/Compustat extracts into the canonical S-route tables.

The converter is deliberately separate from portfolio construction. It records
provider-field assumptions, streams the multi-gigabyte CRSP daily file by
security, and never invents a disclosure date or delisting return.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STOCK_COLUMNS = [
    "permanent_id",
    "date",
    "ret",
    "dlret",
    "delisted",
    "market_cap",
    "exchange_code",
    "share_code",
    "volume",
    "delisting_code",
    "delisting_date",
]
CLASSIFICATION_COLUMNS = [
    "permanent_id",
    "valid_from",
    "valid_to",
    "published_at",
    "industry",
    "sic",
]
DISCLOSURE_COLUMNS = [
    "permanent_id",
    "fiscal_period_end",
    "published_at",
    "book_equity",
    "profitability_numerator",
    "total_assets",
    "capital_expenditure",
    "income_before_extraordinary",
    "net_income",
    "cash_flow",
]

# Kenneth French 12-industry SIC definition. Valid SIC codes outside the first
# eleven menus map to Other; missing/invalid SIC codes remain unavailable.
FF12_RANGES: Mapping[str, tuple[tuple[int, int], ...]] = {
    "NoDur": ((100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)),
    "Durbl": (
        (2500, 2519),
        (2590, 2599),
        (3630, 3659),
        (3710, 3711),
        (3714, 3714),
        (3716, 3716),
        (3750, 3751),
        (3792, 3792),
        (3900, 3939),
        (3990, 3999),
    ),
    "Manuf": (
        (2520, 2589),
        (2600, 2699),
        (2750, 2769),
        (3000, 3099),
        (3200, 3569),
        (3580, 3621),
        (3623, 3629),
        (3700, 3709),
        (3712, 3713),
        (3715, 3715),
        (3717, 3749),
        (3752, 3791),
        (3793, 3799),
        (3830, 3839),
        (3860, 3899),
    ),
    "Enrgy": ((1200, 1399), (2900, 2999)),
    "Chems": ((2800, 2829), (2840, 2899)),
    "BusEq": ((3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)),
    "Telcm": ((4800, 4899),),
    "Utils": ((4900, 4949),),
    "Shops": ((5000, 5999), (7200, 7299), (7600, 7699)),
    "Hlth": ((2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)),
    "Money": ((6000, 6999),),
}


def _require(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    """Implement the `_require` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param columns: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(missing)}")


def _file_hash(path: Path) -> str:
    """Implement the `_file_hash` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_record(path: Path) -> dict[str, Any]:
    """Implement the `_source_record` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return {"filename": path.name, "bytes": path.stat().st_size, "sha256": _file_hash(path)}


def _atomic_frame(frame: pd.DataFrame, path: Path) -> None:
    """Implement the `_atomic_frame` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_csv(temporary, index=False, float_format="%.12g", na_rep="")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(value: Mapping[str, Any], path: Path) -> None:
    """Implement the `_atomic_json` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _numeric(values: pd.Series, label: str) -> pd.Series:
    """Implement the `_numeric` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    raw = values.astype("string").str.strip()
    result = pd.to_numeric(raw, errors="coerce")
    recognized_missing = raw.isna() | raw.eq("") | raw.str.fullmatch(r"\.[A-Za-z]?", na=False)
    recognized_missing |= raw.str.lower().isin({"na", "nan", "null", "none"})
    invalid = result.isna() & ~recognized_missing
    if invalid.any():
        examples = sorted(raw.loc[invalid].dropna().unique().tolist())[:5]
        raise ValueError(f"{label} contains unrecognized nonnumeric values: {examples}")
    return result.astype(float)


def _dates(values: pd.Series, label: str, *, allow_open_end: bool = False) -> pd.Series:
    """Implement the `_dates` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param values: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :param allow_open_end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    raw = values.astype("string").str.strip()
    if allow_open_end:
        raw = raw.mask(raw.str.startswith("9999", na=False))
    result = pd.to_datetime(raw, errors="coerce")
    invalid = raw.notna() & raw.ne("") & result.isna()
    if invalid.any():
        examples = sorted(raw.loc[invalid].unique().tolist())[:5]
        raise ValueError(f"{label} contains invalid dates: {examples}")
    return result


def sic_to_ff12(value: Any) -> str | None:
    """Map one valid historical SIC code to the frozen French-12 menu."""
    if pd.isna(value):
        return None
    try:
        sic = int(float(value))
    except (TypeError, ValueError):
        return None
    if not 1 <= sic <= 9999:
        return None
    for industry, ranges in FF12_RANGES.items():
        if any(lower <= sic <= upper for lower, upper in ranges):
            return industry
    return "Other"


def _security_blocks(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    """Yield complete CRSP security histories from a PERMNO/date-sorted CSV."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    batches = pd.read_csv(path, dtype={"permno": "string"}, chunksize=chunk_rows)
    pending: pd.DataFrame | None = None
    seen: set[str] = set()
    for batch in batches:
        _require(batch, ("permno", "date"), "CRSP DSF")
        if batch["permno"].isna().any():
            raise ValueError("CRSP DSF contains missing PERMNO")
        block = pd.concat([pending, batch], ignore_index=True) if pending is not None else batch
        final_id = str(block["permno"].iloc[-1])
        ready = block.loc[block["permno"].astype(str).ne(final_id)]
        pending = block.loc[block["permno"].astype(str).eq(final_id)].copy()
        for identifier, history in ready.groupby("permno", sort=False):
            key = str(identifier)
            if key in seen:
                raise ValueError("CRSP DSF security histories are not contiguous")
            seen.add(key)
            yield history.copy()
    if pending is not None and len(pending):
        key = str(pending["permno"].iloc[0])
        if key in seen:
            raise ValueError("CRSP DSF security history repeats at input end")
        yield pending


def _load_delistings(path: Path) -> dict[str, pd.DataFrame]:
    """Implement the `_load_delistings` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frame = pd.read_csv(path, dtype={"permno": "string"})
    _require(frame, ("permno", "dlstcd", "dlret", "dlpdt"), "CRSP delisting")
    if frame["permno"].isna().any():
        raise ValueError("CRSP delisting contains missing PERMNO")
    frame["event_date"] = _dates(frame["dlpdt"], "dlpdt")
    if "dlstdt" in frame:
        frame["event_date"] = frame["event_date"].fillna(_dates(frame["dlstdt"], "dlstdt"))
    if frame["event_date"].isna().any():
        raise ValueError("Every delisting event needs dlpdt or dlstdt")
    frame["dlret"] = _numeric(frame["dlret"], "dlret")
    frame["dlstcd"] = _numeric(frame["dlstcd"], "dlstcd")
    return {
        str(identifier): group.sort_values("event_date").copy()
        for identifier, group in frame.groupby("permno", sort=False)
    }


def _convert_stock_history(
    history: pd.DataFrame,
    events: pd.DataFrame | None,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Implement the `_convert_stock_history` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param history: Input argument used by this operation.
    :param events: Input argument used by this operation.
    :param start: Input argument used by this operation.
    :param end: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    _require(
        history,
        ("permno", "date", "exchcd", "shrcd", "prc", "ret", "shrout", "vol"),
        "CRSP DSF",
    )
    identifier = str(history["permno"].iloc[0])
    if history["permno"].astype(str).ne(identifier).any():
        raise ValueError("A streamed CRSP block contains multiple PERMNO values")
    dates = _dates(history["date"], "CRSP date")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"CRSP dates must be unique and sorted within PERMNO {identifier}")
    result = pd.DataFrame(
        {
            "permanent_id": identifier,
            "date": dates,
            "ret": _numeric(history["ret"], "ret"),
            "dlret": np.nan,
            "delisted": False,
            "market_cap": _numeric(history["prc"], "prc").abs()
            * _numeric(history["shrout"], "shrout")
            * 1000.0,
            "exchange_code": _numeric(history["exchcd"], "exchcd"),
            "share_code": _numeric(history["shrcd"], "shrcd"),
            "volume": _numeric(history["vol"], "vol"),
            "delisting_code": np.nan,
            "delisting_date": pd.NaT,
        }
    ).reset_index(drop=True)
    if result[["exchange_code", "share_code"]].isna().any().any():
        raise ValueError(f"Eligibility code missing for PERMNO {identifier}")
    if (result["market_cap"].dropna() < 0).any() or (result["ret"].dropna() < -1).any():
        raise ValueError(f"Invalid return or market cap for PERMNO {identifier}")
    counts = {"events": 0, "aligned": 0, "missing_dlret": 0}
    if events is not None:
        for event in events.itertuples(index=False):
            counts["events"] += 1
            eligible = np.flatnonzero(result["date"].le(event.event_date).to_numpy())
            if not len(eligible):
                continue
            position = int(eligible[-1])
            if bool(result.loc[position, "delisted"]):
                raise ValueError(
                    f"Multiple delisting events align to one row for PERMNO {identifier}"
                )
            result.loc[position, "delisted"] = True
            result.loc[position, "dlret"] = event.dlret
            result.loc[position, "delisting_code"] = event.dlstcd
            result.loc[position, "delisting_date"] = event.event_date
            counts["aligned"] += 1
            counts["missing_dlret"] += int(pd.isna(event.dlret))
    result = result.loc[result["date"].between(start, end), STOCK_COLUMNS]
    return result, counts


def convert_crsp_stocks(
    dsf_path: str | Path,
    delist_path: str | Path,
    output_path: str | Path,
    *,
    start: str = "1970-01-01",
    end: str = "2024-12-31",
    chunk_rows: int = 250_000,
) -> dict[str, Any]:
    """Stream CRSP DSF and attach each delisting event to its last prior row."""
    dsf_path, delist_path, output_path = map(Path, (dsf_path, delist_path, output_path))
    events = _load_delistings(delist_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
    totals = {
        "rows": 0,
        "securities": 0,
        "delisting_events": sum(len(value) for value in events.values()),
        "aligned_delisting_events": 0,
        "missing_dlret_events": 0,
    }
    used_event_ids: set[str] = set()
    try:
        first = True
        for history in _security_blocks(dsf_path, chunk_rows):
            identifier = str(history["permno"].iloc[0])
            converted, counts = _convert_stock_history(
                history,
                events.get(identifier),
                start=pd.Timestamp(start),
                end=pd.Timestamp(end),
            )
            if identifier in events:
                used_event_ids.add(identifier)
            if len(converted):
                converted.to_csv(
                    temporary,
                    mode="w" if first else "a",
                    header=first,
                    index=False,
                    float_format="%.12g",
                    na_rep="",
                )
                first = False
            totals["rows"] += len(converted)
            totals["securities"] += 1
            totals["aligned_delisting_events"] += counts["aligned"]
            totals["missing_dlret_events"] += counts["missing_dlret"]
        if first:
            raise ValueError("CRSP DSF produced no canonical rows")
        totals["unmatched_delisting_security_ids"] = len(set(events).difference(used_event_ids))
        totals["unaligned_delisting_events"] = (
            totals["delisting_events"] - totals["aligned_delisting_events"]
        )
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return totals


def convert_crsp_classifications(
    history_path: str | Path, output_path: str | Path
) -> dict[str, Any]:
    """Convert CRSP name history into point-in-time, right-open FF12 intervals."""
    frame = pd.read_csv(history_path, dtype={"permno": "string"})
    _require(frame, ("permno", "siccd", "hsiccd", "namedt", "nameenddt"), "CRSP names")
    if frame["permno"].isna().any():
        raise ValueError("CRSP name history contains missing PERMNO")
    frame["valid_from"] = _dates(frame["namedt"], "namedt")
    inclusive_end = _dates(frame["nameenddt"], "nameenddt", allow_open_end=True)
    frame["valid_to"] = inclusive_end + pd.Timedelta(days=1)
    historical = _numeric(frame["hsiccd"], "hsiccd")
    current = _numeric(frame["siccd"], "siccd")
    frame["sic"] = historical.where(historical.between(1, 9999), current)
    frame["industry"] = frame["sic"].map(sic_to_ff12)
    invalid = frame["valid_from"].isna() | frame["industry"].isna()
    selected = pd.DataFrame(
        {
            "permanent_id": frame.loc[~invalid, "permno"].astype(str),
            "valid_from": frame.loc[~invalid, "valid_from"],
            "valid_to": frame.loc[~invalid, "valid_to"],
            # CRSP name history has no separate publication timestamp. The
            # effective date is the explicitly recorded information-date proxy.
            "published_at": frame.loc[~invalid, "valid_from"],
            "industry": frame.loc[~invalid, "industry"],
            "sic": frame.loc[~invalid, "sic"].astype(int),
        }
    ).sort_values(["permanent_id", "valid_from"])
    exact = selected.duplicated(CLASSIFICATION_COLUMNS, keep="first")
    selected = selected.loc[~exact]
    conflicts = selected.duplicated(["permanent_id", "valid_from", "published_at"], keep=False)
    if conflicts.any():
        raise ValueError("Conflicting SIC histories share one PERMNO/effective date")
    _atomic_frame(selected[CLASSIFICATION_COLUMNS], Path(output_path))
    return {
        "input_rows": len(frame),
        "output_rows": len(selected),
        "excluded_missing_date_or_sic": int(invalid.sum()),
        "exact_duplicates_removed": int(exact.sum()),
        "publication_proxy": "published_at equals CRSP namedt; provider has no release field",
        "valid_to_rule": "CRSP inclusive nameenddt converted to right-open next calendar day",
    }


def _quarterly_rdq(path: str | Path | None) -> dict[tuple[str, pd.Timestamp], pd.Timestamp]:
    """Implement the `_quarterly_rdq` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if path is None:
        return {}
    frame = pd.read_csv(
        path,
        dtype={"gvkey": "string"},
        usecols=["gvkey", "datadate", "fqtr", "rdq"],
    )
    frame = frame.loc[pd.to_numeric(frame["fqtr"], errors="coerce").eq(4)].copy()
    frame["datadate"] = _dates(frame["datadate"], "quarterly datadate")
    frame["rdq"] = _dates(frame["rdq"], "quarterly rdq")
    frame = frame.dropna(subset=["gvkey", "datadate", "rdq"])
    frame = frame.loc[frame["rdq"] >= frame["datadate"]]
    grouped = frame.groupby(["gvkey", "datadate"], sort=False)["rdq"].min()
    return {(str(gvkey), date): value for (gvkey, date), value in grouped.items()}


def _load_links(path: str | Path) -> pd.DataFrame:
    """Implement the `_load_links` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    links = pd.read_csv(path, dtype={"gvkey": "string", "permno": "string"})
    _require(
        links,
        ("gvkey", "permno", "linkdt", "linkenddt", "linktype", "linkprim"),
        "CCM links",
    )
    links = links.loc[
        links["linktype"].isin(["LU", "LC"]) & links["linkprim"].isin(["P", "C"])
    ].copy()
    if links[["gvkey", "permno"]].isna().any().any():
        raise ValueError("Eligible CCM links require GVKEY and PERMNO")
    links["linkdt"] = _dates(links["linkdt"], "linkdt")
    links["linkenddt"] = _dates(links["linkenddt"], "linkenddt", allow_open_end=True)
    links["linkdt"] = links["linkdt"].fillna(pd.Timestamp("1900-01-01"))
    links["linkenddt"] = links["linkenddt"].fillna(pd.Timestamp("2100-12-31"))
    return links.drop_duplicates()


def _link_chunk(frame: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Implement the `_link_chunk` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param links: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    source = frame.reset_index(drop=True).copy()
    source["_row"] = np.arange(len(source))
    merged = source.merge(links, on="gvkey", how="left", validate="many_to_many")
    active = merged["datadate"].ge(merged["linkdt"]) & merged["datadate"].le(merged["linkenddt"])
    merged = merged.loc[active & merged["permno"].notna()].copy()
    ambiguity = merged.groupby("_row")["permno"].nunique()
    bad = ambiguity.loc[ambiguity > 1]
    if len(bad):
        raise ValueError(f"Ambiguous active CCM links for {len(bad)} Compustat rows")
    merged = merged.drop_duplicates("_row", keep="first")
    return merged, len(source) - merged["_row"].nunique()


def convert_compustat_disclosures(
    funda_path: str | Path,
    link_path: str | Path,
    output_path: str | Path,
    *,
    quarterly_path: str | Path | None = None,
    chunk_rows: int = 100_000,
    unit_multiplier: float = 1_000_000.0,
) -> dict[str, Any]:
    """Create actual-date, CCM-linked disclosures in the stock panel's dollar units."""
    if chunk_rows < 1 or not np.isfinite(unit_multiplier) or unit_multiplier <= 0:
        raise ValueError("Positive chunk_rows and unit_multiplier are required")
    links = _load_links(link_path)
    quarterly = _quarterly_rdq(quarterly_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
    required = (
        "gvkey",
        "datadate",
        "rdq",
        "seq",
        "ceq",
        "pstk",
        "pstkrv",
        "pstkl",
        "txdb",
        "itcb",
        "revt",
        "cogs",
        "xsga",
        "xint",
        "at",
        "capx",
        "ib",
        "ni",
        "dp",
        "oancf",
    )
    totals = {
        "input_rows": 0,
        "output_rows": 0,
        "rdq_filled_from_quarterly": 0,
        "excluded_missing_rdq": 0,
        "excluded_invalid_book_equity": 0,
        "excluded_no_active_ccm_link": 0,
    }
    seen: set[tuple[str, str, str]] = set()
    first = True
    try:
        batches = pd.read_csv(funda_path, dtype={"gvkey": "string"}, chunksize=chunk_rows)
        for frame in batches:
            _require(frame, required, "Compustat funda")
            totals["input_rows"] += len(frame)
            if frame["gvkey"].isna().any():
                raise ValueError("Compustat funda contains missing GVKEY")
            frame["datadate"] = _dates(frame["datadate"], "datadate")
            frame["rdq"] = _dates(frame["rdq"], "rdq")
            if frame["datadate"].isna().any():
                raise ValueError("Compustat fiscal period end cannot be missing")
            missing_rdq = frame["rdq"].isna()
            if missing_rdq.any() and quarterly:
                replacements = [
                    quarterly.get((str(gvkey), datadate), pd.NaT)
                    for gvkey, datadate in zip(
                        frame.loc[missing_rdq, "gvkey"], frame.loc[missing_rdq, "datadate"]
                    )
                ]
                fill = pd.Series(
                    replacements, index=frame.index[missing_rdq], dtype="datetime64[ns]"
                )
                frame.loc[missing_rdq, "rdq"] = fill
                totals["rdq_filled_from_quarterly"] += int(fill.notna().sum())
            for column in required[3:]:
                frame[column] = _numeric(frame[column], column)
            preferred = frame["pstk"].combine_first(frame["pstkrv"]).combine_first(frame["pstkl"])
            preferred = preferred.fillna(0.0)
            equity = frame["seq"].combine_first(frame["ceq"] + preferred)
            book_equity = equity + frame["txdb"].fillna(0.0) + frame["itcb"].fillna(0.0)
            book_equity -= preferred
            frame["book_equity"] = book_equity * unit_multiplier
            frame["profitability_numerator"] = (
                frame["revt"] - frame["cogs"] - frame["xsga"] - frame["xint"]
            ) * unit_multiplier
            frame["total_assets"] = frame["at"] * unit_multiplier
            frame["capital_expenditure"] = frame["capx"] * unit_multiplier
            frame["income_before_extraordinary"] = frame["ib"] * unit_multiplier
            frame["net_income"] = frame["ni"] * unit_multiplier
            frame["cash_flow"] = frame["oancf"].combine_first(frame["ib"] + frame["dp"])
            frame["cash_flow"] *= unit_multiplier
            missing_date = frame["rdq"].isna() | frame["rdq"].lt(frame["datadate"])
            invalid_be = frame["book_equity"].isna() | ~np.isfinite(frame["book_equity"])
            totals["excluded_missing_rdq"] += int(missing_date.sum())
            totals["excluded_invalid_book_equity"] += int((~missing_date & invalid_be).sum())
            frame = frame.loc[~missing_date & ~invalid_be].copy()
            linked, unmatched = _link_chunk(frame, links)
            totals["excluded_no_active_ccm_link"] += unmatched
            selected = pd.DataFrame(
                {
                    "permanent_id": linked["permno"].astype(str),
                    "fiscal_period_end": linked["datadate"],
                    "published_at": linked["rdq"],
                    **{column: linked[column] for column in DISCLOSURE_COLUMNS[3:]},
                }
            )
            keys = list(
                zip(
                    selected["permanent_id"],
                    selected["fiscal_period_end"].astype(str),
                    selected["published_at"].astype(str),
                )
            )
            duplicates = [key for key in keys if key in seen]
            if duplicates or len(keys) != len(set(keys)):
                raise ValueError("Duplicate canonical disclosure event after CCM linking")
            seen.update(keys)
            if len(selected):
                selected.to_csv(
                    temporary,
                    mode="w" if first else "a",
                    header=first,
                    index=False,
                    float_format="%.12g",
                    na_rep="",
                )
                first = False
            totals["output_rows"] += len(selected)
        if first:
            raise ValueError("Compustat conversion produced no canonical disclosures")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    totals["book_equity_rule"] = (
        "(SEQ else CEQ+preferred_stock) + TXDB + ITCB - preferred_stock; "
        "preferred order PSTK/PSTKRV/PSTKL"
    )
    totals["unit_multiplier"] = unit_multiplier
    totals["restatement_scope"] = (
        "current Compustat vintage; historical restatement vintages are not reconstructed"
    )
    return totals


def build_wrds_inputs(
    dsf_path: str | Path,
    delist_path: str | Path,
    name_history_path: str | Path,
    funda_path: str | Path,
    link_path: str | Path,
    output_dir: str | Path,
    *,
    quarterly_path: str | Path | None = None,
    start: str = "1970-01-01",
    end: str = "2024-12-31",
    stock_chunk_rows: int = 250_000,
    funda_chunk_rows: int = 100_000,
    unit_multiplier: float = 1_000_000.0,
) -> Path:
    """Build the three canonical S-route CSV files and a reproducibility manifest."""
    sources = {
        "dsf": Path(dsf_path),
        "delist": Path(delist_path),
        "name_history": Path(name_history_path),
        "funda": Path(funda_path),
        "linktable": Path(link_path),
    }
    if quarterly_path is not None:
        sources["fundq"] = Path(quarterly_path)
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing WRDS source files: {missing}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    targets = {
        "stocks": output / "stocks.csv",
        "classifications": output / "classifications.csv",
        "disclosures": output / "disclosures.csv",
        "manifest": output / "wrds_conversion_manifest.json",
    }
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Use a fresh WRDS conversion directory; found: {existing}")
    source_stats = {
        name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for name, path in sources.items()
    }
    stock_audit = convert_crsp_stocks(
        sources["dsf"],
        sources["delist"],
        targets["stocks"],
        start=start,
        end=end,
        chunk_rows=stock_chunk_rows,
    )
    classification_audit = convert_crsp_classifications(
        sources["name_history"], targets["classifications"]
    )
    disclosure_audit = convert_compustat_disclosures(
        sources["funda"],
        sources["linktable"],
        targets["disclosures"],
        quarterly_path=sources.get("fundq"),
        chunk_rows=funda_chunk_rows,
        unit_multiplier=unit_multiplier,
    )
    for name, path in sources.items():
        current = {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        if current != source_stats[name]:
            raise ValueError(f"WRDS source changed during conversion: {path}")
    manifest = {
        "schema_version": 1,
        "path": "WRDS_CRSP_Compustat_to_S_schema",
        "sample": {"start": start, "end": end},
        "sources": {name: _source_record(path) for name, path in sources.items()},
        "outputs": {
            name: _source_record(path) for name, path in targets.items() if name != "manifest"
        },
        "audits": {
            "stocks": stock_audit,
            "classifications": classification_audit,
            "disclosures": disclosure_audit,
        },
        "policies": {
            "delisting_alignment": "each event attaches to the last DSF observation on/before event date",
            "missing_dlret": "preserved missing; stock_project must use an explicit policy",
            "classification": "HSICCD preferred, SICCD fallback, frozen FF12 mapping",
            "classification_publication": "CRSP namedt used as explicit proxy; separately disclosed",
            "disclosure_publication": "actual RDQ only; exact-date FUNDQ fills allowed",
            "ccm": "active LU/LC and P/C link at fiscal period end; ambiguity fails",
            "market_cap_units": "USD = abs(PRC) * SHROUT * 1000",
            "accounting_units": f"Compustat values multiplied by {unit_multiplier:g}",
        },
        "limitations": [
            "Provider-universe completeness and license compliance require an external audit.",
            "Current-vintage Compustat values do not reconstruct historical restatement vintages.",
            "CRSP name history has no separate classification publication timestamp.",
        ],
    }
    _atomic_json(manifest, targets["manifest"])
    return targets["manifest"]


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsf", default="data/CRSP/crsp_dsf.csv")
    parser.add_argument("--delist", default="data/CRSP/crsp_dsedelist.csv")
    parser.add_argument("--name-history", default="data/CRSP/crsp_name_history.csv")
    parser.add_argument("--funda", default="data/CRSP/comp_funda.csv")
    parser.add_argument("--fundq", default="data/CRSP/comp_fundq.csv")
    parser.add_argument("--linktable", default="data/CRSP/crsp_ccmxpf_linktable.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", default="1970-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--stock-chunk-rows", type=int, default=250_000)
    parser.add_argument("--funda-chunk-rows", type=int, default=100_000)
    parser.add_argument("--compustat-unit-multiplier", type=float, default=1_000_000.0)
    args = parser.parse_args(argv)
    manifest = build_wrds_inputs(
        args.dsf,
        args.delist,
        args.name_history,
        args.funda,
        args.linktable,
        args.output,
        quarterly_path=args.fundq,
        start=args.start,
        end=args.end,
        stock_chunk_rows=args.stock_chunk_rows,
        funda_chunk_rows=args.funda_chunk_rows,
        unit_multiplier=args.compustat_unit_multiplier,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
