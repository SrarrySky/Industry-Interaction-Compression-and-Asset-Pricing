"""A-share (Tushare) provider adapter for the separated-assets S path.

Maps raw Tushare exports into the canonical stock/classification/disclosure
schemas consumed by "stocks" and "stock_project". This implements the China
cross-market extension of design document section 17, not the US S path. No
history is fabricated: adjustment, board mapping, delisting flags and actual
publication dates are derived only from provider fields, and every
preregistration-required decision is called out explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Board -> canonical S-schema codes. The S schema only admits ordinary common
# shares (share_code 10/11) and a provider mapping to exchange_code 1/2/3.
# This board mapping is a preregistered research decision (design doc 17.2):
# 1 = 主板, 2 = 创业板/科创板, 3 = 北交所. Change the table, not the logic.
BOARD_EXCHANGE_CODE = {"main": 1, "chinext": 2, "star": 2, "bse": 3}
BOARD_SHARE_CODE = {"main": 10, "chinext": 10, "star": 10, "bse": 10}

# Common industry classification for cross-market transfer (design doc 17.2).
# FF12 is reused as the preregistered common menu. The researcher must supply
# the A-share -> common mapping via "apply_common_industry_map"; this constant
# only fixes the menu and must not be changed after the transfer protocol freezes.
COMMON_INDUSTRIES = (
    "NoDur",
    "Durbl",
    "Manuf",
    "Enrgy",
    "Chems",
    "BusEq",
    "Telcm",
    "Utils",
    "Shops",
    "Hlth",
    "Money",
    "Other",
)


def board_of(ts_code: str) -> str | None:
    """Classify a Tushare "ts_code" into main/chinext/star/bse, or None.

    B-shares (200/900) and any unrecognized code are excluded from the ordinary
    common-share universe. Exchange suffix is authoritative when present.
    """
    code, _, exchange = str(ts_code).partition(".")
    digits = code.zfill(6)
    if digits.startswith(("20", "90")):  # B 股
        return None
    if exchange == "BJ":
        return "bse"
    if exchange == "SH":
        return "star" if digits.startswith("688") else "main"
    if exchange == "SZ":
        return "chinext" if digits.startswith("30") else "main"
    return None


def classify_security(ts_code: str) -> tuple[int | None, int | None]:
    """Return (exchange_code, share_code) or (None, None) for non-A shares."""
    board = board_of(ts_code)
    if board is None:
        return None, None
    return BOARD_EXCHANGE_CODE[board], BOARD_SHARE_CODE[board]


def total_return_from_adj(daily: pd.DataFrame, adj_factor: pd.DataFrame) -> pd.DataFrame:
    """Compute dividend/split-inclusive simple return via backward-adjusted close.

    "close * adj_factor" is the Tushare backward-adjusted price; the ratio to
    the previous observation is the total simple return. Missing adjustment or
    out-of-order dates fail rather than silently misalign.
    """
    required = {"ts_code", "trade_date", "close"}
    if not required.issubset(daily.columns):
        raise ValueError(f"daily missing required columns: {sorted(required - set(daily.columns))}")
    if not {"ts_code", "trade_date", "adj_factor"}.issubset(adj_factor.columns):
        raise ValueError("adj_factor missing required columns: ts_code, trade_date, adj_factor")
    prices = daily[list(required)].copy()
    adjustment = adj_factor[["ts_code", "trade_date", "adj_factor"]].copy()
    merged = prices.merge(
        adjustment, on=["ts_code", "trade_date"], how="left", validate="one_to_one"
    )
    if merged["adj_factor"].isna().any():
        raise ValueError("adj_factor missing for one or more daily observations")
    merged = merged.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    merged["adj_close"] = merged["close"] * merged["adj_factor"]
    merged["ret"] = merged.groupby("ts_code", sort=False)["adj_close"].transform(
        lambda series: series / series.shift(1) - 1
    )
    return merged[["ts_code", "trade_date", "ret"]]


def _delisted_flags(panel: pd.DataFrame, stock_basic: pd.DataFrame) -> pd.Series:
    """Flag a security's final observed row when the provider marks it delisted.

    Tushare "stock_basic" carries "list_status" and "delist_date"; a
    security delisted during history stops appearing in "daily". Only the last
    observed row is flagged, so the delisting event is not back-filled. The
    returned series preserves the input index for alignment with the panel.
    """
    listing = stock_basic.set_index("ts_code")[["list_status", "delist_date"]]
    trade = pd.to_datetime(panel["trade_date"], format="%Y%m%d", errors="coerce")
    list_status = panel["ts_code"].map(listing["list_status"])
    delist = _dates(panel["ts_code"].map(listing["delist_date"]))
    last = panel.groupby("ts_code", sort=False)["trade_date"].transform("max")
    is_last = trade.eq(pd.to_datetime(last, format="%Y%m%d"))
    sample_end = trade.max()
    return (is_last & list_status.eq("D") & delist.notna() & delist.le(sample_end)).rename(
        "delisted"
    )


def _dates(series):
    """Provider CSV dates may arrive as integers/floats; never interpret them as nanoseconds."""
    text = series.astype("string").str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(text, format="mixed", errors="coerce")


def build_stock_panel(
    daily: pd.DataFrame,
    adj_factor: pd.DataFrame,
    daily_basic: pd.DataFrame,
    stock_basic: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the S-schema stock panel (permanent_id, date, ret, dlret,
    delisted, market_cap, exchange_code, share_code).

    "market_cap" converts "daily_basic.total_mv" from 万元 to CNY so it is
    commensurate with balance-sheet book equity. "dlret" is left missing
    because Tushare "daily" provides no clean delisting return component; the
    flag is derived separately so downstream treatment is explicit.
    """
    if not {"ts_code", "trade_date", "total_mv"}.issubset(daily_basic.columns):
        raise ValueError("daily_basic missing required columns: ts_code, trade_date, total_mv")
    returns = total_return_from_adj(daily, adj_factor)
    panel = returns.merge(
        daily_basic[["ts_code", "trade_date", "total_mv"]],
        on=["ts_code", "trade_date"],
        how="left",
    )
    panel["delisted"] = _delisted_flags(panel, stock_basic)
    boards = panel["ts_code"].map(board_of)
    codes = boards.map(BOARD_EXCHANGE_CODE).astype("Int64")
    shares = boards.map(BOARD_SHARE_CODE).astype("Int64")
    panel = panel.assign(
        permanent_id=panel["ts_code"].astype(str),
        date=pd.to_datetime(panel["trade_date"], format="%Y%m%d", errors="raise"),
        exchange_code=codes,
        share_code=shares,
        market_cap=pd.to_numeric(panel["total_mv"], errors="raise") * 10000,
        dlret=np.nan,
    )
    panel = panel[panel["share_code"].notna()].copy()
    panel = panel.sort_values(["permanent_id", "date"]).reset_index(drop=True)
    columns = [
        "permanent_id",
        "date",
        "ret",
        "dlret",
        "delisted",
        "market_cap",
        "exchange_code",
        "share_code",
    ]
    return panel[columns]


def build_classifications(
    stock_basic: pd.DataFrame,
    *,
    industry_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build classification events from "stock_basic.industry".

    Tushare exposes the current industry only, so this is NOT point-in-time: the
    latest label is applied from "list_date" and retroactively. A proper
    section-17 transfer requires historical 申万 classification supplied through
    "industry_map" (a mapping from permanent_id to industry) or an external
    point-in-time file; the resulting manifest records which path was used.
    """
    if not {"ts_code", "list_date", "delist_date", "industry"}.issubset(stock_basic.columns):
        raise ValueError("stock_basic missing required columns")
    events = stock_basic[["ts_code", "list_date", "delist_date", "industry"]].copy()
    events = events[events["ts_code"].map(board_of).notna()].copy()
    events["permanent_id"] = events["ts_code"].astype(str)
    if industry_map is not None:
        events["industry"] = events["permanent_id"].map(industry_map)
    events["valid_from"] = _dates(events["list_date"])
    events["valid_to"] = _dates(events["delist_date"])
    events["published_at"] = events["valid_from"]
    events = events.dropna(subset=["industry", "valid_from"])
    events = events[
        ["permanent_id", "valid_from", "valid_to", "published_at", "industry"]
    ].reset_index(drop=True)
    return events


def build_disclosures(
    balance_sheet: pd.DataFrame,
    *,
    book_equity_column: str = "total_hldr_eqy_exc_min_int",
    published_column: str = "f_ann_date",
) -> pd.DataFrame:
    """Build disclosure events from a Tushare "balancesheet" export.

    Publication date must be the actual disclosure date ("f_ann_date"), never
    the fiscal period end. If the preferred publication column is absent or all
    missing, "ann_date" is used as a documented fallback.
    """
    required = {"ts_code", "end_date", book_equity_column}
    if not required.issubset(balance_sheet.columns):
        raise ValueError(
            f"balancesheet missing required columns: {sorted(required - set(balance_sheet.columns))}"
        )
    events = balance_sheet[["ts_code", "end_date", book_equity_column]].copy()
    events["permanent_id"] = events["ts_code"].astype(str)
    events = events[events["permanent_id"].map(board_of).notna()].copy()
    events["fiscal_period_end"] = _dates(events["end_date"])
    if published_column in balance_sheet.columns:
        published = _dates(balance_sheet[published_column])
    else:
        published = pd.Series(pd.NaT, index=balance_sheet.index)
    if "ann_date" in balance_sheet.columns:
        published = published.fillna(_dates(balance_sheet["ann_date"]))
    events["published_at"] = published.reindex(events.index)
    if events["published_at"].isna().any():
        raise ValueError("Actual disclosure dates are required; no lag imputation")
    events["book_equity"] = pd.to_numeric(events[book_equity_column], errors="raise")
    events = events[
        ["permanent_id", "fiscal_period_end", "published_at", "book_equity"]
    ].reset_index(drop=True)
    return events


def apply_common_industry_map(
    classifications: pd.DataFrame,
    mapping: Mapping[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map A-share industry labels to the preregistered common menu.

    Returns (mapped classifications, unmapped audit). Every observed industry
    must resolve to "COMMON_INDUSTRIES"; an unmapped label is reported rather
    than silently dropped, so the transfer claim stays auditable.
    """
    if not mapping:
        raise ValueError("A nonempty A-share -> common industry mapping is required")
    frame = classifications.copy()
    frame["common_industry"] = frame["industry"].map(mapping)
    unknown = set(frame.loc[frame["common_industry"].isna(), "industry"].dropna().unique())
    if unknown:
        raise ValueError(f"Unmapped A-share industries: {sorted(unknown)}")
    outside = set(frame["common_industry"]) - set(COMMON_INDUSTRIES)
    if outside:
        raise ValueError(f"Mapping targets outside the common menu: {sorted(outside)}")
    frame["industry"] = frame["common_industry"]
    audit = (
        frame.groupby("industry", sort=True).agg(stocks=("permanent_id", "nunique")).reset_index()
    )
    return frame.drop(columns=["common_industry"]), audit


def _file_hash(path: Path) -> str:
    """Implement the `_file_hash` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Implement the `_read_csv` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param kwargs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return pd.read_csv(path, dtype={"ts_code": str}, **kwargs)


def build_ashare_inputs(
    daily_path: str | Path,
    adj_factor_path: str | Path,
    daily_basic_path: str | Path,
    stock_basic_path: str | Path,
    output_dir: str | Path,
    *,
    balance_sheet_path: str | Path | None = None,
    industry_map: Mapping[str, str] | None = None,
    book_equity_column: str = "total_hldr_eqy_exc_min_int",
    published_column: str = "f_ann_date",
) -> Path:
    """Read raw Tushare exports and write the three S-schema CSV inputs plus a manifest."""
    paths = {
        "daily": Path(daily_path),
        "adj_factor": Path(adj_factor_path),
        "daily_basic": Path(daily_basic_path),
        "stock_basic": Path(stock_basic_path),
    }
    if balance_sheet_path is not None:
        paths["balancesheet"] = Path(balance_sheet_path)
    missing = [key for key, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {', '.join(missing)}")
    source_hashes = {key: _file_hash(path) for key, path in paths.items()}

    daily = _read_csv(paths["daily"])
    adj_factor = _read_csv(paths["adj_factor"])
    daily_basic = _read_csv(paths["daily_basic"])
    stock_basic = _read_csv(paths["stock_basic"])

    stocks = build_stock_panel(daily, adj_factor, daily_basic, stock_basic)
    classifications = build_classifications(stock_basic, industry_map=industry_map)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stocks.to_csv(directory / "stocks.csv", index=False)
    classifications.to_csv(directory / "classifications.csv", index=False)

    manifest = {
        "schema_version": 1,
        "path": "A_share_tushare_adapter",
        "market": "China A-share",
        "units": {"ret": "decimal_simple_return", "market_cap": "CNY", "book_equity": "CNY"},
        "board_mapping": BOARD_EXCHANGE_CODE,
        "share_code_mapping": BOARD_SHARE_CODE,
        "classification": (
            "static_id_map_applied_from_list_date; NOT point-in-time"
            if industry_map is not None
            else "current_label_applied_from_list_date; NOT point-in-time"
        ),
        "delisting": "flag derived from stock_basic.list_status/delist_date; dlret left missing",
        "source_hashes": source_hashes,
        "common_industries": list(COMMON_INDUSTRIES),
    }
    if balance_sheet_path is not None:
        disclosures = build_disclosures(
            _read_csv(paths["balancesheet"]),
            book_equity_column=book_equity_column,
            published_column=published_column,
        )
        disclosures.to_csv(directory / "disclosures.csv", index=False)
        manifest["book_equity_column"] = book_equity_column
        manifest["published_column"] = published_column
    manifest_path = directory / "ashare_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest_path


def main(argv: Sequence[str] | None = None) -> None:
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", required=True)
    parser.add_argument("--adj-factor", required=True)
    parser.add_argument("--daily-basic", required=True)
    parser.add_argument("--stock-basic", required=True)
    parser.add_argument("--balancesheet", default=None)
    parser.add_argument(
        "--industry-map", default=None, help="JSON file mapping permanent_id -> industry"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    industry_map = None
    if args.industry_map:
        industry_map = json.loads(Path(args.industry_map).read_text())
    manifest = build_ashare_inputs(
        args.daily,
        args.adj_factor,
        args.daily_basic,
        args.stock_basic,
        args.output,
        balance_sheet_path=args.balancesheet,
        industry_map=industry_map,
    )
    print(json.dumps({"manifest": str(manifest)}))


if __name__ == "__main__":
    main()
