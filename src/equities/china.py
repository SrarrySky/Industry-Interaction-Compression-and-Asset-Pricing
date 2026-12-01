"""Canonical A-share construction and fixed-basis cross-market diagnostics.

The module deliberately separates four objects: raw Tushare snapshots, the
three point-in-time S tables, a China-only separated bundle, and transfer
diagnostics that keep the US scale/basis fixed.  It never stores a token.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from ..core.protocol import ensure_resume_contract
from ..core.runtime import file_hash, write_json
from ..datasets.ashare import COMMON_INDUSTRIES, _dates, board_of, build_disclosures
from ..datasets.data import compound_daily_returns
from ..models.operators import (
    NewsPath,
    Scale,
    finite_function_errors,
    learn_directions,
    retention_loss,
    unvec,
)

# Frozen, exhaustive mapping for the current Shenwan level-1 menu returned by
# index_member_all.  It is an economic aggregation decision, not an estimated
# mapping.  Unknown future labels fail loudly and require a new protocol.
SW_L1_TO_FF12 = {
    "农林牧渔": "NoDur",
    "食品饮料": "NoDur",
    "纺织服饰": "NoDur",
    "轻工制造": "NoDur",
    "美容护理": "NoDur",
    "家用电器": "Durbl",
    "汽车": "Durbl",
    "钢铁": "Manuf",
    "有色金属": "Manuf",
    "机械设备": "Manuf",
    "国防军工": "Manuf",
    "建筑材料": "Manuf",
    "建筑装饰": "Manuf",
    "交通运输": "Manuf",
    "煤炭": "Enrgy",
    "石油石化": "Enrgy",
    "基础化工": "Chems",
    "电子": "BusEq",
    "计算机": "BusEq",
    "电力设备": "BusEq",
    "传媒": "Telcm",
    "通信": "Telcm",
    "公用事业": "Utils",
    "环保": "Utils",
    "商贸零售": "Shops",
    "社会服务": "Shops",
    "医药生物": "Hlth",
    "银行": "Money",
    "非银金融": "Money",
    "房地产": "Money",
    "综合": "Other",
}

# Institutional lower bound.  Individual specifications may impose a later
# pre-declared BSE inclusion date when provider coverage is incomplete.
BSE_OPEN_DATE = pd.Timestamp("2021-11-15")


def preflight_china_storage(config: dict) -> dict:
    """Check free space on every configured China data/artifact volume.

    Requirements are additive when multiple stages share one drive because raw,
    canonical and separated snapshots coexist.  The figures are conservative
    operational reserves, not predictions of exact provider row counts.
    """
    cfg = config["china"]
    reservations = {
        "raw": 15,
        "canonical": 35,
        "separated": 12,
        "validation_output": 5,
        "transfer_output": 5,
    }
    volumes: dict[str, dict] = {}
    for key, required in reservations.items():
        path = Path(cfg[key]).expanduser().resolve()
        anchor = path.anchor
        if not anchor or not Path(anchor).exists():
            raise FileNotFoundError(f"Configured volume is unavailable for china.{key}: {path}")
        record = volumes.setdefault(
            anchor.upper(), {"volume": anchor, "required_gib": 0, "paths": []}
        )
        record["required_gib"] += required
        record["paths"].append({"key": key, "path": str(path), "reserve_gib": required})
    for record in volumes.values():
        record["free_gib"] = round(shutil.disk_usage(record["volume"]).free / 2**30, 1)
        record["passed"] = record["free_gib"] >= record["required_gib"]
    failed = [record for record in volumes.values() if not record["passed"]]
    if failed:
        detail = "; ".join(
            f"{record['volume']} free={record['free_gib']} GiB, required={record['required_gib']} GiB"
            for record in failed
        )
        raise RuntimeError(f"China storage preflight failed: {detail}")
    return {"status": "passed", "volumes": list(volumes.values())}


def build_historical_classifications(
    history: pd.DataFrame,
    *,
    mapping: dict[str, str] | None = None,
    boards: tuple[str, ...] = ("main", "chinext", "star", "bse"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn Tushare historical SW membership intervals into canonical events.

    Tushare's out_date is treated as an inclusive membership date and converted
    to the canonical right-open valid_to.  in_date is the only available
    information-date proxy; this is recorded and is not called a release vintage.
    """
    required = {"ts_code", "l1_name", "in_date", "out_date"}
    if not required.issubset(history.columns):
        raise ValueError(f"index_member_all missing fields: {sorted(required - set(history))}")
    mapping = mapping or SW_L1_TO_FF12
    frame = history[list(required)].copy()
    frame = frame.loc[frame["ts_code"].map(board_of).isin(boards)]
    frame["valid_from"] = _dates(frame["in_date"])
    out = _dates(frame["out_date"])
    frame["valid_to"] = out + pd.Timedelta(days=1)
    frame["published_at"] = frame["valid_from"]
    frame["permanent_id"] = frame["ts_code"].astype(str)
    frame["industry"] = frame["l1_name"].map(mapping)
    invalid_dates = frame["valid_from"].isna()
    unknown = sorted(frame.loc[frame["industry"].isna(), "l1_name"].dropna().unique())
    if invalid_dates.any():
        raise ValueError(f"Historical industry rows missing in_date: {int(invalid_dates.sum())}")
    if unknown:
        raise ValueError(f"Unmapped Shenwan level-1 industries: {unknown}")
    outside = set(frame["industry"]) - set(COMMON_INDUSTRIES)
    if outside:
        raise ValueError(f"Industry targets outside frozen FF12 menu: {sorted(outside)}")
    result = frame[
        ["permanent_id", "valid_from", "valid_to", "published_at", "industry"]
    ].drop_duplicates()
    result = result.sort_values(["permanent_id", "valid_from", "valid_to"]).reset_index(drop=True)
    overlap = result.assign(
        _previous_from=result.groupby("permanent_id")["valid_from"].shift(),
        _previous_to=result.groupby("permanent_id")["valid_to"].shift(),
    )
    bad = overlap["_previous_from"].notna() & (
        overlap["_previous_to"].isna() | overlap["valid_from"].lt(overlap["_previous_to"])
    )
    if bad.any():
        raise ValueError("Overlapping Shenwan membership intervals remain after de-duplication")
    audit = (
        frame.groupby(["l1_name", "industry"], dropna=False)
        .agg(rows=("permanent_id", "size"), stocks=("permanent_id", "nunique"))
        .reset_index()
        .sort_values(["industry", "l1_name"])
    )
    return result, audit


def _duckdb_path(path: Path) -> str:
    """Implement the `_duckdb_path` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return path.resolve().as_posix().replace("'", "''")


def build_china_inputs(config: dict) -> Path:
    """Build sorted canonical S inputs from the full Tushare download.

    DuckDB performs the three large CSV joins, lagged adjusted-price return and
    external sort on disk.  Python only materializes the small security,
    classification and disclosure tables.
    """
    try:
        import duckdb
    except ImportError as error:
        raise RuntimeError('Install the China extra first: pip install -e ".[tushare]"') from error

    cfg = config["china"]
    raw, output = Path(cfg["raw"]), Path(cfg["canonical"])
    sources = {
        name: raw / f"{name}.csv"
        for name in (
            "daily",
            "adj_factor",
            "daily_basic",
            "stock_basic",
            "trade_cal",
            "balancesheet",
            "index_member_all",
            "shibor",
        )
    }
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing China raw files: {', '.join(missing)}")
    suspension_path = raw / "suspend_d.csv"
    if cfg.get("require_verified_suspensions", True) and not suspension_path.is_file():
        raise FileNotFoundError(
            "Download suspend_d.csv before the primary China build; unknown gaps cannot be zeroed"
        )
    if suspension_path.is_file():
        sources["suspend_d"] = suspension_path
    if output.exists():
        existing = list(output.iterdir())
        recoverable = (
            len(existing) == 1
            and existing[0].name == "duckdb_tmp"
            and not any(existing[0].iterdir())
        )
        if existing and not recoverable:
            raise FileExistsError(f"Canonical China output must be fresh: {output}")
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "duckdb_tmp"
    temp.mkdir(exist_ok=True)

    stock = pd.read_csv(sources["stock_basic"], dtype=str)
    stock = stock.loc[stock["ts_code"].map(board_of).isin(cfg["boards"])].copy()
    stock["exchange_code"] = stock["ts_code"].map(
        lambda value: {"main": 1, "chinext": 2, "star": 2, "bse": 3}[board_of(value)]
    )
    stock["share_code"] = 10
    effective_list_date = _dates(stock["list_date"])
    bse = stock["ts_code"].map(board_of).eq("bse")
    bse_start = pd.Timestamp(cfg.get("bse_start", BSE_OPEN_DATE))
    if bse_start < BSE_OPEN_DATE:
        raise ValueError(f"china.bse_start cannot precede BSE opening: {BSE_OPEN_DATE.date()}")
    effective_list_date.loc[bse] = effective_list_date.loc[bse].clip(lower=bse_start)
    stock["list_date_clean"] = effective_list_date.dt.strftime("%Y-%m-%d")
    stock["delist_date_clean"] = _dates(stock["delist_date"]).dt.strftime("%Y-%m-%d")
    selected = stock[
        [
            "ts_code",
            "list_status",
            "list_date_clean",
            "delist_date_clean",
            "exchange_code",
            "share_code",
        ]
    ]
    if selected["ts_code"].duplicated().any():
        raise ValueError("stock_basic contains duplicate ts_code after status consolidation")

    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit='{int(cfg.get('conversion_memory_mb', 8192))}MB'")
        con.execute(f"SET temp_directory='{_duckdb_path(temp)}'")
        con.register("selected", selected)
        suspension = pd.DataFrame(columns=["ts_code", "date", "suspension_verified"])
        if suspension_path.is_file():
            susp = pd.read_csv(suspension_path, dtype=str)
            required = {"ts_code", "trade_date", "suspend_type", "suspend_timing"}
            if not required.issubset(susp):
                raise ValueError("suspend_d schema differs from the frozen provider contract")
            susp = susp[susp.suspend_type.eq("S") & susp.suspend_timing.fillna("").eq("")]
            suspension = pd.DataFrame(
                dict(ts_code=susp.ts_code, date=_dates(susp.trade_date), suspension_verified=True)
            ).drop_duplicates()
        if not len(suspension):
            suspension = pd.DataFrame(
                {
                    "ts_code": pd.Series(dtype=str),
                    "date": pd.Series(dtype="datetime64[ns]"),
                    "suspension_verified": pd.Series(dtype=bool),
                }
            )
        con.register("suspension", suspension)
        calendar = pd.read_csv(sources["trade_cal"], dtype=str)
        calendar = calendar.loc[calendar["is_open"].eq("1"), ["cal_date"]].copy()
        calendar["date"] = _dates(calendar["cal_date"])
        calendar = calendar.loc[
            calendar["date"].between(
                pd.Timestamp(cfg.get("download_start", cfg["start"])), pd.Timestamp(cfg["end"])
            )
        ][["date"]].drop_duplicates()
        if calendar.empty:
            raise ValueError("Tushare trade calendar has no open dates in the configured sample")
        con.register("calendar", calendar)
        daily = _duckdb_path(sources["daily"])
        adj = _duckdb_path(sources["adj_factor"])
        basic = _duckdb_path(sources["daily_basic"])
        scans = {
            "daily": f"read_csv_auto('{daily}', header=true, all_varchar=true)",
            "adj": f"read_csv_auto('{adj}', header=true, all_varchar=true)",
            "basic": f"read_csv_auto('{basic}', header=true, all_varchar=true)",
        }
        for name, scan in scans.items():
            duplicate = con.execute(
                f"SELECT count(*)-count(DISTINCT ts_code || '|' || trade_date) FROM {scan}"
            ).fetchone()[0]
            if duplicate:
                raise ValueError(f"{name} contains {duplicate} duplicate security-date rows")
        analysis_start = pd.Timestamp(cfg["start"]).strftime("%Y-%m-%d")
        sample_end = pd.Timestamp(cfg["end"]).strftime("%Y-%m-%d")
        coverage = con.execute(
            f"""
            WITH eligible AS (
              SELECT d.ts_code, strptime(d.trade_date, '%Y%m%d')::DATE AS date,
                     s.exchange_code,
                     try_cast(d.close AS DOUBLE) IS NULL AS missing_close,
                     try_cast(a.adj_factor AS DOUBLE) IS NULL AS missing_adj_factor,
                     try_cast(b.total_mv AS DOUBLE) IS NULL AS missing_daily_basic
              FROM {scans["daily"]} d
              JOIN selected s USING(ts_code)
              LEFT JOIN {scans["adj"]} a USING(ts_code, trade_date)
              LEFT JOIN {scans["basic"]} b USING(ts_code, trade_date)
              WHERE strptime(d.trade_date, '%Y%m%d')::DATE
                    >= try_cast(s.list_date_clean AS DATE)
                AND strptime(d.trade_date, '%Y%m%d')::DATE
                    <= coalesce(try_cast(s.delist_date_clean AS DATE), DATE '{sample_end}')
            )
            SELECT count(*) AS eligible_daily_keys,
                   count(*) FILTER (WHERE missing_close) AS missing_close,
                   count(*) FILTER (WHERE missing_adj_factor) AS missing_adj_factor,
                   count(*) FILTER (WHERE missing_daily_basic) AS missing_daily_basic,
                   count(*) FILTER (
                     WHERE date >= DATE '{analysis_start}' AND missing_close
                   ) AS analysis_missing_close,
                   count(*) FILTER (
                     WHERE date >= DATE '{analysis_start}' AND missing_adj_factor
                   ) AS analysis_missing_adj_factor,
                   count(*) FILTER (
                     WHERE date >= DATE '{analysis_start}' AND missing_daily_basic
                   ) AS analysis_missing_daily_basic
            FROM eligible
            """
        ).fetchone()
        coverage_audit = dict(
            zip(
                (
                    "eligible_daily_keys",
                    "missing_close",
                    "missing_adj_factor",
                    "missing_daily_basic",
                    "analysis_missing_close",
                    "analysis_missing_adj_factor",
                    "analysis_missing_daily_basic",
                ),
                map(int, coverage),
            )
        )
        if (
            coverage_audit["analysis_missing_close"]
            or coverage_audit["analysis_missing_adj_factor"]
            or coverage_audit["analysis_missing_daily_basic"]
        ):
            raise ValueError(
                f"Unexpected daily-table key gaps in the analysis sample: {coverage_audit}"
            )
        output_rows = con.execute(
            f"""
            SELECT count(*) FROM selected s CROSS JOIN calendar c
            WHERE c.date >= try_cast(s.list_date_clean AS DATE)
              AND c.date <= least(coalesce(try_cast(s.delist_date_clean AS DATE),
                                           DATE '{sample_end}'), DATE '{sample_end}')
            """
        ).fetchone()[0]
        destination = _duckdb_path(output / "stocks.csv")
        query = f"""
        COPY (
          WITH grid AS (
            SELECT s.*, c.date
            FROM selected s CROSS JOIN calendar c
            WHERE c.date >= try_cast(s.list_date_clean AS DATE)
              AND c.date <= least(coalesce(try_cast(s.delist_date_clean AS DATE),
                                           DATE '{sample_end}'), DATE '{sample_end}')
          ), joined AS (
            SELECT g.ts_code, g.date,
                   cast(d.close AS DOUBLE) * cast(a.adj_factor AS DOUBLE) AS adj_close,
                   cast(b.total_mv AS DOUBLE) * 10000.0 AS observed_market_cap,
                   g.list_status, try_cast(g.delist_date_clean AS DATE) AS delist_date,
                   cast(g.exchange_code AS INTEGER) AS exchange_code,
                   cast(g.share_code AS INTEGER) AS share_code,
                   coalesce(s.suspension_verified, false) AS suspension_verified
            FROM grid g
            LEFT JOIN suspension s ON s.ts_code=g.ts_code AND s.date=g.date
            LEFT JOIN {scans["daily"]} d
              ON d.ts_code=g.ts_code AND strptime(d.trade_date, '%Y%m%d')::DATE=g.date
            LEFT JOIN {scans["adj"]} a
              ON a.ts_code=g.ts_code AND a.trade_date=d.trade_date
            LEFT JOIN {scans["basic"]} b
              ON b.ts_code=g.ts_code AND b.trade_date=d.trade_date
          ), calculated AS (
            SELECT *,
              adj_close / last_value(adj_close IGNORE NULLS) OVER (
                PARTITION BY ts_code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
              ) - 1 AS ret,
              last_value(observed_market_cap IGNORE NULLS) OVER (
                PARTITION BY ts_code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
              ) AS market_cap,
              last_value(
                CASE WHEN observed_market_cap IS NOT NULL THEN date END IGNORE NULLS
              ) OVER (
                PARTITION BY ts_code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
              ) AS market_cap_observed_date,
              row_number() OVER (PARTITION BY ts_code ORDER BY date DESC) AS reverse_row
            FROM joined
          )
          SELECT ts_code AS permanent_id, date, ret, NULL::DOUBLE AS dlret,
                 (list_status='D' AND delist_date <= DATE '{sample_end}' AND reverse_row=1) AS delisted,
                 market_cap, market_cap_observed_date, exchange_code, share_code, suspension_verified
          FROM calculated
          ORDER BY permanent_id, date
        ) TO '{destination}' (HEADER, DELIMITER ',')
        """
        con.execute(query)
    finally:
        con.close()

    history = pd.read_csv(sources["index_member_all"], dtype=str)
    classifications, industry_audit = build_historical_classifications(
        history, boards=tuple(cfg["boards"])
    )
    classifications.to_csv(output / "classifications.csv", index=False)
    industry_audit.to_csv(output / "industry_mapping_audit.csv", index=False)
    balance = pd.read_csv(sources["balancesheet"], dtype=str)
    disclosures = build_disclosures(balance)
    disclosures = disclosures.dropna(subset=["fiscal_period_end", "book_equity"])
    disclosures = disclosures.sort_values(
        ["permanent_id", "published_at", "fiscal_period_end"]
    ).drop_duplicates(["permanent_id", "fiscal_period_end", "published_at"], keep="last")
    disclosures.to_csv(output / "disclosures.csv", index=False)
    # Keep the raw CNY rate series next to the three canonical tables; the bundle
    # builder hashes it and converts the annual percent quote without look-ahead.
    shibor = pd.read_csv(sources["shibor"], dtype=str)
    shibor.to_csv(output / "shibor.csv", index=False)
    if not any(temp.iterdir()):
        temp.rmdir()

    files = {}
    known_rows = {
        "stocks": int(output_rows),
        "classifications": len(classifications),
        "industry_mapping_audit": len(industry_audit),
        "disclosures": len(disclosures),
        "shibor": len(shibor),
    }
    for path in sorted(output.glob("*.csv")):
        rows = known_rows[path.stem]
        files[path.stem] = {
            "filename": path.name,
            "rows": rows,
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
    manifest = {
        "schema_version": 1,
        "path": "A_share_Tushare_point_in_time_S_inputs",
        "market": "China A-share",
        "dates": {
            "raw_start": cfg.get("download_start", cfg["start"]),
            "analysis_start": cfg["start"],
            "end": cfg["end"],
        },
        "units": {"ret": "decimal simple total return", "market_cap": "CNY", "book_equity": "CNY"},
        "classification": "Tushare index_member_all historical SW L1; in_date publication proxy; out_date converted to right-open",
        "industry_mapping": SW_L1_TO_FF12,
        "industry_order": list(COMMON_INDUSTRIES),
        "suspensions": "only suspend_d full-day records authorize zero mark-to-market; unknown gaps remain missing",
        "raw_key_coverage": {
            **coverage_audit,
            "policy": (
                "close, adj_factor and daily_basic.total_mv must be finite for every selected "
                "analysis-period daily key; provider gaps are never interpolated"
            ),
            "selected_boards": list(cfg["boards"]),
            "bse_exchange_open": BSE_OPEN_DATE.strftime("%Y-%m-%d"),
            "bse_inclusion_start": bse_start.strftime("%Y-%m-%d"),
            "specification_role": cfg.get("specification_role", "primary"),
        },
        "delisting": "provider final-calendar-row flag; dlret unavailable and retained missing",
        "source_hashes": {name: file_hash(path) for name, path in sources.items()},
        "files": files,
    }
    path = output / "china_conversion_manifest.json"
    write_json(path, manifest)
    return path


def _risk_free_monthly(path: str | Path) -> pd.Series:
    """Implement the `_risk_free_monthly` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    from ..datasets.contracts import shibor_proxy

    table = shibor_proxy(pd.read_csv(path, dtype=str))
    rf = table.set_index("realized_month")["RF"]
    rf.attrs["quote_audit"] = (
        table.drop(columns="quote_month").astype(str).to_dict(orient="records")
    )
    return rf


def china_benchmarks(
    donor_market_daily: pd.Series,
    donor_bm: pd.DataFrame,
    donor_mom: pd.DataFrame,
    risk_free_path: str | Path,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Construct CNY MKT/SMB/HML/MOM plus lagged 1m-SHIBOR RF proxies."""
    market = compound_daily_returns(donor_market_daily.to_frame("market"))["market"]
    rf = _risk_free_monthly(risk_free_path)
    bm = donor_bm.copy()
    mom = donor_mom.copy()
    # Factor sorts are donor-only 2x3 menus, distinct from the 5x5 B/M and
    # 1x10 MOM asset menus used for pricing.  Keeping these interfaces separate
    # avoids defining benchmark availability by sparse extreme test cells.
    required_bm = {f"S{s}C{c}" for s in range(1, 3) for c in range(1, 4)}
    required_mom = {f"S{s}C{c}" for s in range(1, 3) for c in range(1, 4)}
    if not required_bm.issubset(bm.columns) or not required_mom.issubset(mom.columns):
        raise ValueError("China factor proxies require donor 2x3 B/M and 2x3 MOM menus")
    # A factor leg must keep its registered composition.  Re-averaging over a
    # changing subset of cells would turn a coverage failure into an unrecorded
    # time-varying factor definition.
    small = bm[["S1C1", "S1C2", "S1C3"]].mean(axis=1, skipna=False)
    big = bm[["S2C1", "S2C2", "S2C3"]].mean(axis=1, skipna=False)
    low = bm[["S1C1", "S2C1"]].mean(axis=1, skipna=False)
    high = bm[["S1C3", "S2C3"]].mean(axis=1, skipna=False)
    factor = pd.DataFrame(
        {
            "Mkt-RF": market - rf,
            "SMB": small - big,
            "HML": high - low,
            "MOM": mom[["S1C3", "S2C3"]].mean(axis=1, skipna=False)
            - mom[["S1C1", "S2C1"]].mean(axis=1, skipna=False),
            "RF": rf,
        }
    ).loc[pd.Period(start, "M") : pd.Period(end, "M")]
    entirely_missing = factor.columns[factor.notna().sum().eq(0)].tolist()
    if entirely_missing:
        raise ValueError(f"China benchmark factors have no usable observations: {entirely_missing}")
    missing_months = {
        str(column): [str(month) for month in factor.index[factor[column].isna()]]
        for column in factor.columns
        if factor[column].isna().any()
    }
    factor.attrs.update(
        market="China A-share donor securities",
        rf="prior-month final 1m SHIBOR annual-percent quote converted to monthly simple return",
        factor_method="donor-only independent 2x3 size/BM and size/MOM proxies",
        missing_policy=(
            "preserve NaN when a fixed factor leg or donor market fails registered coverage; "
            "never fill zero or average over a changing subset"
        ),
        missing_months=missing_months,
    )
    return factor


def cross_market_transfer(
    us_results: str | Path,
    china_results: str | Path,
    china_bundle: str | Path,
    output: str | Path,
    *,
    candidates: list[int],
    validation_start: str,
    validation_end: str,
    horizon: int = 22,
    discount: float = 1.0,
    us_route: str | None = None,
) -> Path:
    """Apply the fixed US scale/basis to China news without relearning it."""
    from .stock_project import load_separated_bundle

    us_path = Path(us_results) / "operator_path.npz"
    cn_path = Path(china_results) / "operator_path.npz"
    if not us_path.is_file() or not cn_path.is_file():
        raise FileNotFoundError("Both completed operator_path.npz files are required")
    destination = Path(output)
    ensure_resume_contract(
        destination,
        seed=None,
        data_inputs={
            "us_input_manifest": file_hash(Path(us_results) / "input_manifest.json"),
            "china_bundle_manifest": file_hash(Path(china_bundle) / "manifest.json"),
        },
    )
    if (destination / "transfer_curve.csv").is_file() and (
        destination / "transfer_manifest.json"
    ).is_file():
        return destination / "transfer_curve.csv"
    us, cn = np.load(us_path), np.load(cn_path)
    us_summary_path = Path(us_results) / "summary.json"
    if not us_summary_path.is_file():
        raise FileNotFoundError("Completed US Validation summary.json is required")
    us_summary = json.loads(us_summary_path.read_text())
    if us_summary.get("test_months_accessed") != 0:
        raise ValueError("US transfer source must be a Test-free Validation result")
    selected_k = us_summary.get("selected_k")
    fallback_k = us_summary.get("fallback_k")
    decision_k = selected_k if selected_k is not None else fallback_k
    decision_role = "selected" if selected_k is not None else "diagnostic_fallback"
    if decision_k is None:
        decision_role = "none"
    bundle = load_separated_bundle(china_bundle)
    us_manifest = json.loads((Path(us_results) / "input_manifest.json").read_text())
    us_menu = us_manifest.get("separation", {}).get("industry_menu")
    if us_menu is None:
        us_menu = us_manifest.get("canonical_files", {}).get("industry_daily", {}).get("columns")
    if us_menu is None:
        us_menu = us_manifest.get("sources", {}).get("industry_daily", {}).get("columns")
    if us_menu != list(COMMON_INDUSTRIES):
        raise ValueError("US result does not declare the frozen FF12 industry order")
    if list(bundle.industry_daily.columns) != list(COMMON_INDUSTRIES):
        raise ValueError("China bundle industry order differs from frozen FF12 order")
    if us["basis"].shape[0] != cn["news"].shape[1]:
        raise ValueError("US and China operator coordinate dimensions differ")
    max_k = min(us["basis"].shape[1], cn["basis"].shape[1])
    if any(k < 1 or k > max_k for k in candidates):
        raise ValueError(f"Transfer candidates must lie in 1..{max_k}")
    idx = pd.PeriodIndex(cn["months"].astype(str), freq="M")
    train_end = json.loads((Path(china_results) / "configuration.json").read_text())["splits"][
        "train_end"
    ]
    train = idx <= pd.Period(train_end, "M")
    validation = (idx >= pd.Period(validation_start, "M")) & (idx <= pd.Period(validation_end, "M"))
    if validation.sum() < 24:
        raise ValueError("China transfer validation needs at least 24 effective months")
    us_scale = Scale(us["omega"], us["omega_sqrt"], us["omega_invsqrt"])
    sensitivities = cn["gradients"] @ us_scale.sqrt
    local_common = learn_directions(cn["gradients"][train], us_scale, max_k).basis
    news_path = NewsPath(
        idx,
        cn["news"] + cn["predictions"],
        cn["predictions"],
        cn["news"],
        cn["delta"],
        np.array([unvec(value, len(bundle.industry_daily.columns)) for value in cn["predictions"]]),
        cn["states"][:-1],
    )
    weights = bundle.aggregation_weights_monthly.reindex(idx - 1).to_numpy()
    if not np.isfinite(weights).all():
        raise ValueError("China transfer weights are incomplete")
    curve_path = destination / "transfer_curve.csv"
    rows = pd.read_csv(curve_path).to_dict("records") if curve_path.is_file() else []
    completed_k = {int(row["k"]) for row in rows if "k" in row}
    for k in candidates:
        if k in completed_k:
            continue
        basis = us["basis"][:, :k]
        finite = finite_function_errors(news_path, us_scale, basis, weights, horizon, discount)
        f = finite.iloc[np.flatnonzero(validation)]
        denominator = float(np.sum(f["full"].to_numpy() ** 2))
        rows.append(
            {
                "k": k,
                "us_fixed_sensitivity_loss": retention_loss(sensitivities[validation], basis),
                "us_fixed_functional_relative_rms": (
                    float(np.sqrt(np.sum((f["full"] - f["retained"]) ** 2) / denominator))
                    if denominator > 1e-24
                    else np.nan
                ),
                "china_train_common_metric_sensitivity_loss": retention_loss(
                    sensitivities[validation], local_common[:, :k]
                ),
                "us_china_common_metric_max_angle_degrees": float(
                    np.rad2deg(subspace_angles(basis, local_common[:, :k])).max()
                ),
                "is_us_decision_k": k == decision_k,
                "us_decision_role": decision_role if k == decision_k else "candidate_curve",
            }
        )
        pd.DataFrame(rows).sort_values("k").to_csv(curve_path, index=False)
    pd.DataFrame(rows).sort_values("k").to_csv(curve_path, index=False)
    route_label = us_route or "unspecified"
    if selected_k is not None:
        interpretation = (
            "US Validation selected a provisional passing dimension; China remains an "
            "exploratory external-Validation transfer diagnostic"
        )
    else:
        interpretation = (
            "US Validation selected no passing dimension; the recorded fallback is diagnostic "
            "only and cannot establish sufficient compression or confirmatory transfer"
        )
    manifest = {
        "schema_version": 1,
        "protocol": "legacy_mixed_coordinates",
        "claim_scope": (
            "exploratory fixed-US-basis China diagnostic with local states and weights; "
            "not a common-coordinate transfer and not confirmatory evidence"
        ),
        "us_route": route_label,
        "us_results": str(Path(us_results)),
        "china_results": str(Path(china_results)),
        "china_bundle": str(Path(china_bundle)),
        "candidates": candidates,
        "validation": [validation_start, validation_end],
        "fixed_objects": [
            "US coefficient coordinates",
            "US omega",
            "US basis",
            "FF12 order",
            "horizon",
            "discount",
        ],
        "local_comparator": "China Train gradients relearned only under the fixed US metric",
        "us_validation_decision": {
            "selected_k": selected_k,
            "fallback_k": fallback_k,
            "downstream_k": us_summary.get("downstream_k"),
            "decision_k": decision_k,
            "decision_role": decision_role,
            "h1_status": us_summary.get("h1_status"),
            "dimension_decision": us_summary.get("dimension_decision"),
            "test_months_accessed": us_summary.get("test_months_accessed"),
        },
        "evidence_interpretation": interpretation,
        "data_provenance_sha256": {
            "us_input_manifest": file_hash(Path(us_results) / "input_manifest.json"),
            "china_bundle_manifest": file_hash(Path(china_bundle) / "manifest.json"),
        },
    }
    write_json(destination / "transfer_manifest.json", manifest)
    return destination / "transfer_curve.csv"
