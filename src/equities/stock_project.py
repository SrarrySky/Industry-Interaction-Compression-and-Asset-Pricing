"""Build canonical separated-assets inputs from an authorized historical panel.

CSV input is streamed in complete, contiguous security-history blocks. Date-role-
industry sufficient statistics are reduced between blocks; dense stock covariance
paths are never created. The bounded monthly characteristic panel is retained for
cross-sectional sorting and announcements. No licensed history is distributed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.data import (
    PublicDataBundle,
    compound_daily_returns,
    download_public_bundle,
    load_public_bundle,
    save_public_bundle,
)
from .stocks import (
    aggregate_monthly_stocks,
    asof_disclosures,
    assign_groups,
    build_characteristic_portfolios,
    prepare_stock_panel,
)

FRENCH_12 = (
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


@dataclass(frozen=True)
class SeparatedDataBundle(PublicDataBundle):
    """Structured record or service object for the SeparatedDataBundle stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    donor_monthly: pd.DataFrame | None = None
    aggregation_weights_monthly: pd.DataFrame | None = None
    donor_market_daily: pd.Series | None = None
    test_industry_monthly: pd.DataFrame | None = None
    separation_manifest: dict | None = None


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


def _atomic_csv(frame: pd.DataFrame | pd.Series, path: Path) -> None:
    """Implement the `_atomic_csv` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = frame.copy()
    serial.index = serial.index.astype(str)
    serial.index.name = "date"
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        serial.to_csv(temporary, float_format="%.12g", na_rep="")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_memory(value: pd.DataFrame, maximum_bytes: int, label: str) -> int:
    """Implement the `_check_memory` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :param maximum_bytes: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    size = int(value.memory_usage(index=True, deep=True).sum())
    if size > maximum_bytes:
        raise MemoryError(f"{label} exceeds its registered memory budget ({size / 2**20:.1f} MiB)")
    return size


def _table(path: Path, maximum_bytes: int) -> pd.DataFrame:
    # Metadata tables are bounded before materializing; CSV object overhead is
    # checked again immediately afterwards. No environment or credentials read.
    """Implement the `_table` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param maximum_bytes: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if path.stat().st_size > maximum_bytes / 6:
        raise MemoryError(
            "Metadata table too large for the registered working memory; partition upstream"
        )
    if path.suffix.lower() == ".csv":
        result = pd.read_csv(path, dtype={"permanent_id": str})
    elif path.suffix.lower() in (".parquet", ".pq"):
        result = pd.read_parquet(path)
    else:
        raise ValueError("Input files must be CSV or parquet")
    _check_memory(result, maximum_bytes, "Metadata table")
    return result


def _security_blocks(path: Path, chunk_rows: int, maximum_bytes: int) -> Iterator[pd.DataFrame]:
    """Stream contiguous IDs, carrying the trailing ID across physical chunks.

    ID order may be numeric or lexical. Repeated, noncontiguous history blocks
    fail; arbitrary time-chunked files are not silently interpreted as full history.
    """
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    if path.suffix.lower() == ".csv":
        batches = pd.read_csv(path, dtype={"permanent_id": str}, chunksize=chunk_rows)
    elif path.suffix.lower() in (".parquet", ".pq"):
        try:
            import pyarrow.parquet as pq
        except ImportError as error:
            raise RuntimeError("Parquet stock streaming requires optional pyarrow") from error
        parquet = pq.ParquetFile(path)
        batches = (batch.to_pandas() for batch in parquet.iter_batches(batch_size=chunk_rows))
    else:
        raise ValueError("Stock file must be CSV or parquet")
    pending = None
    seen: set[str] = set()
    for batch in batches:
        if "permanent_id" not in batch or batch["permanent_id"].isna().any():
            raise ValueError("Stock input requires nonmissing immutable permanent_id strings")
        block = pd.concat([pending, batch], ignore_index=True) if pending is not None else batch
        _check_memory(block, maximum_bytes, "Security chunk")
        if block.empty:
            continue
        identifiers = block["permanent_id"]
        if not identifiers.map(lambda value: isinstance(value, str)).all():
            raise ValueError(
                "Parquet permanent_id must be stored as string, not rounded numeric data"
            )
        runs = identifiers.loc[identifiers.ne(identifiers.shift())].tolist()
        if len(runs) != len(set(runs)):
            raise ValueError(
                "Stock file has noncontiguous security histories; sort by permanent_id/date upstream"
            )
        final_id = identifiers.iloc[-1]
        boundary = (
            int(np.flatnonzero(identifiers.ne(final_id).to_numpy())[-1] + 1) if len(runs) > 1 else 0
        )
        ready = block.iloc[:boundary].copy()
        pending = block.iloc[boundary:].copy()
        if len(pending) > 2 * chunk_rows:
            raise MemoryError(
                "One security history exceeds the chunk carry limit; increase chunk_rows within memory budget"
            )
        if len(ready):
            current = set(ready["permanent_id"].unique())
            if current.intersection(seen):
                raise ValueError(
                    "Repeated noncontiguous security history; sort by permanent_id/date upstream"
                )
            seen.update(current)
            yield ready
    if pending is not None and len(pending):
        if set(pending["permanent_id"].unique()).intersection(seen):
            raise ValueError("Repeated security history at input end")
        yield pending


def _industry_statistics(prepared: pd.DataFrame, industries: Sequence[str]) -> pd.DataFrame:
    """Implement the `_industry_statistics` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param prepared: Input argument used by this operation.
    :param industries: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    active = prepared.loc[
        prepared["eligible"]
        & prepared["industry"].isin(industries)
        & prepared["lagged_market_cap"].notna()
        & (prepared["lagged_market_cap"] > 0)
    ].copy()
    keys = ["date", "group", "industry"]
    if active.empty:
        return pd.DataFrame(
            columns=["cap", "observed_cap", "weighted_return", "stocks", "observed_stocks"]
        )
    observed = active["total_return"].notna()
    active["cap"] = active["lagged_market_cap"]
    active["observed_cap"] = active["cap"].where(observed, 0)
    active["weighted_return"] = (active["cap"] * active["total_return"]).fillna(0)
    active["stocks"] = 1
    active["observed_stocks"] = observed.astype(int)
    return active.groupby(keys, sort=True)[
        ["cap", "observed_cap", "weighted_return", "stocks", "observed_stocks"]
    ].sum()


def _final_industries(
    statistics: pd.DataFrame,
    dates: pd.DatetimeIndex,
    industries: Sequence[str],
    minimum_stocks: int,
    minimum_cap_coverage: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Implement the `_final_industries` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param statistics: Input argument used by this operation.
    :param dates: Input argument used by this operation.
    :param industries: Input argument used by this operation.
    :param minimum_stocks: Input argument used by this operation.
    :param minimum_cap_coverage: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    grid = pd.MultiIndex.from_product(
        [dates, ["donor", "test"], industries], names=["date", "group", "industry"]
    )
    audit = statistics.reindex(grid).fillna(0)
    audit["observed_cap_fraction"] = np.divide(
        audit["observed_cap"],
        audit["cap"],
        out=np.zeros(len(audit)),
        where=audit["cap"].to_numpy() > 0,
    )
    audit["coverage_pass"] = (audit["observed_stocks"] >= minimum_stocks) & (
        audit["observed_cap_fraction"] >= minimum_cap_coverage
    )
    audit["return"] = (audit["weighted_return"] / audit["observed_cap"]).where(
        audit["coverage_pass"]
    )
    daily = audit["return"].unstack(["group", "industry"])
    for role in ("donor", "test"):
        bad = daily[role].isna().any(axis=1)
        daily.loc[bad, role] = np.nan
    market_stats = statistics.xs("donor", level="group").groupby("date").sum().reindex(dates)
    market_coverage = market_stats["observed_cap"] / market_stats["cap"]
    market = (market_stats["weighted_return"] / market_stats["observed_cap"]).where(
        market_coverage >= minimum_cap_coverage
    )
    market.name = "donor_market_return"
    return daily, audit.reset_index(), market


def _closing_weights(
    monthly: pd.DataFrame, industries: Sequence[str], minimum_stocks: int
) -> pd.DataFrame:
    """Implement the `_closing_weights` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param monthly: Input argument used by this operation.
    :param industries: Input argument used by this operation.
    :param minimum_stocks: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    active = monthly.loc[
        (monthly["group"] == "donor")
        & monthly["eligible"]
        & monthly["industry"].isin(industries)
        & (monthly["market_cap"] > 0)
    ]
    cap = (
        active.groupby(["month", "industry"])["market_cap"]
        .sum()
        .unstack("industry")
        .reindex(columns=industries)
    )
    count = (
        active.groupby(["month", "industry"]).size().unstack("industry").reindex(columns=industries)
    )
    cap = cap.where(count >= minimum_stocks)
    cap.loc[cap.isna().any(axis=1)] = np.nan
    weights = cap.div(cap.sum(axis=1, min_count=len(industries)), axis=0)
    # At information month t use exactly t-1 closing caps, not the most recent
    # observed cap across a missing calendar month.
    weights.index = weights.index + 1
    weights.index.name = "date"
    return weights


def build_separated_bundle(
    stock_path: str | Path,
    classification_path: str | Path,
    disclosure_path: str | Path,
    output_dir: str | Path,
    cache_dir: str | Path,
    *,
    salt: str,
    industries: Sequence[str] = FRENCH_12,
    start: str = "1970-01-01",
    end: str = "2024-12-31",
    swap: bool = False,
    returns_include_delisting: bool = False,
    chunk_rows: int = 250_000,
    memory_mb: int = 4096,
    minimum_industry_stocks: int = 10,
    minimum_portfolio_stocks: int = 5,
    minimum_breakpoint_stocks: int = 20,
    minimum_cap_coverage: float = 0.99,
    maximum_weight_age_days: int = 7,
    missing_delisting: str = "raise",
    market: str = "US",
    risk_free_path: str | Path | None = None,
) -> SeparatedDataBundle:
    """Build S data without learning directions, selecting assets or examining premiums.

    Source historical-universe completeness still needs the provider's audit;
    successful schema/construction checks alone do not certify that property.
    """
    if market not in {"US", "CN"}:
        raise ValueError("market must be US or CN")
    if market == "CN" and risk_free_path is None:
        raise ValueError("China construction requires a local CNY risk-free input")
    if memory_mb < 128 or not 0 < minimum_cap_coverage <= 1:
        raise ValueError("memory_mb must be at least 128; cap coverage must be in (0,1]")
    if not industries or len(set(industries)) != len(industries):
        raise ValueError("Provide the frozen unique industry menu")
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
    if start_date > end_date:
        raise ValueError("start must precede end")
    if start_date.day != 1 or end_date.date() != end_date.to_period("M").end_time.date():
        raise ValueError(
            "Canonical monthly comparisons require complete calendar-month date bounds"
        )
    if market == "US" and start_date.to_period("M") < pd.Period("1963-07", freq="M"):
        raise ValueError("External FF5 benchmark begins 1963-07; use a supported common sample")
    paths = {
        "stock": Path(stock_path),
        "classification": Path(classification_path),
        "disclosures": Path(disclosure_path),
    }
    if risk_free_path is not None:
        paths["risk_free"] = Path(risk_free_path)
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError(
            "All stock, classification and actual-date disclosure input files are required"
        )
    initial_hashes = {key: _file_hash(path) for key, path in paths.items()}
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    limit = int(memory_mb * 2**20)
    classifications = _table(paths["classification"], limit // 12)
    disclosures = _table(paths["disclosures"], limit // 12)
    for name, frame, required in [
        (
            "classification",
            classifications,
            {"permanent_id", "valid_from", "valid_to", "published_at", "industry"},
        ),
        (
            "disclosures",
            disclosures,
            {"permanent_id", "fiscal_period_end", "published_at", "book_equity"},
        ),
    ]:
        if not required.issubset(frame.columns):
            raise ValueError(
                f"{name} is missing required fields: {sorted(required.difference(frame.columns))}"
            )
    disclosures["book_equity"] = pd.to_numeric(disclosures["book_equity"], errors="raise")
    if not np.isfinite(disclosures["book_equity"].dropna()).all():
        raise ValueError("Book equity contains nonfinite values")
    statistics = None
    monthly_parts = []
    monthly_bytes = 0
    identifiers: dict[str, str] = {}
    dates: set[pd.Timestamp] = set()
    chunks = 0
    suspension_zero_rows = 0
    for raw in _security_blocks(paths["stock"], chunk_rows, limit // 12):
        chunks += 1
        unique = pd.Series(raw["permanent_id"].unique())
        roles = assign_groups(unique, salt=salt, swap=swap)
        identifiers.update(
            {
                hashlib.sha256(identifier.encode()).hexdigest(): role
                for identifier, role in zip(unique, roles)
            }
        )
        ids = set(unique)
        prepared = prepare_stock_panel(
            raw,
            classifications.loc[classifications["permanent_id"].isin(ids)],
            salt=salt,
            swap=swap,
            returns_include_delisting=returns_include_delisting,
            missing_delisting=missing_delisting,
            maximum_weight_age_days=maximum_weight_age_days,
            mark_suspension_returns_zero=market == "CN",
        )
        _check_memory(prepared, limit // 6, "Prepared security chunk")
        selected = prepared.loc[(prepared["date"] >= start_date) & (prepared["date"] <= end_date)]
        suspension_zero_rows += int(selected["suspension_marked_zero"].sum())
        dates.update(selected["date"].unique())
        stats = _industry_statistics(selected, industries)
        if len(stats):
            statistics = stats if statistics is None else statistics.add(stats, fill_value=0)
        monthly = aggregate_monthly_stocks(prepared)
        if len(monthly):
            # Twelve preceding months support first-month momentum and cap lag.
            monthly = monthly.loc[
                (monthly["month"] >= start_date.to_period("M") - 12)
                & (monthly["month"] <= end_date.to_period("M"))
            ].copy()
            monthly_bytes += _check_memory(monthly, limit // 6, "Monthly chunk")
            if monthly_bytes > limit // 8:
                raise MemoryError(
                    "Monthly sort panel exceeds registered memory reserve; partition dates upstream"
                )
            monthly_parts.append(monthly)
    if statistics is None or not monthly_parts:
        raise ValueError("No eligible historical stock observations in requested interval")
    stock_monthly = pd.concat(monthly_parts, ignore_index=True)
    del monthly_parts
    # Closing formation requires an observed close on the supplied market's last
    # trading day. Missing terminal/suspended observations are not forward-filled.
    calendar = pd.DatetimeIndex(sorted(dates), name="date")
    last_closes = pd.Series(calendar, index=calendar.to_period("M")).groupby(level=0).max()
    formation_close = stock_monthly["month"].map(last_closes)
    in_period = stock_monthly["month"] >= start_date.to_period("M")
    stock_monthly.loc[in_period & stock_monthly["date"].ne(formation_close), "eligible"] = False
    stock_monthly = asof_disclosures(stock_monthly, disclosures, value_columns=["book_equity"])
    # Register positive book equity; negative equity is ineligible for BM only,
    # and does not remove the stock from MOM/industry portfolios.
    # ``asof_disclosures`` deliberately supports arbitrary value columns and
    # therefore returns them with object dtype.  Coerce the accounting value
    # before arithmetic and leave zero-cap observations in the audit panel but
    # ineligible for book-to-market sorting.  Object scalar division by a zero
    # market cap raises ZeroDivisionError instead of producing a maskable inf.
    book_equity = pd.to_numeric(stock_monthly["book_equity"], errors="raise")
    market_cap = pd.to_numeric(stock_monthly["market_cap"], errors="raise")
    valid_bm = (
        np.isfinite(book_equity) & np.isfinite(market_cap) & (book_equity > 0) & (market_cap > 0)
    )
    stock_monthly["book_to_market"] = np.nan
    stock_monthly.loc[valid_bm, "book_to_market"] = (
        book_equity.loc[valid_bm] / market_cap.loc[valid_bm]
    )
    del disclosures
    bm = build_characteristic_portfolios(
        stock_monthly,
        characteristic="book_to_market",
        size_bins=5,
        characteristic_bins=5,
        minimum_stocks=minimum_portfolio_stocks,
        minimum_breakpoint_stocks=minimum_breakpoint_stocks,
        minimum_cap_coverage=minimum_cap_coverage,
        nyse_only=market == "US",
    )
    mom = build_characteristic_portfolios(
        stock_monthly,
        characteristic="momentum",
        size_bins=1,
        characteristic_bins=10,
        minimum_stocks=minimum_portfolio_stocks,
        minimum_breakpoint_stocks=minimum_breakpoint_stocks,
        minimum_cap_coverage=minimum_cap_coverage,
        nyse_only=market == "US",
    )
    factor_bm = factor_mom = None
    if market == "CN":
        # Benchmark factors use broader donor-only 2x3 sorts.  The registered
        # pricing asset menus above remain 5x5 B/M and 1x10 MOM.
        factor_bm = build_characteristic_portfolios(
            stock_monthly,
            characteristic="book_to_market",
            size_bins=2,
            characteristic_bins=3,
            minimum_stocks=minimum_portfolio_stocks,
            minimum_breakpoint_stocks=minimum_breakpoint_stocks,
            minimum_cap_coverage=minimum_cap_coverage,
            nyse_only=False,
        )
        factor_mom = build_characteristic_portfolios(
            stock_monthly,
            characteristic="momentum",
            size_bins=2,
            characteristic_bins=3,
            minimum_stocks=minimum_portfolio_stocks,
            minimum_breakpoint_stocks=minimum_breakpoint_stocks,
            minimum_cap_coverage=minimum_cap_coverage,
            nyse_only=False,
        )
    industry_daily, industry_audit, donor_market = _final_industries(
        statistics, calendar, industries, minimum_industry_stocks, minimum_cap_coverage
    )
    industries_monthly = {
        role: compound_daily_returns(industry_daily[role]) for role in ("donor", "test")
    }
    month_slice = slice(start_date.to_period("M"), end_date.to_period("M"))
    donor = pd.concat(
        [
            bm.returns["donor"].add_prefix("BM_"),
            mom.returns["donor"].add_prefix("MOM_"),
            industries_monthly["donor"].add_prefix("IND_"),
        ],
        axis=1,
    ).loc[month_slice]
    weights = _closing_weights(stock_monthly, industries, minimum_industry_stocks).loc[month_slice]
    if market == "CN":
        from .china import china_benchmarks

        assert factor_bm is not None and factor_mom is not None
        local_factors = china_benchmarks(
            donor_market,
            factor_bm.returns["donor"],
            factor_mom.returns["donor"],
            risk_free_path,
            start,
            end,
        )
        benchmark_missing_months = local_factors.attrs.get("missing_months", {})
        public = PublicDataBundle(
            industry_daily=industry_daily["donor"],
            factors_monthly=local_factors,
            size_bm_monthly=bm.returns["test"],
            momentum_monthly=mom.returns["test"],
            manifest={
                "schema_version": 1,
                "sources": {},
                "market": "CN",
                "benchmark_method": "donor-only monthly 2x3 size/BM and 2x3 size/MOM proxies; CNY SHIBOR 1m proxy",
                "benchmark_missing_policy": local_factors.attrs["missing_policy"],
                "benchmark_missing_months": benchmark_missing_months,
                "benchmark_missing_counts": {
                    key: len(value) for key, value in benchmark_missing_months.items()
                },
            },
        )
    else:
        public = download_public_bundle(cache_dir, start=start, end=end)
    if not donor.index.isin(public.factors_monthly.index).all():
        raise ValueError("External FF5/RF does not cover the planned stock months")
    source_audit = {
        key: {"filename": path.name, "bytes": path.stat().st_size, "sha256": _file_hash(path)}
        for key, path in paths.items()
    }
    if any(record["sha256"] != initial_hashes[key] for key, record in source_audit.items()):
        raise ValueError(
            "Input source changed during stock construction; rerun on an immutable snapshot"
        )
    identifier_digest = hashlib.sha256(json.dumps(identifiers, sort_keys=True).encode()).hexdigest()
    separation = {
        "schema_version": 1,
        "path": "S_separated_assets",
        "input_sources": source_audit,
        "source_audit": "user-supplied historical files; universe completeness and provider license not independently certified",
        "salt": salt,
        "hash_algorithm": "SHA-256 length-prefixed salt and permanent ID; digest integer modulo 2",
        "swap": swap,
        "permanent_identifier_hashes": dict(sorted(identifiers.items())),
        "permanent_identifiers_digest": identifier_digest,
        "group_security_counts": {
            role: sum(value == role for value in identifiers.values()) for role in ("donor", "test")
        },
        "industry_menu": list(industries),
        "start": start,
        "end": end,
        "thresholds": {
            "industry_stocks": minimum_industry_stocks,
            "portfolio_stocks": minimum_portfolio_stocks,
            "breakpoint_reference_stocks": minimum_breakpoint_stocks,
            "cap_coverage": minimum_cap_coverage,
            "maximum_weight_age_days": maximum_weight_age_days,
        },
        "delisting": {
            "returns_include_delisting": returns_include_delisting,
            "missing_policy": missing_delisting,
        },
        "suspensions": {
            "daily_return_policy": (
                "identified exchange-open nontrading days are marked at zero until the next "
                "observed adjusted-price change; first observations and unexplained gaps stay missing"
                if market == "CN"
                else "provider return convention"
            ),
            "rows_marked_zero": suspension_zero_rows,
        },
        "formation": "monthly independent prior-close characteristics; donor "
        + ("NYSE" if market == "US" else "all selected A-share boards")
        + " reference; positive book equity",
        "weights": "information month t uses donor industry closing caps at t-1; no stale-month shift",
        "external_benchmarks": (
            "public FF5/MOM/RF; same-market constituents overlap; donor-only benchmark sensitivity remains necessary"
            if market == "US"
            else "CN donor-only 2x3 size/BM and size/MOM factor proxies; CNY SHIBOR 1m risk-free proxy; no US factors"
        ),
        "benchmark_missing_policy": public.manifest.get("benchmark_missing_policy"),
        "benchmark_missing_months": public.manifest.get("benchmark_missing_months", {}),
        "benchmark_missing_counts": public.manifest.get("benchmark_missing_counts", {}),
        "resources": {
            "memory_mb": memory_mb,
            "chunk_rows": chunk_rows,
            "security_chunks": chunks,
            "monthly_panel_deep_bytes": monthly_bytes,
            "dense_covariance_paths": False,
        },
        "canonical_files": {},
    }
    manifest = {
        **public.manifest,
        "path": "S_separated_assets",
        "stock_sources": source_audit,
        "separation": {
            key: value for key, value in separation.items() if key != "permanent_identifier_hashes"
        },
    }
    bundle = SeparatedDataBundle(
        industry_daily=industry_daily["donor"].reindex(columns=industries),
        factors_monthly=public.factors_monthly,
        size_bm_monthly=bm.returns["test"].loc[month_slice],
        momentum_monthly=mom.returns["test"].loc[month_slice],
        manifest=manifest,
        donor_monthly=donor,
        aggregation_weights_monthly=weights,
        donor_market_daily=donor_market,
        test_industry_monthly=industries_monthly["test"],
        separation_manifest=separation,
    )
    save_public_bundle(bundle, directory)
    extras = {
        "donor_monthly": donor,
        "aggregation_weights_monthly": weights,
        "donor_market_daily": donor_market,
        "test_industry_monthly": bundle.test_industry_monthly,
    }
    for key, frame in extras.items():
        path = directory / f"{key}.csv"
        _atomic_csv(frame, path)
        separation["canonical_files"][key] = {
            "filename": path.name,
            "sha256": _file_hash(path),
            "frequency": "daily" if key == "donor_market_daily" else "monthly",
            "rows": len(frame),
            "columns": list(frame.columns) if isinstance(frame, pd.DataFrame) else [frame.name],
        }
    industry_audit.to_csv(directory / "industry_coverage.csv", index=False)
    bm.coverage.to_csv(directory / "bm_coverage.csv", index=False)
    mom.coverage.to_csv(directory / "momentum_coverage.csv", index=False)
    if factor_bm is not None and factor_mom is not None:
        factor_bm.coverage.to_csv(directory / "factor_bm_coverage.csv", index=False)
        factor_mom.coverage.to_csv(directory / "factor_momentum_coverage.csv", index=False)
    pd.DataFrame(bm.coverage.attrs.get("breakpoint_audit", [])).to_json(
        directory / "bm_breakpoints.json", orient="records", indent=2, default_handler=str
    )
    pd.DataFrame(mom.coverage.attrs.get("breakpoint_audit", [])).to_json(
        directory / "momentum_breakpoints.json", orient="records", indent=2, default_handler=str
    )
    separation_path = directory / "separation_manifest.json"
    separation_path.write_text(json.dumps(separation, indent=2))
    # Embedded separation metadata now includes extra-file checksums so a parent
    # protocol freeze on bundle.manifest also covers donor weights/returns.
    save_public_bundle(bundle, directory)
    return load_separated_bundle(directory)


def load_separated_bundle(output_dir: str | Path) -> SeparatedDataBundle:
    """Implement the `load_separated_bundle` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output_dir: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    directory = Path(output_dir)
    base = load_public_bundle(directory)
    separation = json.loads((directory / "separation_manifest.json").read_text())
    if separation.get("schema_version") != 1 or separation.get("path") != "S_separated_assets":
        raise ValueError("Invalid separated-assets manifest")
    embedded = base.manifest.get("separation", {})
    if any(
        embedded.get(key) != value
        for key, value in separation.items()
        if key != "permanent_identifier_hashes"
    ):
        raise ValueError("Separated-assets manifest differs from canonical input freeze")
    identifier_digest = hashlib.sha256(
        json.dumps(separation["permanent_identifier_hashes"], sort_keys=True).encode()
    ).hexdigest()
    if identifier_digest != separation.get("permanent_identifiers_digest"):
        raise ValueError("Permanent security assignment digest mismatch")
    extras = {}
    for key in (
        "donor_monthly",
        "aggregation_weights_monthly",
        "donor_market_daily",
        "test_industry_monthly",
    ):
        meta = separation["canonical_files"][key]
        filename = meta["filename"]
        if Path(filename).name != filename:
            raise ValueError("Unsafe separated-assets filename")
        path = directory / filename
        if _file_hash(path) != meta["sha256"]:
            raise ValueError(f"Separated-assets checksum mismatch: {key}")
        frame = pd.read_csv(path, index_col="date")
        if len(frame) != meta["rows"] or list(frame.columns) != meta["columns"]:
            raise ValueError(f"Separated-assets schema mismatch: {key}")
        if meta["frequency"] == "monthly":
            frame.index = pd.PeriodIndex(frame.index, freq="M", name="date")
        else:
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError("Separated-assets dates must be unique and chronological")
        extras[key] = frame.iloc[:, 0] if key == "donor_market_daily" else frame
    return SeparatedDataBundle(**base.__dict__, **extras, separation_manifest=separation)


def main(argv: Sequence[str] | None = None) -> None:
    """Execute the reproducible command-line entry point.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param argv: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stocks",
        type=Path,
        required=True,
        help="CSV/parquet, contiguous permanent-security histories",
    )
    parser.add_argument(
        "--classifications",
        type=Path,
        required=True,
        help="Actual-date effective/publication classification versions",
    )
    parser.add_argument(
        "--disclosures",
        type=Path,
        required=True,
        help="Actual-date disclosures with positive book equity in common cap units",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/french"))
    parser.add_argument("--salt", required=True, help="Freeze before examining returns")
    parser.add_argument(
        "--industries",
        default=",".join(FRENCH_12),
        help="Frozen comma-separated menu matching classification values",
    )
    parser.add_argument("--start", default="1970-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--returns-include-delisting", action="store_true")
    parser.add_argument("--missing-delisting", choices=("raise", "nan"), default="raise")
    parser.add_argument(
        "--minimum-cap-coverage",
        type=float,
        default=0.99,
        help=(
            "Minimum observed lagged-cap fraction for each daily/monthly portfolio; "
            "must be in (0, 1] and is recorded in the separation manifest"
        ),
    )
    parser.add_argument("--memory-mb", type=int, default=4096)
    parser.add_argument("--chunk-rows", type=int, default=250_000)
    args = parser.parse_args(argv)
    bundle = build_separated_bundle(
        args.stocks,
        args.classifications,
        args.disclosures,
        args.output,
        args.cache,
        salt=args.salt,
        industries=tuple(args.industries.split(",")),
        start=args.start,
        end=args.end,
        swap=args.swap,
        returns_include_delisting=args.returns_include_delisting,
        missing_delisting=args.missing_delisting,
        minimum_cap_coverage=args.minimum_cap_coverage,
        memory_mb=args.memory_mb,
        chunk_rows=args.chunk_rows,
    )
    print(
        f"Separated bundle written to {args.output}; donor assets={bundle.donor_monthly.shape[1]}, test BM assets={bundle.size_bm_monthly.shape[1]}"
    )


if __name__ == "__main__":
    main()
