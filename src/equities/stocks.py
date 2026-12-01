"""Point-in-time stock construction for a licensed, separated-assets S path.

No stock history is bundled or fabricated. Provider adapters must map immutable
security identifiers, total returns, delisting conventions and publication dates
to these schemas. These functions reject incomplete or future-informed inputs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PortfolioBuild:
    """Structured record or service object for the PortfolioBuild stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    returns: pd.DataFrame
    coverage: pd.DataFrame
    membership: pd.DataFrame


def _require(frame: pd.DataFrame, names: Sequence[str], label: str) -> None:
    """Implement the `_require` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param frame: Input argument used by this operation.
    :param names: Input argument used by this operation.
    :param label: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(sorted(missing))}")


def _identifiers(values: pd.Series) -> pd.Series:
    """IDs must be strings: CSV parsing must not round or coerce permanent IDs."""
    if (
        values.isna().any()
        or not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    ):
        raise ValueError("permanent_id must contain nonempty strings; read it with dtype=str")
    if not values.eq(values.str.strip()).all():
        raise ValueError("permanent_id may not contain surrounding whitespace")
    return values


def assign_groups(permanent_ids: pd.Series, *, salt: str, swap: bool = False) -> pd.Series:
    """Stable SHA-256 split, unchanged after renaming/reclassification/delisting.

    Length-prefixed fields avoid delimiter collisions. Register the salt before
    examining returns; swapping changes roles and requires rerunning all fits.
    """
    _identifiers(permanent_ids)
    if not isinstance(salt, str) or not salt:
        raise ValueError("A nonempty preregistered salt is required")

    def role(identifier: str) -> str:
        """Implement the `role` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param identifier: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        payload = f"{len(salt)}:{salt}{len(identifier)}:{identifier}".encode()
        side = int.from_bytes(hashlib.sha256(payload).digest(), "big") % 2
        if swap:
            side = 1 - side
        return "donor" if side == 0 else "test"

    return permanent_ids.map(role).rename("group")


def compound_delisting(
    regular: pd.Series,
    delisting: pd.Series,
    *,
    delisted: pd.Series | None = None,
    returns_include_delisting: bool = False,
    missing_delisting: str = "raise",
) -> pd.Series:
    """Combine independent components once: (1 + RET)(1 + DLRET) - 1.

    A present DLRET with no regular observation is retained as a standalone return.
    An ordinary missing RET stays missing. Flagged delistings with absent DLRET
    fail or become missing; no undocumented -30% imputation is made.
    """
    if not regular.index.equals(delisting.index):
        raise ValueError("RET and DLRET must have exactly matching indexes")
    if missing_delisting not in ("raise", "nan"):
        raise ValueError("missing_delisting must be raise or nan")
    regular, delisting = (
        pd.to_numeric(regular, errors="raise"),
        pd.to_numeric(delisting, errors="raise"),
    )
    for values in (regular, delisting):
        if (values.dropna() < -1).any() or not np.isfinite(values.dropna()).all():
            raise ValueError(
                "Simple returns must be finite and at least -1; convert provider missing codes first"
            )
    if delisted is None:
        flags = delisting.notna()
    else:
        if not delisted.index.equals(regular.index) or delisted.isna().any():
            raise ValueError("delisted flag must be complete and aligned")
        if not delisted.isin([True, False, 0, 1]).all():
            raise ValueError("delisted must be boolean")
        flags = delisted.astype(bool)
        if (delisting.notna() & ~flags).any():
            raise ValueError("DLRET present on a non-delisting row")
    if returns_include_delisting:
        return regular.copy().rename("total_return")
    absent = flags & delisting.isna()
    if absent.any() and missing_delisting == "raise":
        raise ValueError("Flagged delisting has missing DLRET; register an explicit treatment")
    result = regular.copy()
    selected = delisting.notna()
    result.loc[selected] = (1 + regular.loc[selected].fillna(0)) * (1 + delisting.loc[selected]) - 1
    result.loc[absent] = np.nan
    return result.rename("total_return")


def validate_stock_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Canonical daily rows include inactive/delisted securities when observed.

    Required: permanent_id, date, ret, market_cap, exchange_code, share_code.
    Optional: dlret, delisted. Codes use explicitly mapped CRSP conventions:
    exchange 1/2/3 and ordinary common share 10/11 for the main US universe.
    """
    _require(
        panel,
        ("permanent_id", "date", "ret", "market_cap", "exchange_code", "share_code"),
        "stock panel",
    )
    result = panel.copy()
    _identifiers(result["permanent_id"])
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    if result["date"].isna().any() or result["date"].dt.tz is not None:
        raise ValueError("Dates must be nonmissing, timezone-naive trading dates")
    if not result["date"].eq(result["date"].dt.normalize()).all():
        raise ValueError("Use daily closing dates, not intraday timestamps")
    if result.duplicated(["permanent_id", "date"]).any():
        raise ValueError("Duplicate security-date rows")
    for key in ("ret", "market_cap", "exchange_code", "share_code"):
        result[key] = pd.to_numeric(result[key], errors="raise")
        if not np.isfinite(result[key].dropna()).all():
            raise ValueError(f"Nonfinite stock field: {key}")
    if (result["ret"].dropna() < -1).any() or (result["market_cap"].dropna() < 0).any():
        raise ValueError("Invalid simple return or negative market capitalization")
    if result[["exchange_code", "share_code"]].isna().any().any():
        raise ValueError("Security eligibility codes cannot be missing")
    if "market_cap_observed_date" in result:
        result["market_cap_observed_date"] = pd.to_datetime(
            result["market_cap_observed_date"], errors="coerce"
        )
        observed = result["market_cap"].notna()
        if result.loc[observed, "market_cap_observed_date"].isna().any():
            raise ValueError("Nonmissing market cap requires its actual observation date")
        if (result.loc[observed, "market_cap_observed_date"] > result.loc[observed, "date"]).any():
            raise ValueError("Market-cap observation date cannot be in the future")
    result["eligible"] = result["exchange_code"].isin([1, 2, 3]) & result["share_code"].isin(
        [10, 11]
    )
    return result.sort_values(["permanent_id", "date"]).reset_index(drop=True)


def asof_classification(
    observations: pd.DataFrame,
    history: pd.DataFrame,
    *,
    information_column: str = "date",
) -> pd.DataFrame:
    """Attach the latest public classification valid at each information date.

    Intervals are [valid_from, valid_to). A historically effective classification
    published later remains unavailable until published_at. Revisions can overlap;
    the latest publicly known version wins. Ambiguous simultaneous versions fail.
    """
    _require(observations, ("permanent_id", information_column), "observations")
    _require(
        history,
        ("permanent_id", "valid_from", "valid_to", "published_at", "industry"),
        "classification history",
    )
    _identifiers(observations["permanent_id"])
    _identifiers(history["permanent_id"])
    events = history.copy()
    for key in ("valid_from", "valid_to", "published_at"):
        events[key] = pd.to_datetime(events[key], errors="raise")
    if events[["valid_from", "published_at", "industry"]].isna().any().any():
        raise ValueError("Classification validity, publication and industry must be known")
    if (events["valid_to"].notna() & (events["valid_to"] <= events["valid_from"])).any():
        raise ValueError("Invalid classification interval")
    if events.duplicated(["permanent_id", "valid_from", "published_at"]).any():
        raise ValueError("Ambiguous simultaneous classification versions")
    indexed = {
        key: group.sort_values(["published_at", "valid_from"])
        for key, group in events.groupby("permanent_id", sort=False)
    }
    result = observations.copy()
    result[information_column] = pd.to_datetime(result[information_column], errors="raise")
    if result[information_column].isna().any():
        raise ValueError("Information dates cannot be missing")
    industries = np.full(len(result), np.nan, dtype=object)
    publications = np.full(len(result), np.datetime64("NaT"), dtype="datetime64[ns]")
    effective_dates = publications.copy()
    # Vectorize dates within each security; memory scales with one security's
    # observations, not a security × dates × history Cartesian expansion.
    for identifier, positions in result.groupby("permanent_id", sort=False).indices.items():
        entries = indexed.get(identifier)
        if entries is None:
            continue
        cutoffs = result.iloc[positions][information_column].to_numpy(dtype="datetime64[ns]")
        for event in entries.itertuples(index=False):
            known = (cutoffs >= event.published_at.to_datetime64()) & (
                cutoffs >= event.valid_from.to_datetime64()
            )
            if pd.notna(event.valid_to):
                known &= cutoffs < event.valid_to.to_datetime64()
            selected = positions[known]
            industries[selected] = event.industry
            publications[selected] = event.published_at.to_datetime64()
            effective_dates[selected] = event.valid_from.to_datetime64()
    result["industry"] = industries
    result["industry_published_at"] = publications
    result["industry_valid_from"] = effective_dates
    return result


def asof_disclosures(
    observations: pd.DataFrame,
    disclosures: pd.DataFrame,
    *,
    value_columns: Sequence[str],
    information_column: str = "date",
    maximum_age_days: int | None = None,
) -> pd.DataFrame:
    """Attach latest fiscal-period values only after their actual public date.

    Required disclosure fields: permanent_id, fiscal_period_end, published_at,
    requested values. Later restatements cannot revise earlier information sets.
    No guessed publication lag is inserted when the publication date is absent.
    """
    _require(observations, ("permanent_id", information_column), "observations")
    _require(
        disclosures,
        ("permanent_id", "fiscal_period_end", "published_at", *value_columns),
        "disclosures",
    )
    _identifiers(observations["permanent_id"])
    _identifiers(disclosures["permanent_id"])
    if maximum_age_days is not None and maximum_age_days <= 0:
        raise ValueError("maximum_age_days must be positive")
    events = disclosures.copy()
    for key in ("fiscal_period_end", "published_at"):
        events[key] = pd.to_datetime(events[key], errors="raise")
    if events[["fiscal_period_end", "published_at"]].isna().any().any():
        raise ValueError("Actual publication dates are required; no future backfill")
    if (events["published_at"] < events["fiscal_period_end"]).any():
        raise ValueError("Annual/quarterly disclosure predates its fiscal period end")
    if events.duplicated(["permanent_id", "fiscal_period_end", "published_at"]).any():
        raise ValueError("Ambiguous simultaneous disclosure versions")
    indexed = {
        key: group.sort_values(["fiscal_period_end", "published_at"])
        for key, group in events.groupby("permanent_id", sort=False)
    }
    result = observations.copy()
    result[information_column] = pd.to_datetime(result[information_column], errors="raise")
    if result[information_column].isna().any():
        raise ValueError("Information dates cannot be missing")
    values = {key: np.full(len(result), np.nan, dtype=object) for key in value_columns}
    publications = np.full(len(result), np.datetime64("NaT"), dtype="datetime64[ns]")
    fiscal_dates = publications.copy()
    for identifier, positions in result.groupby("permanent_id", sort=False).indices.items():
        entries = indexed.get(identifier)
        if entries is None:
            continue
        cutoffs = result.iloc[positions][information_column].to_numpy(dtype="datetime64[ns]")
        for event in entries.to_dict("records"):
            fiscal = event["fiscal_period_end"].to_datetime64()
            publication = event["published_at"].to_datetime64()
            known = (cutoffs >= publication) & (cutoffs >= fiscal)
            if maximum_age_days is not None:
                known &= cutoffs - fiscal <= np.timedelta64(maximum_age_days, "D")
            selected = positions[known]
            for key in value_columns:
                values[key][selected] = event[key]
            publications[selected] = publication
            fiscal_dates[selected] = fiscal
    extra = pd.DataFrame(
        {**values, "disclosure_published_at": publications, "fiscal_period_end": fiscal_dates},
        index=result.index,
    )
    for key in extra:
        result[key] = extra[key]
    return result


def prepare_stock_panel(
    panel: pd.DataFrame,
    classifications: pd.DataFrame,
    *,
    salt: str,
    swap: bool = False,
    returns_include_delisting: bool = False,
    missing_delisting: str = "raise",
    maximum_weight_age_days: int = 7,
    mark_suspension_returns_zero: bool = False,
) -> pd.DataFrame:
    """Validate, split, combine delisting and attach classification as of prior close.

    A fresh prior close is required for weighting; a security's first observation
    receives no cap weight. This preserves new listings without inventing history.
    """
    if maximum_weight_age_days <= 0:
        raise ValueError("maximum_weight_age_days must be positive")
    _require(panel, ("delisted",), "stock panel (delisting-event audit)")
    if not returns_include_delisting:
        _require(panel, ("dlret",), "stock panel (separate delisting convention)")
    result = validate_stock_panel(panel)
    result["group"] = assign_groups(result["permanent_id"], salt=salt, swap=swap)
    dlret = (
        pd.to_numeric(result["dlret"], errors="raise")
        if "dlret" in result
        else pd.Series(np.nan, index=result.index)
    )
    result["total_return"] = compound_delisting(
        result["ret"],
        dlret,
        delisted=result.get("delisted"),
        returns_include_delisting=returns_include_delisting,
        missing_delisting=missing_delisting,
    )
    result["suspension_marked_zero"] = False
    if mark_suspension_returns_zero:
        if "market_cap_observed_date" not in result:
            raise ValueError("Suspension mark-to-market policy requires market_cap_observed_date")
        if "suspension_verified" not in result:
            # Unknown nontrading gaps remain missing, never inferred from stale cap.
            result["suspension_verified"] = False
        if not result.suspension_verified.fillna(False).isin([True, False, 0, 1]).all():
            raise ValueError("suspension_verified must be a boolean provider-calendar flag")
        suspension = (
            result["ret"].isna()
            & ~result["delisted"].astype(bool)
            & result["suspension_verified"].fillna(False).astype(bool)
            & result["market_cap_observed_date"].lt(result["date"])
        )
        result.loc[suspension, "total_return"] = 0.0
        result.loc[suspension, "suspension_marked_zero"] = True
    if "market_cap_observed_date" in result:
        cap_age = (result["date"] - result["market_cap_observed_date"]).dt.days
        result.loc[(cap_age > maximum_weight_age_days) | (cap_age < 0), "market_cap"] = np.nan
    grouped = result.groupby("permanent_id", sort=False)
    result["lagged_market_cap"] = grouped["market_cap"].shift(1)
    weight_source = "market_cap_observed_date" if "market_cap_observed_date" in result else "date"
    result["weight_date"] = grouped[weight_source].shift(1)
    age = (result["date"] - result["weight_date"]).dt.days
    result.loc[(age > maximum_weight_age_days) | (age <= 0), "lagged_market_cap"] = np.nan
    # First observations have no usable weight, and use yesterday only to audit
    # classification availability; they do not enter industry portfolios.
    result["information_date"] = result["weight_date"].fillna(result["date"] - pd.Timedelta(days=1))
    result = asof_classification(result, classifications, information_column="information_date")
    result.attrs.update(
        {
            "group_salt": salt,
            "swap": swap,
            "units": "decimal_simple_return",
            "returns_include_delisting": returns_include_delisting,
            "suspension_return_policy": (
                "zero_mark_to_market_on_identified_nontrading_days"
                if mark_suspension_returns_zero
                else "missing"
            ),
        }
    )
    return result


def _weighted_return(group: pd.DataFrame, minimum_stocks: int, minimum_cap_coverage: float) -> dict:
    """Implement the `_weighted_return` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param group: Input argument used by this operation.
    :param minimum_stocks: Input argument used by this operation.
    :param minimum_cap_coverage: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    valid_weights = group["lagged_market_cap"].notna() & (group["lagged_market_cap"] > 0)
    eligible = group.loc[valid_weights]
    observed = eligible.loc[eligible["total_return"].notna()]
    cap = float(eligible["lagged_market_cap"].sum())
    observed_cap = float(observed["lagged_market_cap"].sum())
    coverage = observed_cap / cap if cap > 0 else 0.0
    passed = len(observed) >= minimum_stocks and coverage >= minimum_cap_coverage
    value = (
        float(np.average(observed["total_return"], weights=observed["lagged_market_cap"]))
        if passed
        else np.nan
    )
    return {
        "return": value,
        "stocks_with_weight": len(eligible),
        "stocks_with_return": len(observed),
        "lagged_market_cap": cap,
        "observed_cap_fraction": coverage,
        "coverage_pass": passed,
    }


def build_industry_returns(
    prepared_panel: pd.DataFrame,
    *,
    industries: Sequence[str],
    minimum_stocks: int = 10,
    minimum_cap_coverage: float = 0.99,
    require_complete_operator: bool = True,
) -> PortfolioBuild:
    """Value-weight with prior observed caps; missing industries invalidate an operator date.

    Coverage counts are stricter daily checks in addition to the plan's month-end
    minimum. No ex-post merging, survival screen or unreported zero filling occurs.
    """
    _require(
        prepared_panel,
        (
            "date",
            "permanent_id",
            "group",
            "industry",
            "eligible",
            "total_return",
            "lagged_market_cap",
        ),
        "prepared panel",
    )
    if minimum_stocks < 1 or not 0 < minimum_cap_coverage <= 1:
        raise ValueError("Invalid minimum stocks/cap coverage")
    if not industries or len(set(industries)) != len(industries):
        raise ValueError("An explicit unique industry menu is required")
    if not prepared_panel["group"].isin(["donor", "test"]).all():
        raise ValueError("Stock roles must be donor or test")
    eligible = prepared_panel.loc[
        prepared_panel["eligible"] & prepared_panel["industry"].isin(industries)
    ].copy()
    rows = []
    for (date, role, industry), group in eligible.groupby(["date", "group", "industry"], sort=True):
        rows.append(
            {
                "date": date,
                "group": role,
                "industry": industry,
                **_weighted_return(group, minimum_stocks, minimum_cap_coverage),
            }
        )
    columns = [
        "date",
        "group",
        "industry",
        "return",
        "stocks_with_weight",
        "stocks_with_return",
        "lagged_market_cap",
        "observed_cap_fraction",
        "coverage_pass",
    ]
    coverage = pd.DataFrame(rows, columns=columns)
    dates = pd.DatetimeIndex(sorted(prepared_panel["date"].unique()), name="date")
    menu = pd.MultiIndex.from_product([["donor", "test"], industries], names=["group", "industry"])
    if len(coverage):
        returns = coverage.pivot(
            index="date", columns=["group", "industry"], values="return"
        ).reindex(index=dates, columns=menu)
    else:
        returns = pd.DataFrame(np.nan, index=dates, columns=menu)
    if require_complete_operator:
        for role in ("donor", "test"):
            bad = returns[role].isna().any(axis=1)
            returns.loc[bad, role] = np.nan
    # Complete grid documents missing industries rather than omitting audit rows.
    grid = pd.MultiIndex.from_product(
        [dates, ["donor", "test"], industries], names=["date", "group", "industry"]
    )
    coverage = coverage.set_index(["date", "group", "industry"]).reindex(grid).reset_index()
    coverage["coverage_pass"] = coverage["coverage_pass"].eq(True)
    for key in (
        "stocks_with_weight",
        "stocks_with_return",
        "lagged_market_cap",
        "observed_cap_fraction",
    ):
        coverage[key] = coverage[key].fillna(0)
    membership = eligible[["date", "permanent_id", "group", "industry", "lagged_market_cap"]].copy()
    returns.attrs.update({"units": "decimal_simple_return", "weight_timing": "prior close"})
    return PortfolioBuild(returns, coverage, membership)


def aggregate_monthly_stocks(prepared_panel: pd.DataFrame) -> pd.DataFrame:
    """Compound complete observed daily rows; retain each month's closing information.

    Exchange-calendar suspension rows remain explicit in the daily panel and in
    ``missing_daily_returns``.  Monthly returns compound observed price changes:
    the first post-suspension return already spans the non-trading interval, so
    invalidating the entire stock-month would mechanically select against suspended
    securities.  A month with no observed price change remains missing.  Gaps absent
    from the panel still require a provider trading-calendar audit.  No terminal
    survival filter is used.
    """
    _require(
        prepared_panel,
        (
            "permanent_id",
            "date",
            "group",
            "total_return",
            "market_cap",
            "industry",
            "eligible",
            "exchange_code",
        ),
        "prepared panel",
    )
    result = prepared_panel.sort_values(["permanent_id", "date"]).copy()
    result["month"] = result["date"].dt.to_period("M")
    if result.empty:
        return pd.DataFrame()
    keys = ["permanent_id", "month"]
    grouped = result.groupby(keys, sort=True)
    counts = grouped["total_return"].agg(["size", "count"])
    gross = (1 + result["total_return"]).groupby([result[key] for key in keys]).prod(min_count=1)
    returns = gross - 1
    closing = grouped.tail(1).set_index(keys)
    monthly = closing[
        ["date", "group", "market_cap", "industry", "eligible", "exchange_code"]
    ].copy()
    if "delisted" in closing:
        monthly["eligible"] = monthly["eligible"] & ~closing["delisted"].astype(bool)
    monthly["ret"] = returns
    monthly["observed_days"] = counts["size"]
    monthly["missing_daily_returns"] = counts["size"] - counts["count"]
    # A delisting month whose terminal compensation is not observed can still
    # show a finite return because an earlier daily price change was compounded.
    # Flag it, and in the primary branch make the stock-month missing while
    # keeping the security in the coverage denominator instead of silently
    # dropping it from the month-start portfolio.
    if "delisted" in closing:
        flagged = closing["delisted"].fillna(False).astype(bool)
        last_return_missing = grouped["total_return"].apply(
            lambda values: bool(values.isna().iloc[-1])
        )
        unresolved = flagged & (
            last_return_missing | (monthly["missing_daily_returns"].to_numpy() > 0)
        )
    else:
        unresolved = pd.Series(False, index=monthly.index)
    monthly["unresolved_terminal_return"] = unresolved.to_numpy(dtype=bool)
    monthly.loc[monthly["unresolved_terminal_return"], "ret"] = np.nan
    monthly = monthly.reset_index().sort_values(keys).reset_index(drop=True)
    # Strictly require the prior calendar month for cap weighting. No stale shift.
    previous = monthly[["permanent_id", "month", "market_cap"]].copy()
    previous["month"] = previous["month"] + 1
    previous = previous.rename(columns={"market_cap": "lagged_market_cap"})
    monthly = monthly.merge(
        previous, on=["permanent_id", "month"], how="left", validate="one_to_one"
    )
    # Formation at t earns m=t+1: use m-12,...,m-2 = t-11,...,t-1.
    monthly["momentum"] = np.nan
    for positions in monthly.groupby("permanent_id", sort=False).indices.values():
        observations = monthly.iloc[positions].set_index("month")["ret"]
        full = observations.reindex(
            pd.period_range(observations.index.min(), observations.index.max(), freq="M")
        )
        momentum = (1 + full).rolling(11, min_periods=11).apply(np.prod, raw=True).shift(1) - 1
        monthly.loc[positions, "momentum"] = momentum.reindex(observations.index).to_numpy()
    return monthly


def build_characteristic_portfolios(
    monthly_panel: pd.DataFrame,
    *,
    characteristic: str = "book_to_market",
    size_bins: int = 5,
    characteristic_bins: int = 5,
    minimum_stocks: int = 5,
    minimum_breakpoint_stocks: int = 20,
    minimum_cap_coverage: float = 0.99,
    breakpoint_group: str = "donor",
    nyse_only: bool = True,
) -> PortfolioBuild:
    """Independent prior-month sorts with donor NYSE reference breakpoints.

    Input rows describe month-t closing characteristics. Membership and weights
    from t earn month t+1 returns. Disclosures must already have been attached by
    asof_disclosures and B/M computed using information known at formation.
    This is a registered monthly-sort S specification, not a claimed reproduction
    of French annual June book-to-market portfolio formation.
    """
    _require(
        monthly_panel,
        (
            "permanent_id",
            "month",
            "group",
            "market_cap",
            "ret",
            "eligible",
            "exchange_code",
            characteristic,
        ),
        "monthly stock panel",
    )
    _identifiers(monthly_panel["permanent_id"])
    if min(size_bins, characteristic_bins, minimum_stocks, minimum_breakpoint_stocks) < 1:
        raise ValueError("Bins and minimum stocks must be positive")
    if breakpoint_group not in ("donor", "test") or not 0 < minimum_cap_coverage <= 1:
        raise ValueError("Invalid breakpoint group or cap coverage")
    data = monthly_panel.copy()
    data["month"] = pd.PeriodIndex(data["month"], freq="M")
    if data.duplicated(["permanent_id", "month"]).any():
        raise ValueError("Duplicate security-month rows")
    for key in ("market_cap", "ret", characteristic):
        data[key] = pd.to_numeric(data[key], errors="raise")
        if not np.isfinite(data[key].dropna()).all():
            raise ValueError(f"Nonfinite characteristic portfolio field: {key}")
    if (data["ret"].dropna() < -1).any() or (data["market_cap"].dropna() < 0).any():
        raise ValueError("Invalid monthly return or cap")
    if not data["group"].isin(["donor", "test"]).all():
        raise ValueError("Invalid stock role")
    future = data[["permanent_id", "month", "ret"]].copy()
    future["month"] = future["month"] - 1
    future = future.rename(columns={"ret": "total_return"})
    formed = data.merge(future, on=["permanent_id", "month"], how="left", validate="one_to_one")
    members, audits = [], []
    # Formation membership does not depend on whether future returns are observed.
    for month, group in formed.groupby("month", sort=True):
        qualifying = group.loc[
            group["eligible"] & (group["market_cap"] > 0) & group[characteristic].notna()
        ].copy()
        reference = qualifying.loc[qualifying["group"] == breakpoint_group]
        if nyse_only:
            reference = reference.loc[reference["exchange_code"] == 1]
        if len(reference) < minimum_breakpoint_stocks:
            audits.append(
                {
                    "formation_month": month,
                    "breakpoint_status": "insufficient_reference",
                    "reference_stocks": len(reference),
                }
            )
            continue
        size_cutoffs = np.quantile(reference["market_cap"], np.arange(1, size_bins) / size_bins)
        characteristic_cutoffs = np.quantile(
            reference[characteristic], np.arange(1, characteristic_bins) / characteristic_bins
        )
        if len(np.unique(size_cutoffs)) != len(size_cutoffs) or len(
            np.unique(characteristic_cutoffs)
        ) != len(characteristic_cutoffs):
            audits.append(
                {
                    "formation_month": month,
                    "breakpoint_status": "tied_cutoffs",
                    "reference_stocks": len(reference),
                }
            )
            continue
        qualifying["size_bin"] = (
            np.searchsorted(size_cutoffs, qualifying["market_cap"], side="left") + 1
        )
        qualifying["characteristic_bin"] = (
            np.searchsorted(characteristic_cutoffs, qualifying[characteristic], side="left") + 1
        )
        qualifying["portfolio"] = qualifying["size_bin"].map(lambda n: f"S{n}") + qualifying[
            "characteristic_bin"
        ].map(lambda n: f"C{n}")
        qualifying["formation_month"] = month
        qualifying["return_month"] = month + 1
        qualifying["lagged_market_cap"] = qualifying["market_cap"]
        members.append(qualifying)
        audits.append(
            {
                "formation_month": month,
                "breakpoint_status": "ok",
                "reference_stocks": len(reference),
                "size_cutoffs": size_cutoffs.tolist(),
                "characteristic_cutoffs": characteristic_cutoffs.tolist(),
            }
        )
    membership = pd.concat(members, ignore_index=True) if members else pd.DataFrame()
    rows = []
    if len(membership):
        for (month, role, portfolio), group in membership.groupby(
            ["return_month", "group", "portfolio"], sort=True
        ):
            rows.append(
                {
                    "date": month,
                    "group": role,
                    "portfolio": portfolio,
                    **_weighted_return(group, minimum_stocks, minimum_cap_coverage),
                }
            )
    names = [
        f"S{s}C{c}" for s in range(1, size_bins + 1) for c in range(1, characteristic_bins + 1)
    ]
    menu = pd.MultiIndex.from_product([["donor", "test"], names], names=["group", "portfolio"])
    # Keep every attainable return month; no months removed for poor results/coverage.
    dates = pd.PeriodIndex(sorted(data["month"].unique()), freq="M", name="date")
    coverage = pd.DataFrame(
        rows,
        columns=[
            "date",
            "group",
            "portfolio",
            "return",
            "stocks_with_weight",
            "stocks_with_return",
            "lagged_market_cap",
            "observed_cap_fraction",
            "coverage_pass",
        ],
    )
    if len(coverage):
        returns = coverage.pivot(
            index="date", columns=["group", "portfolio"], values="return"
        ).reindex(index=dates, columns=menu)
    else:
        returns = pd.DataFrame(np.nan, index=dates, columns=menu)
    grid = pd.MultiIndex.from_product(
        [dates, ["donor", "test"], names], names=["date", "group", "portfolio"]
    )
    coverage = coverage.set_index(["date", "group", "portfolio"]).reindex(grid).reset_index()
    coverage["coverage_pass"] = coverage["coverage_pass"].eq(True)
    for key in (
        "stocks_with_weight",
        "stocks_with_return",
        "lagged_market_cap",
        "observed_cap_fraction",
    ):
        coverage[key] = coverage[key].fillna(0)
    coverage.attrs["breakpoint_audit"] = audits
    returns.attrs.update(
        {
            "units": "decimal_simple_return",
            "formation": "prior-month independent sorts",
            "breakpoint_group": breakpoint_group,
            "nyse_only": nyse_only,
        }
    )
    return PortfolioBuild(returns, coverage, membership)
