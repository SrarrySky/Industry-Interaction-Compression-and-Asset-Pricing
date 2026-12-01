"""Versioned economic observations and publication-time-safe target construction.

Inputs are user-supplied official-source extracts. No final observation is
silently promoted to a real-time vintage. Quarterly targets remain quarterly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {
    "target",
    "period",
    "frequency",
    "published_at",
    "asof",
    "value",
    "source",
    "vintage",
    "unit",
    "price_basis",
}


def validate_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Implement the `validate_observations` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param observations: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    missing = REQUIRED - set(observations)
    if missing:
        raise ValueError(f"Fundamental data lack required fields: {sorted(missing)}")
    x = observations.copy()
    for key in ("published_at", "asof"):
        x[key] = pd.to_datetime(x[key], utc=True, errors="raise", format="mixed")
    if x[list(REQUIRED)].isna().any().any():
        raise ValueError(
            "Economic observations require explicit source, units and release identity"
        )
    if not x.frequency.isin(["M", "Q"]).all():
        raise ValueError("Only monthly and quarterly targets are supported")
    x["value"] = pd.to_numeric(x["value"], errors="raise")
    if not np.isfinite(x.value).all() or (x["asof"] < x.published_at).any():
        raise ValueError("Nonfinite target or vintage available before publication")
    if x.duplicated(["target", "period", "published_at", "asof"]).any():
        raise ValueError("Duplicate economic observation/vintage")
    for _, row in x.iterrows():
        period = pd.Period(row.period, freq=row.frequency)
        if row.published_at.tz_convert(None) < period.start_time:
            raise ValueError("Publication precedes the economic period")
    for target, group in x.groupby("target"):
        if (
            group.frequency.nunique() != 1
            or group.unit.nunique() != 1
            or group.price_basis.nunique() != 1
        ):
            raise ValueError(f"Target {target} mixes frequency, units or price basis")
    return x.sort_values(["target", "period", "asof", "published_at"]).reset_index(drop=True)


def snapshot(observations: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Implement the `snapshot` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param observations: Input argument used by this operation.
    :param cutoff: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = validate_observations(observations)
    cutoff = pd.Timestamp(cutoff)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    x = x[(x.published_at <= cutoff) & (x["asof"] <= cutoff)]
    return x.sort_values("asof").drop_duplicates(["target", "period"], keep="last")


def first_releases(observations: pd.DataFrame) -> pd.DataFrame:
    """Implement the `first_releases` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param observations: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = validate_observations(observations)
    return x.sort_values(["published_at", "asof"]).drop_duplicates(
        ["target", "period"], keep="first"
    )


def construct_targets(
    observations, *, transformation="log_growth", min_history=12, forecast="ar1", real_time=True
):
    """Forecast each first-release growth observation from its origin vintage.

    Origin is the end of the preceding economic period. Historical revisions
    available by that origin may update its forecast, never its future labels.
    Growth of an SAAR level is a log ratio; it is not divided by four or twelve.
    """
    x = validate_observations(observations)
    if transformation not in {"log_growth", "level"} or forecast not in {"ar1", "mean"}:
        raise ValueError("Unknown target transformation or forecast rule")
    rows = []
    for _, actual in first_releases(x).iterrows():
        period = pd.Period(actual.period, freq=actual.frequency)
        origin = (period - 1).end_time.tz_localize("UTC")
        history = snapshot(x[x.target == actual.target], origin)
        history = history.assign(
            order=history.period.map(lambda p: pd.Period(p, freq=actual.frequency))
        )
        history = history[history.order < period].sort_values("order")
        values = (
            history.set_index("order").value.reindex(
                pd.period_range(history.order.min(), period - 1, freq=actual.frequency)
            )
            if len(history)
            else pd.Series(dtype=float)
        )
        if transformation == "log_growth":
            if actual.value <= 0 or (values.dropna() <= 0).any():
                raise ValueError("Positive levels required for log growth")
            available = np.log(values).diff()
            realized_snapshot = snapshot(x[x.target == actual.target], actual["asof"])
            previous_rows = realized_snapshot[realized_snapshot.period == str(period - 1)]
            previous = previous_rows.value.iloc[-1] if len(previous_rows) else np.nan
            target = np.log(actual.value / previous) if np.isfinite(previous) else np.nan
        else:
            available = values
            target = actual.value
        prediction = np.nan
        if available.notna().sum() >= min_history:
            if forecast == "ar1" and available.notna().sum() >= min_history + 1:
                lag = available.shift(1)
                paired = pd.concat([lag, available], axis=1).dropna()
                if len(paired) < min_history or available.dropna().empty:
                    prediction = np.nan
                    rows.append(
                        {
                            **actual.to_dict(),
                            "origin_at": origin,
                            "target_value": target,
                            "forecast": prediction,
                            "innovation": np.nan,
                            "history_n": int(available.notna().sum()),
                            "real_time": real_time,
                            "transformation": transformation,
                            "status": "insufficient_adjacent_history",
                        }
                    )
                    continue
                design = np.column_stack([np.ones(len(paired)), paired.iloc[:, 0]])
                coefficient = np.linalg.lstsq(design, paired.iloc[:, 1], rcond=None)[0]
                prediction = float(available.dropna().iloc[-1])
                steps = period.ordinal - available.dropna().index[-1].ordinal
                for _ in range(steps):
                    prediction = float(np.r_[1, prediction] @ coefficient)
            else:
                prediction = float(available.mean())
        rows.append(
            {
                **actual.to_dict(),
                "origin_at": origin,
                "target_value": target,
                "forecast": prediction,
                "innovation": target - prediction,
                "history_n": int(available.notna().sum()),
                "real_time": real_time,
                "transformation": transformation,
                "forecast_method": forecast,
                "forecast_cutoff": origin,
                "known_at_max": history["asof"].max() if len(history) else pd.NaT,
                "history_last_period": str(available.dropna().index[-1])
                if available.notna().any()
                else None,
                "status": "ok" if np.isfinite(target - prediction) else "insufficient_history",
            }
        )
    return pd.DataFrame(rows)


def aggregate_messages(messages, *, frequency="Q", columns=None):
    """Implement the `aggregate_messages` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param messages: Input argument used by this operation.
    :param frequency: Input argument used by this operation.
    :param columns: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    x = messages.copy()
    if "realized_month" not in x:
        raise ValueError("Economic messages require realized_month")
    dates = pd.PeriodIndex(x.realized_month, freq="M")
    if dates.has_duplicates:
        raise ValueError("Economic messages require exactly one row per realized month")
    x.index = dates
    cols = columns or ["linear_full", "linear_k", "finite_full", "finite_k"]
    x[cols] = x[cols].apply(pd.to_numeric, errors="raise")
    if np.isinf(x[cols].to_numpy()).any():
        raise ValueError("Infinite economic message")
    if frequency == "M":
        return x[cols]
    if frequency != "Q":
        raise ValueError("Quarterly observations must not be copied to three months")
    grouped = x[cols].groupby(dates.asfreq("Q"))
    result = grouped.sum(min_count=3)
    result.loc[grouped.size() != 3] = np.nan
    return result


def load_targets(path, **kwargs):
    """Implement the `load_targets` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param kwargs: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    return construct_targets(pd.read_csv(Path(path)), **kwargs)
