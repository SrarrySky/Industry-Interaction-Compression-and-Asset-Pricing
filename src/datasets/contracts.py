"""Effective-dated identity, source registry and gap evidence contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..core.runtime import file_hash, write_json


def validate_identity_bridge(bridge):
    """Implement the `validate_identity_bridge` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param bridge: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    required = {"provider_id", "permanent_id", "valid_from", "valid_to", "published_at", "event"}
    if not required.issubset(bridge):
        raise ValueError(f"Identity bridge requires {sorted(required)}")
    x = bridge.copy()
    for key in ("valid_from", "valid_to", "published_at"):
        x[key] = pd.to_datetime(x[key], errors="raise")
    if x[["provider_id", "permanent_id", "valid_from", "published_at"]].isna().any().any():
        raise ValueError("Unresolved security identities must not enter a permanent-ID split")
    if (x.valid_to.notna() & x.valid_to.le(x.valid_from)).any():
        raise ValueError("Identity intervals are right-open and nonempty")
    for _, group in x.groupby("provider_id"):
        # Same-publication overlapping mappings are ambiguous. Later vintages can correct history.
        for _, vintage in group.groupby("published_at"):
            ordered = vintage.sort_values("valid_from")
            ends = ordered.valid_to.fillna(pd.Timestamp.max).to_numpy()
            if len(ordered) > 1 and np.any(ordered.valid_from.to_numpy()[1:] < ends[:-1]):
                raise ValueError("Overlapping provider-ID ownership intervals")
    return x


def apply_identity_bridge(
    observations, bridge, *, id_column="ts_code", date_column="date", known_column=None
):
    """Implement the `apply_identity_bridge` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param observations: Input argument used by this operation.
    :param bridge: Input argument used by this operation.
    :param id_column: Input argument used by this operation.
    :param date_column: Input argument used by this operation.
    :param known_column: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    mapping = validate_identity_bridge(bridge)
    result = observations.copy()
    dates = pd.to_datetime(result[date_column])
    known = dates if known_column is None else pd.to_datetime(result[known_column])
    output = []
    for key, date, cutoff in zip(result[id_column], dates, known, strict=True):
        valid = mapping[
            (mapping.provider_id == str(key))
            & (mapping.valid_from <= date)
            & (mapping.valid_to.isna() | (date < mapping.valid_to))
            & (mapping.published_at <= cutoff)
        ]
        if len(valid):
            valid = valid[valid.published_at == valid.published_at.max()]
        if len(valid) != 1:
            raise ValueError(f"Unresolved or ambiguous identity at {key}, {date}")
        output.append(valid.permanent_id.iloc[0])
    result["permanent_id"] = output
    return result


def issuer_overlap(panel, *, issuer_column="issuer_id"):
    """Implement the `issuer_overlap` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param panel: Input argument used by this operation.
    :param issuer_column: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if issuer_column not in panel:
        return pd.DataFrame([dict(status="issuer_id_unavailable", issuers_crossing_groups=None)])
    counts = panel.groupby(issuer_column).group.nunique()
    return pd.DataFrame(
        dict(issuer_id=counts.index, groups=counts.values, crosses_groups=(counts > 1).values)
    )


def source_registry(files, output, *, versions=None, permissions=None):
    """Implement the `source_registry` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param files: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param versions: Input argument used by this operation.
    :param permissions: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    records = {}
    for name, path in files.items():
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        records[name] = dict(
            path=str(p),
            sha256=file_hash(p),
            bytes=p.stat().st_size,
            version=(versions or {}).get(name, "user_supplied_snapshot_version_required"),
            permission=(permissions or {}).get(name, "restricted_do_not_redistribute"),
        )
    write_json(output, dict(schema_version=1, sources=records))
    return records


def input_gap_ledger(panel):
    """Implement the `input_gap_ledger` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param panel: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    rows = []
    for column in ("ret", "market_cap", "industry", "book_equity"):
        if column not in panel:
            continue
        failed = panel[column].isna()
        for _, row in panel.loc[failed].iterrows():
            rows.append(
                dict(
                    permanent_id=row.get("permanent_id"),
                    date=row.get("date"),
                    field=column,
                    reason=(
                        "unresolved_terminal_return"
                        if row.get("delisted", False) and column == "ret"
                        else "verified_suspension"
                        if row.get("suspension_verified", False)
                        else "unresolved_provider_or_coverage_gap"
                    ),
                )
            )
    return pd.DataFrame(rows, columns=["permanent_id", "date", "field", "reason"])


def shibor_proxy(raw, *, max_age_days=7):
    """Implement the `shibor_proxy` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param raw: Input argument used by this operation.
    :param max_age_days: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame.date.astype(str), format="mixed", errors="raise")
    frame["annual_percent"] = pd.to_numeric(frame["1m"], errors="coerce")
    frame = frame.dropna(subset=["annual_percent"]).sort_values("date")
    if frame.date.duplicated().any():
        raise ValueError("Duplicate SHIBOR quote date")
    frame["quote_month"] = frame.date.dt.to_period("M")
    selected = frame.groupby("quote_month").tail(1).copy()
    selected["realized_month"] = selected.quote_month + 1
    selected["origin_date"] = selected.quote_month.dt.to_timestamp("M")
    selected["stale_days"] = (selected.origin_date - selected.date).dt.days
    selected["RF"] = (1 + selected.annual_percent / 100) ** (1 / 12) - 1
    selected.loc[selected.stale_days > max_age_days, "RF"] = np.nan
    selected["status"] = np.where(selected.RF.notna(), "ok", "stale_quote")
    selected["convention"] = "annual_percent_to_monthly_effective_proxy"
    selected["publication_time"] = "11:00 Asia/Shanghai; verify source vintage"
    return selected
