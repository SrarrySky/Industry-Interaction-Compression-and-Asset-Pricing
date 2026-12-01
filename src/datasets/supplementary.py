"""Attach frozen daily factors / release-audited demand weights to a new bundle."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.protocol import ensure_resume_contract
from ..core.runtime import file_hash
from .data import load_public_bundle, save_public_bundle


def attach_inputs(data, output, *, daily_factors=None, demand_weights=None, source, version):
    """Implement the `attach_inputs` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param data: Input argument used by this operation.
    :param output: Input argument used by this operation.
    :param daily_factors: Input argument used by this operation.
    :param demand_weights: Input argument used by this operation.
    :param source: Input argument used by this operation.
    :param version: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    root = Path(output)
    ensure_resume_contract(
        root,
        seed=None,
        data_inputs={
            "bundle_manifest": file_hash(Path(data) / "manifest.json"),
            "daily_factors": file_hash(daily_factors) if daily_factors else None,
            "demand_weights": file_hash(demand_weights) if demand_weights else None,
        },
    )
    if (root / "manifest.json").is_file():
        return root / "manifest.json"
    separated = (Path(data) / "separation_manifest.json").is_file()
    if separated:
        from ..equities.stock_project import load_separated_bundle

        bundle = load_separated_bundle(data)
    else:
        bundle = load_public_bundle(data)
    if not source or not version or not (daily_factors or demand_weights):
        raise ValueError("Source, version and at least one supplementary input required")
    changes, contracts = {}, {}
    if daily_factors:
        frame = pd.read_csv(daily_factors, index_col="date")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index))
        frame = frame.apply(pd.to_numeric, errors="raise")
        if (
            frame.index.has_duplicates
            or not frame.index.is_monotonic_increasing
            or not np.isfinite(frame).all().all()
        ):
            raise ValueError("Daily controls require finite values and unique sorted dates")
        if not bundle.industry_daily.index.isin(frame.index).all():
            raise ValueError("Daily factor controls do not cover every industry observation date")
        changes["factors_daily"] = frame
        contracts["factors_daily"] = dict(
            source=source,
            version=version,
            raw_sha256=file_hash(daily_factors),
            timing="same-day close information; not lagged investment predictor",
        )
    if demand_weights:
        raw = pd.read_csv(demand_weights)
        required = {"month", "known_at", *bundle.industry_daily.columns}
        if not required.issubset(raw):
            raise ValueError("Demand weights need month, known_at and the frozen industry columns")
        periods = pd.PeriodIndex(raw.month, freq="M")
        known = pd.to_datetime(raw.known_at, utc=True, format="mixed").dt.tz_convert(None)
        if (
            known.isna().any()
            or periods.has_duplicates
            or not periods.is_monotonic_increasing
            or (known.to_numpy() > periods.end_time.to_numpy()).any()
        ):
            raise ValueError(
                "Weights were unavailable at the declared month-end or labels duplicate"
            )
        weights = raw[list(bundle.industry_daily.columns)].apply(pd.to_numeric, errors="raise")
        if (
            not np.isfinite(weights).all().all()
            or (weights < 0).any().any()
            or not np.allclose(weights.sum(1), 1)
        ):
            raise ValueError("Demand weights must be finite nonnegative and sum to one")
        weights.index = periods
        changes["demand_weights_monthly"] = weights
        contracts["demand_weights_monthly"] = dict(
            source=source,
            version=version,
            raw_sha256=file_hash(demand_weights),
            known_at=raw.known_at.tolist(),
            timing="use at next month origin only; publication audit included",
        )
    manifest = {
        **bundle.manifest,
        "supplementary_inputs": {**bundle.manifest.get("supplementary_inputs", {}), **contracts},
    }
    save_public_bundle(replace(bundle, **changes, manifest=manifest), root)
    if separated:
        shutil.copy2(Path(data) / "separation_manifest.json", root / "separation_manifest.json")
        for item in bundle.separation_manifest["canonical_files"].values():
            shutil.copy2(Path(data) / item["filename"], root / item["filename"])
    return root / "manifest.json"
