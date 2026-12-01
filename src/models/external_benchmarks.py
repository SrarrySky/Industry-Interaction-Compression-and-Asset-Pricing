"""Audited original-factor imports, never renamed ad-hoc network proxies."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.runtime import file_hash


def load_external_benchmark(spec, *, latest_month=None):
    """Require a versioned method/data contract for DNI/DNR/CIV/liquidity imports.

    These factors can be supplied from an independently reproduced original
    method. Their identity is not inferred from a filename or a low correlation.
    Native original-method and matched-information results retain separate names.
    """
    required = {"file", "sha256", "method", "version", "source", "columns", "information_set"}
    if not required.issubset(spec):
        raise ValueError(f"External benchmark contract requires {sorted(required)}")
    path = Path(spec["file"])
    if file_hash(path) != spec["sha256"]:
        raise ValueError("External benchmark checksum changed")
    frame = pd.read_csv(path, engine="python")
    if not {"realized_month", *spec["columns"]}.issubset(frame):
        raise ValueError("Benchmark input schema differs from the method contract")
    frame.index = pd.PeriodIndex(frame.realized_month, freq="M")
    if frame.index.has_duplicates:
        raise ValueError("Duplicate benchmark realized month")
    if "fit_end" in frame:
        cutoffs = pd.PeriodIndex(frame.fit_end, freq="M")
        if (cutoffs >= frame.index).any():
            raise ValueError("Sequential benchmark fits used current/future returns")
    elif spec["information_set"] != "original_method_native_information":
        raise ValueError("Matched sequential benchmark needs fit_end provenance")
    values = frame[spec["columns"]].apply(pd.to_numeric, errors="raise")
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite benchmark realization")
    if latest_month is not None:
        values = values.loc[:latest_month]
    values.attrs["method_contract"] = json.loads(json.dumps(spec))
    return values
