"""Candidate-calendar support, state balance and public-calendar placebo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.pricing import pricing_loss


def state_balance(candidate_states, included_months):
    """Implement the `state_balance` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param candidate_states: Input argument used by this operation.
    :param included_months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if candidate_states.index.has_duplicates:
        raise ValueError("Support states require one origin-known row per month")
    selected = candidate_states.index.isin(included_months)
    rows = []
    for column in candidate_states:
        values = pd.to_numeric(candidate_states[column], errors="raise")
        a, b = values[selected].dropna(), values[~selected].dropna()
        variance = (a.var() + b.var()) / 2
        standardized = ((a.mean() - b.mean()) / np.sqrt(variance)) if variance > 0 else np.nan
        rows.append(
            dict(
                state=column,
                included_n=len(a),
                excluded_n=len(b),
                included_mean=a.mean(),
                excluded_mean=b.mean(),
                standardized_mean_difference=standardized,
                included_q10=a.quantile(0.1),
                included_q90=a.quantile(0.9),
                excluded_q10=b.quantile(0.1),
                excluded_q90=b.quantile(0.9),
            )
        )
    return pd.DataFrame(rows)


def calendar_placebo(public_errors, separated_months):
    """Implement the `calendar_placebo` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param public_errors: Input argument used by this operation.
    :param separated_months: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    restricted = public_errors.reindex(separated_months)
    return dict(
        public_full_loss=pricing_loss(public_errors),
        public_restricted_loss=pricing_loss(restricted),
        full_months=len(public_errors.dropna()),
        restricted_months=len(restricted.dropna()),
        scope="calendar composition diagnostic; does not impute missing S returns",
    )
