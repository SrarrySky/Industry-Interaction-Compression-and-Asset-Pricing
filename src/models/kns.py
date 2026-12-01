"""KNS (2020) verified L2 formula, with an explicitly sequential adapter.

Source: author replication https://github.com/serhiykozak/SCS (regcov.m,
l2est.m, SCS_L2est.m). This independent mathematical implementation does not reproduce
their complete original data cleaning, L1 branch, cross-validation or tables.
The input must be actual donor characteristic portfolios for that comparison;
industry-only inputs remain an input-matched variant, labeled accordingly.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.runtime import write_json
from .pricing import euler_weight, monthly_frame, pricing_loss


def regularized_covariance(returns):
    """Implement the `regularized_covariance` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param returns: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    r = np.asarray(returns, float)
    if r.ndim != 2 or len(r) < 3 or not np.isfinite(r).all():
        raise ValueError("Complete finite T x N returns required")
    t, n = r.shape
    sample = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
    a = n / (n + t)
    return a * np.trace(sample) / n * np.eye(n) + (1 - a) * sample


def l2_coefficients(returns, kappa, frequency=12):
    """Author equations: X=regcov(R), lambda=freq tr(X)/(T kappa²)."""
    if kappa <= 0 or frequency <= 0:
        raise ValueError("Positive prior Sharpe scale and observation frequency required")
    r = np.asarray(returns, float)
    x = regularized_covariance(r)
    penalty = frequency * np.trace(x) / (len(r) * kappa**2)
    coefficients = np.linalg.solve(x + penalty * np.eye(r.shape[1]), r.mean(0))
    return coefficients, {
        "lambda": float(penalty),
        "kappa": float(kappa),
        "T": len(r),
        "N": r.shape[1],
        "covariance_trace": float(np.trace(x)),
    }


@dataclass
class KNSResult:
    """Structured record or service object for the KNSResult stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    sdf: pd.Series
    predictions: pd.DataFrame
    pricing_errors: pd.DataFrame
    euler_moments: pd.DataFrame
    coefficients: pd.DataFrame
    diagnostics: pd.DataFrame
    summary: dict

    def save(self, directory):
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param directory: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        for key in [
            "sdf",
            "predictions",
            "pricing_errors",
            "euler_moments",
            "coefficients",
            "diagnostics",
        ]:
            getattr(self, key).to_csv(path / f"{key}.csv", index_label="realized_month")
        write_json(path / "summary.json", self.summary)


def sequential_kns_l2(
    donor_portfolios,
    test_excess,
    market,
    rf,
    *,
    kappa=0.3,
    window=120,
    min_obs=96,
    evaluation_start=None,
    evaluation_end=None,
    input_kind="input_matched_variant",
    normalize_volatility=True,
):
    """Fit <=t, evaluate t+1, freeze kappa before Test; no Test-driven CV.

    Native mean-centered unconditionally market-orthogonalized L2 SDF is scaled
    by its past RF moment. Prediction uses past test-payoff covariances, never
    their means in estimating SDF parameters. Complete-case calendar windows
    and a fixed pre-evaluation payoff metric are explicit.
    """
    if input_kind not in {"donor_characteristic_portfolios", "input_matched_variant"}:
        raise ValueError("Declare the factor input type accurately")
    if window < min_obs or min_obs < 12:
        raise ValueError("Valid sequential window/minimum required")
    f = monthly_frame(donor_portfolios, "donor")
    r = monthly_frame(test_excess, "test")
    market = monthly_frame(market, "market")
    rf = monthly_frame(rf, "RF")
    idx = pd.period_range(
        min(f.index.min(), r.index.min()).to_period("M"),
        max(f.index.max(), r.index.max()).to_period("M"),
        freq="M",
    ).to_timestamp("M")
    f, r, market, rf = [v.reindex(idx) for v in [f, r, market, rf]]
    start = (
        pd.Timestamp(evaluation_start).to_period("M").to_timestamp("M")
        if evaluation_start
        else idx[min(window, len(idx) - 1)]
    )
    end = (
        pd.Timestamp(evaluation_end).to_period("M").to_timestamp("M") if evaluation_end else idx[-1]
    )
    evaluation = idx[(idx >= start) & (idx <= end)]
    sdf = pd.Series(np.nan, index=evaluation, name="sdf")
    predictions = pd.DataFrame(np.nan, index=evaluation, columns=r.columns)
    coefs = pd.DataFrame(np.nan, index=evaluation, columns=f.columns)
    diagnostics = []
    for month in evaluation:
        pos = idx.get_loc(month)
        past = idx[max(0, pos - window) : pos]
        sample = pd.concat(
            {"f": f.loc[past], "market": market.loc[past], "rf": rf.loc[past]},
            axis=1,
        ).dropna()
        if len(sample) < min_obs:
            continue
        factors = sample["f"].to_numpy()
        mkt = sample["market"].to_numpy().reshape(-1)
        riskfree = sample["rf"].to_numpy().reshape(-1)
        y = r.reindex(sample.index).to_numpy()
        design = np.column_stack([np.ones(len(mkt)), mkt])
        beta = np.linalg.lstsq(design, factors, rcond=None)[0][1]
        orthogonal = factors - mkt[:, None] * beta
        multiplier = np.ones(f.shape[1])
        if normalize_volatility:
            variance = orthogonal.std(0, ddof=1)
            if (variance <= 1e-12).any():
                continue
            multiplier = mkt.std(ddof=1) / variance
            orthogonal *= multiplier
        b, diag = l2_coefficients(orthogonal, kappa)
        market_variance = np.var(mkt, ddof=1)
        if market_variance <= 1e-15:
            continue
        bmarket = mkt.mean() / market_variance
        raw = 1 - (orthogonal - orthogonal.mean(0)) @ b - (mkt - mkt.mean()) * bmarket
        rf_anchor = np.mean(raw * (1 + riskfree))
        if rf_anchor <= 0:
            continue
        if not np.isfinite(f.loc[month]).all() or not np.isfinite(market.loc[month]):
            continue
        current = (f.loc[month].to_numpy() - market.loc[month] * beta) * multiplier
        sdf.loc[month] = (
            1 - (current - orthogonal.mean(0)) @ b - (market.loc[month] - mkt.mean()) * bmarket
        ) / rf_anchor
        cov = np.column_stack([orthogonal, mkt]) - np.r_[orthogonal.mean(0), mkt.mean()]
        forecast = np.full(y.shape[1], np.nan)
        for asset in range(y.shape[1]):
            legal = np.isfinite(y[:, asset])
            if legal.sum() >= min_obs:
                yy, cc = y[legal, asset], cov[legal]
                forecast[asset] = ((yy - yy.mean()) @ (cc - cc.mean(0)) / (len(yy) - 1)) @ np.r_[
                    b, bmarket
                ]
        predictions.loc[month] = forecast
        coefs.loc[month] = b
        diagnostics.append(
            dict(
                realized_month=month,
                fit_end=sample.index[-1],
                rf_anchor=rf_anchor,
                rf_training_error=np.mean(raw / rf_anchor * (1 + riskfree)) - 1,
                market_coefficient=bmarket,
                **diag,
            )
        )
    errors = r.loc[evaluation] - predictions
    moments = r.loc[evaluation].multiply(sdf, axis=0)
    moments["RF"] = sdf * (1 + rf.loc[evaluation]) - 1
    payoffs = r.copy()
    payoffs["RF"] = 1 + rf
    history = payoffs.loc[payoffs.index < start].dropna()
    complete = moments.dropna()
    distance = None
    if len(history) >= min_obs and len(complete):
        mean = complete.mean().to_numpy()
        weight = euler_weight(history.to_numpy())
        distance = float(np.sqrt(max(0, mean @ weight @ mean)))
    summary = {
        "method": "verified KNS L2 core; past-only sequential adapter",
        "original_method_replication": "core formula verified; full native pipeline/tables not reproduced",
        "input_kind": input_kind,
        "kappa_frozen": kappa,
        "pricing_loss_bps_month": pricing_loss(errors),
        "euler_distance": distance,
        "evaluation_months": len(errors.dropna()),
        "negative_sdf_share": float((sdf.dropna() < 0).mean()),
        "uncertainty": "generated data/parameter calibration pending",
        "differences": "past-only volatility normalization; supplied inputs; no L1/CV branch; RF anchor adapter",
    }
    return KNSResult(sdf, predictions, errors, moments, coefs, pd.DataFrame(diagnostics), summary)


def comparable_kns_result(native, template, test_excess, rf, *, state=None, config=None):
    """Evaluate the native fitted SDF under the exact common payoff tools/W0.

    Native parameter estimation remains separate; no FF beta, risk price or
    parameter estimate is copied into the KNS result.
    """
    from .pricing import PricingResult, _instruments, _payoffs

    index = template.pricing_errors.index
    test = monthly_frame(test_excess, "test").reindex(index)
    riskfree = monthly_frame(rf, "RF").reindex(index)
    lag = None
    if state is not None:
        q = monthly_frame(state, "state")
        calendar = pd.period_range(
            q.index.min().to_period("M"), q.index.max().to_period("M"), freq="M"
        ).to_timestamp("M")
        lag = q.reindex(calendar).shift(1).reindex(index)
    z = _instruments(index, lag)
    sdf = native.sdf.reindex(index)
    moments = _payoffs(test, riskfree, z).multiply(sdf, axis=0)
    for instrument in z:
        moments[f"rf:{instrument}"] -= z[instrument]
    moments.loc[~np.isfinite(moments).all(axis=1)] = np.nan
    weight = template.evaluation_weight.copy()
    if not weight.columns.equals(moments.columns):
        raise ValueError("KNS comparison tools differ from the declared common payoff tools")
    mean = moments.dropna().mean().to_numpy()
    distance = (
        float(np.sqrt(max(0, mean @ weight.to_numpy() @ mean)))
        if np.isfinite(mean).all() and np.isfinite(weight.to_numpy()).all()
        else None
    )
    errors = native.pricing_errors.reindex(index)
    diagnostics = pd.DataFrame(index=index)
    finite = np.isfinite(errors).all(axis=1)
    diagnostics["origin_month"] = index - pd.offsets.MonthEnd(1)
    for field in ("beta_test_ok", "beta_donor_ok", "donor_price_ok", "pricing_ok"):
        diagnostics[field] = finite
    for field in ("sdf_history_ok", "sdf_design_ok", "euler_ok"):
        diagnostics[field] = np.isfinite(moments).all(axis=1)
    diagnostics["n_assets_required"] = test.shape[1]
    diagnostics["n_assets_valid_prediction"] = native.predictions.reindex(index).notna().sum(axis=1)
    diagnostics["n_assets_valid_return"] = test.notna().sum(axis=1)
    diagnostics["w0_available"] = np.isfinite(weight.to_numpy()).all()
    diagnostics["fmb_status"] = "not_part_of_native_KNS_estimator"
    diagnostics["sdf_fit_status"] = np.where(sdf.notna(), "fitted", "unavailable")
    empty = pd.DataFrame(index=index)
    betas = pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["month", "asset"]))
    summary = dict(
        pricing_loss_bps_month=pricing_loss(errors),
        realized_forecast_rmse_bps_month=(
            float(np.sqrt(np.mean(errors.to_numpy()[np.isfinite(errors.to_numpy())] ** 2)) * 1e4)
            if np.isfinite(errors.to_numpy()).any()
            else None
        ),
        euler_hj_type_distance=distance,
        pricing_n_common_months=int(finite.sum()),
        euler_n_common_months=len(moments.dropna()),
        sdf_negative_share=float((sdf.dropna() < 0).mean()),
        method=native.summary["method"],
        native_method_scope=native.summary,
        inference_scope="conditional_on_saved_predictions_excludes_upstream_selection",
    )
    return PricingResult(
        native.predictions.reindex(index),
        errors,
        moments,
        empty.copy(),
        empty.copy(),
        sdf,
        native.coefficients.reindex(index),
        diagnostics,
        empty.copy(),
        betas,
        weight,
        pd.DataFrame(),
        summary,
        # ``template`` may have been reconstructed from an on-disk pricing
        # summary, in which case its config is a SimpleNamespace rather than
        # the PricingConfig dataclass required by PricingResult.save().  The
        # current pipeline config is authoritative for this newly constructed
        # comparison result.
        config if config is not None else template.config,
        test,
        riskfree,
    )
