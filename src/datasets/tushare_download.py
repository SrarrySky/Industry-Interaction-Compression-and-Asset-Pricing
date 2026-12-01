"""Resumable, paginated raw downloads for the China experiment (no credentials on disk)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from ..core.runtime import file_hash, write_json
from .data import _atomic_bytes, _tushare_pro

FIELDS = {
    "stock_basic": "ts_code,name,industry,market,list_date,delist_date,list_status,exchange",
    "trade_cal": "exchange,cal_date,is_open",
    "daily": "ts_code,trade_date,close,pre_close,pct_chg",
    "adj_factor": "ts_code,trade_date,adj_factor",
    "daily_basic": "ts_code,trade_date,total_mv",
    "balancesheet": "ts_code,ann_date,f_ann_date,end_date,report_type,total_hldr_eqy_exc_min_int",
    "index_member_all": "l1_code,l1_name,l2_code,l2_name,l3_code,l3_name,ts_code,in_date,out_date,is_new",
    "shibor": "date,on,1m",
    "suspend_d": "ts_code,trade_date,suspend_timing,suspend_type",
}

QUALITY_FIELDS = {
    "trade_cal": ("exchange", "cal_date", "is_open"),
    "daily": ("ts_code", "trade_date", "close"),
    "adj_factor": ("ts_code", "trade_date", "adj_factor"),
    "daily_basic": ("ts_code", "trade_date", "total_mv"),
    "shibor": ("date", "1m"),
}


def response_missing_rate(frame, fields):
    """Return missing-cell share for fields that should be populated.

    Empty/None responses and absent required columns are treated as 100% missing.
    Provider fields that are structurally nullable are deliberately omitted from
    ``QUALITY_FIELDS`` so they do not trigger pointless retries.
    """
    if frame is None or frame.empty or not fields or not set(fields).issubset(frame.columns):
        return 1.0
    selected = frame.loc[:, list(fields)]
    missing = selected.isna()
    for column in selected.select_dtypes(include=["object", "string"]):
        missing[column] |= selected[column].astype("string").str.strip().eq("")
    return float(missing.to_numpy().mean())


class CachedTushare:
    """Structured record or service object for the CachedTushare stage.

    The object keeps numerical outputs and provenance explicit so downstream
    analysis can distinguish unavailable evidence from a failed computation.
    """
    def __init__(
        self,
        pro,
        directory,
        *,
        pause=1.3,
        retries=3,
        page_size=5000,
        missing_threshold=0.20,
        quality_retries=3,
    ):
        """Initialize the object with validated protocol state.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param pro: Input argument used by this operation.
        :param directory: Input argument used by this operation.
        :param pause: Input argument used by this operation.
        :param retries: Input argument used by this operation.
        :param page_size: Input argument used by this operation.
        :param missing_threshold: Input argument used by this operation.
        :param quality_retries: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        if (
            pause < 0
            or retries < 0
            or quality_retries < 0
            or not 1 <= page_size <= 5000
            or not 0 <= missing_threshold <= 1
        ):
            raise ValueError("Invalid pause/retries/page_size/quality settings")
        self.pro, self.directory = pro, Path(directory)
        self.pause, self.retries, self.page_size = pause, retries, page_size
        self.missing_threshold, self.quality_retries = missing_threshold, quality_retries
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records = {}

    def fetch(self, endpoint, *, require_nonempty=False, quality_fields=None, **params):
        """Implement the `fetch` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param endpoint: Input argument used by this operation.
        :param require_nonempty: Input argument used by this operation.
        :param quality_fields: Input argument used by this operation.
        :param params: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        quality_fields = tuple(quality_fields or ())
        size = min(
            self.page_size,
            2000 if endpoint in {"balancesheet", "index_member_all", "shibor"} else 5000,
        )
        frames, seen = [], set()
        offset = 0
        while True:
            request = {
                "endpoint": endpoint,
                "params": params,
                "offset": offset,
                "limit": size,
                "fields": FIELDS[endpoint],
            }
            path = None
            for metadata in self.directory.glob(f"{endpoint}_*.json"):
                record = json.loads(metadata.read_text(encoding="utf-8"))
                if record.get("request") == request:
                    path = metadata.with_suffix(".csv")
                    break
            if path is None:
                serial = 0
                path = self.directory / f"{endpoint}_request_{serial:06d}.csv"
                while path.exists() or path.with_suffix(".json").exists():
                    serial += 1
                    path = self.directory / f"{endpoint}_request_{serial:06d}.csv"
            meta = path.with_suffix(".json")
            use_cache = path.exists() and meta.exists()
            if use_cache:
                record = json.loads(meta.read_text(encoding="utf-8"))
                if file_hash(path) != record["sha256"] or record["request"] != request:
                    raise ValueError(f"Raw request cache changed: {path.name}")
                frame = pd.read_csv(path, dtype=str)
                rate = response_missing_rate(frame, quality_fields)
                quality_problem = (offset == 0 and require_nonempty and frame.empty) or (
                    not frame.empty and quality_fields and rate > self.missing_threshold
                )
                stable = record.get("quality", {}).get("classification") == (
                    "stable_provider_missingness"
                )
                # Old high-missing caches have no completed quality audit. Re-query
                # them; stable audited provider missingness is reused as evidence.
                if quality_problem and not stable:
                    use_cache = False
            if not use_cache:
                network_failures = 0
                quality_retries_used = 0
                rates = []
                response_hashes = []
                response_rows = []
                api_calls = 0
                while True:
                    try:
                        api_calls += 1
                        frame = getattr(self.pro, endpoint)(
                            **params, fields=FIELDS[endpoint], offset=offset, limit=size
                        )
                    except Exception:
                        if network_failures == self.retries:
                            raise RuntimeError(
                                f"Tushare {endpoint} request failed after retries; "
                                f"check permissions/rate limit for params={params}"
                            ) from None
                        network_failures += 1
                        time.sleep(min(60, self.pause * 2**network_failures))
                        continue
                    finally:
                        if self.pause:
                            time.sleep(self.pause)
                    if frame is None or frame.empty:
                        frame = pd.DataFrame(columns=FIELDS[endpoint].split(","))
                    missing = set(FIELDS[endpoint].split(",")) - set(frame.columns)
                    if missing:
                        raise ValueError(f"{endpoint} missing requested fields: {sorted(missing)}")
                    rate = response_missing_rate(frame, quality_fields)
                    if quality_fields or (offset == 0 and require_nonempty):
                        rates.append(rate)
                        response_hashes.append(
                            hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
                        )
                        response_rows.append(len(frame))
                    quality_problem = (offset == 0 and require_nonempty and frame.empty) or (
                        not frame.empty and quality_fields and rate > self.missing_threshold
                    )
                    if not quality_problem:
                        classification = "passed"
                        break
                    if quality_retries_used < self.quality_retries:
                        quality_retries_used += 1
                        time.sleep(min(60, self.pause * 2**quality_retries_used))
                        continue
                    if max(rates) - min(rates) <= 1e-12:
                        classification = "stable_provider_missingness"
                        break
                    raise RuntimeError(
                        f"Tushare {endpoint} missing-rate audit remained unstable after "
                        f"{self.quality_retries} re-requests: rates={rates}, params={params}"
                    )
                if frame.empty:
                    frame = pd.DataFrame(columns=FIELDS[endpoint].split(","))
                _atomic_bytes(path, frame.to_csv(index=False).encode("utf-8"))
                record = {
                    "request": request,
                    "sha256": file_hash(path),
                    "rows": len(frame),
                    "quality": {
                        "fields": list(quality_fields),
                        "missing_threshold": self.missing_threshold,
                        "missing_rate": rate,
                        "attempt_missing_rates": rates or [rate],
                        "attempt_response_hashes": response_hashes,
                        "attempt_rows": response_rows,
                        "classification": classification,
                        "api_calls": api_calls,
                    },
                }
                write_json(meta, record)
                frame = pd.read_csv(path, dtype=str)
            self.records[path.name] = record
            if len(frame):
                signature = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
                if signature in seen:
                    raise RuntimeError(f"{endpoint} repeated a page; provider may ignore offset")
                seen.add(signature)
                frames.append(frame)
            if len(frame) < size:
                break
            offset += size
        return pd.concat(frames, ignore_index=True) if frames else frame


def download_china(config, *, pro=None):
    """Implement the `download_china` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param config: Input argument used by this operation.
    :param pro: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    cfg = config["china"]
    start, end = cfg["download_start"].replace("-", ""), cfg["end"].replace("-", "")
    if start > end or pd.Timestamp(end) >= pd.Timestamp.today().normalize():
        raise ValueError("Download bounds must end before today (use completed historical months)")
    directory = Path(cfg["raw"])
    client = CachedTushare(
        pro if pro is not None else _tushare_pro(cfg.get("token_env", "TUSHARE_TOKEN")),
        directory / "requests",
        pause=cfg.get("request_pause", 1.3),
        retries=cfg.get("retries", 3),
        page_size=cfg.get("page_size", 5000),
        missing_threshold=cfg.get("quality_missing_threshold", 0.20),
        quality_retries=cfg.get("quality_retries", 3),
    )
    files = {}

    def save(name, frames):
        """Save the declared artifact without altering its scientific contents.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param name: Input argument used by this operation.
        :param frames: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        path = directory / f"{name}.csv"
        # Iterate partitions; never concatenate the full multi-year daily history.
        temporary = path.with_suffix(".csv.partial")
        count = 0
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            for i, frame in enumerate(frames):
                frame.to_csv(stream, index=False, header=i == 0)
                count += len(frame)
                if i % 100 == 0:
                    print(f"{name}: partition {i + 1}; rows={count}", flush=True)
        temporary.replace(path)
        files[name] = {"filename": path.name, "sha256": file_hash(path), "rows": count}

    stock = pd.concat(
        [client.fetch("stock_basic", list_status=status) for status in ("L", "D", "P", "G", "UN")]
    )
    stock = stock.drop_duplicates("ts_code").sort_values("ts_code")
    save("stock_basic", [stock])
    calendars = [
        client.fetch(
            "trade_cal",
            quality_fields=QUALITY_FIELDS["trade_cal"],
            exchange="SSE",
            start_date=f"{y}0101",
            end_date=f"{y}1231",
        )
        for y in range(int(start[:4]), int(end[:4]) + 1)
    ]
    calendar = pd.concat(calendars).drop_duplicates("cal_date").sort_values("cal_date")
    calendar = calendar.loc[calendar.cal_date.between(start, end)]
    dates = calendar.loc[calendar.is_open.eq("1"), "cal_date"].tolist()
    if not dates:
        raise ValueError("No open dates in Tushare calendar")
    save("trade_cal", [calendar])
    for endpoint in ("daily", "adj_factor", "daily_basic"):

        def partitions(endpoint=endpoint):
            """Implement the `partitions` step of the registered research protocol.

            The routine preserves explicit chronology, missingness, and provenance;
            it does not silently impute unavailable evidence or promote diagnostics to claims.
            :param endpoint: Input argument used by this operation.
            :return: Result produced by this operation.
            """
            for date in dates:
                frame = client.fetch(
                    endpoint,
                    trade_date=date,
                    require_nonempty=True,
                    quality_fields=QUALITY_FIELDS[endpoint],
                )
                # A stable 100% rate is evidence of provider-side absence rather
                # than a transient outage, but it is still unusable for the
                # canonical return join and therefore stops the pipeline.
                if frame.empty:
                    raise ValueError(
                        f"Stable empty {endpoint} response on open date {date}; "
                        "not classified as a transient service anomaly"
                    )
                yield frame

        save(endpoint, partitions())
    save("suspend_d", (client.fetch("suspend_d", trade_date=date) for date in dates))
    # Ordinary balancesheet requires ts_code; avoids requiring balancesheet_vip.
    from .ashare import board_of

    codes = [code for code in stock.ts_code if board_of(code) in cfg["boards"]]
    save(
        "balancesheet",
        (
            client.fetch(
                "balancesheet", ts_code=code, start_date=start, end_date=end, report_type="1"
            )
            for code in codes
        ),
    )
    save(
        "index_member_all",
        (
            client.fetch("index_member_all", ts_code=code, is_new=new)
            for code in codes
            for new in ("N", "Y")
        ),
    )
    save(
        "shibor",
        (
            client.fetch(
                "shibor",
                quality_fields=QUALITY_FIELDS["shibor"],
                start_date=f"{year}0101",
                end_date=f"{year}1231",
            )
            for year in range(int(start[:4]) - 1, int(end[:4]) + 1)
        ),
    )
    manifest = {
        "schema_version": 1,
        "market": "China A-share",
        "start": start,
        "end": end,
        "files": files,
        "requests": client.records,
        "classification_publication": "in_date is a proxy, not a release vintage",
    }
    write_json(directory / "china_download_manifest.json", manifest)
    return directory / "china_download_manifest.json"
