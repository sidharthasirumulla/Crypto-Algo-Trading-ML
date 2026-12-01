"""Data download & storage.

Sources
-------
* Binance spot hourly klines  - bulk monthly zips from data.binance.vision, then REST for the tail
* Binance USD-M futures funding rates (8h)                       - REST, incremental
* Crypto Fear & Greed index (alternative.me, daily)               - REST
* ``synthetic`` generator for offline development / CI (NOT real market data)

Everything is *incremental*: each symbol is stored in its own file and only bars newer
than the last stored timestamp are requested on later runs.
"""
from __future__ import annotations

import io
import logging
import os
import time
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from . import config as C
from . import store

log = logging.getLogger(__name__)

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
KEEP = ["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_quote"]
# Base URLs can be overridden for regions where api.binance.com is blocked (HTTP 451), e.g.
#   BINANCE_API_BASE=https://data-api.binance.vision   (public market-data mirror; spot klines only)
BINANCE_API_BASE = os.getenv("BINANCE_API_BASE", "https://api.binance.com").rstrip("/")
BINANCE_FAPI_BASE = os.getenv("BINANCE_FAPI_BASE", "https://fapi.binance.com").rstrip("/")
BULK_URL = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{itv}/{sym}-{itv}-{ym}.zip"
REST_KLINES = f"{BINANCE_API_BASE}/api/v3/klines"
REST_FUNDING = f"{BINANCE_FAPI_BASE}/fapi/v1/fundingRate"
FNG_URL = "https://api.alternative.me/fng/?limit=0&format=json"
HOUR_MS = 3_600_000

_session = requests.Session()


def _get(url: str, params: dict | None = None, retries: int = 4, **kw):
    for i in range(retries):
        try:
            r = _session.get(url, params=params, timeout=30, **kw)
            if r.status_code == 429:  # rate limited
                time.sleep(5 * (i + 1))
                continue
            return r
        except requests.RequestException as e:  # network hiccup -> back off
            log.warning("GET %s failed (%s), retry %d", url, e, i + 1)
            time.sleep(2 ** i)
    return None


# ------------------------------------------------------------------ helpers
def _to_ts(ms: pd.Series) -> pd.Series:
    ms = pd.to_numeric(ms)
    ms = ms.where(ms < 1e14, ms // 1000)  # Binance bulk files switched to microseconds in 2025
    # force ns resolution: pandas 3 may return ms/us dtypes, which breaks merge_asof against other frames
    return pd.to_datetime(ms, unit="ms").astype("datetime64[ns]")


def _clean_klines(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = _to_ts(df["open_time"])
    for c in KEEP[1:]:
        df[c] = pd.to_numeric(df[c])
    return (df[KEEP].drop_duplicates("ts").sort_values("ts").reset_index(drop=True))


def month_list(start: str, end: pd.Timestamp) -> list[str]:
    """Completed months from ``start`` (YYYY-MM) up to the month before ``end``."""
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end - pd.offsets.MonthBegin(1), freq="M")]


# ------------------------------------------------------------------ klines
def download_month(sym: str, ym: str) -> pd.DataFrame | None:
    r = _get(BULK_URL.format(sym=sym, itv=C.INTERVAL, ym=ym))
    if r is None or r.status_code != 200:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=KLINE_COLS)
    return _clean_klines(df)


def fetch_rest_klines(sym: str, start_ms: int) -> pd.DataFrame:
    """Page through the REST API (1000 bars per call) from ``start_ms`` to now."""
    out, cur = [], start_ms
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    while cur < now_ms:
        r = _get(REST_KLINES, {"symbol": sym, "interval": C.INTERVAL, "startTime": cur, "limit": 1000})
        if r is None or r.status_code != 200 or not r.json():
            break
        rows = r.json()
        out.append(pd.DataFrame(rows, columns=KLINE_COLS))
        cur = rows[-1][0] + HOUR_MS
        if len(rows) < 1000:
            break
        time.sleep(0.1)
    if not out:
        return pd.DataFrame(columns=KEEP)
    df = _clean_klines(pd.concat(out))
    # drop the still-forming candle: only closed bars are allowed into the dataset
    return df[df["ts"] + pd.Timedelta(hours=1) <= pd.Timestamp.now("UTC").tz_localize(None)]


def update_symbol(sym: str) -> pd.DataFrame:
    """Incrementally update one symbol. Returns the full stored frame."""
    p = store.path(C.RAW_DIR / "klines", sym)
    old = store.read(p)
    parts = [] if old is None else [old]
    if old is None:
        now = pd.Timestamp.now("UTC").tz_localize(None)
        for ym in month_list(C.START_MONTH, now):
            m = download_month(sym, ym)
            if m is not None:
                parts.append(m)
        last = pd.concat(parts)["ts"].max() if parts else pd.Timestamp(C.START_MONTH + "-01")
    else:
        last = old["ts"].max()
    start_ms = int((last + pd.Timedelta(hours=1)).timestamp() * 1000) if parts else int(last.timestamp() * 1000)
    new = fetch_rest_klines(sym, start_ms)
    if len(new):
        parts.append(new)
    if not parts:
        log.warning("%s: no data", sym)
        return pd.DataFrame(columns=KEEP)
    df = pd.concat(parts).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    store.write(df, p)
    log.info("%s: %d bars (last %s)", sym, len(df), df["ts"].max())
    return df


# ------------------------------------------------------------------ alternative data
def update_funding(sym: str) -> pd.DataFrame | None:
    p = store.path(C.RAW_DIR / "funding", sym)
    old = store.read(p)
    start = int(pd.Timestamp(C.START_MONTH + "-01").timestamp() * 1000) if old is None else \
        int(old["ts"].max().timestamp() * 1000) + 1
    out = []
    while True:
        r = _get(REST_FUNDING, {"symbol": sym, "startTime": start, "limit": 1000})
        if r is None or r.status_code != 200 or not r.json():
            break
        rows = r.json()
        out.append(pd.DataFrame(rows))
        start = rows[-1]["fundingTime"] + 1
        if len(rows) < 1000:
            break
    if not out:
        return old
    new = pd.concat(out)
    new = pd.DataFrame({"ts": pd.to_datetime(new["fundingTime"], unit="ms").dt.floor("h").astype("datetime64[ns]"),
                        "funding_rate": new["fundingRate"].astype(float)})
    df = pd.concat([old, new]) if old is not None else new
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    store.write(df, p)
    return df


def update_fear_greed() -> pd.DataFrame | None:
    p = store.path(C.RAW_DIR, "fear_greed")
    r = _get(FNG_URL)
    if r is None or r.status_code != 200:
        return store.read(p)
    d = pd.DataFrame(r.json()["data"])
    df = pd.DataFrame({"ts": pd.to_datetime(d["timestamp"].astype(int), unit="s").astype("datetime64[ns]"),
                       "fng": d["value"].astype(float)}).sort_values("ts").reset_index(drop=True)
    store.write(df, p)
    return df


# ------------------------------------------------------------------ synthetic data
def make_synthetic(n_symbols: int = 10, days: int = 900, seed: int = C.SEED) -> None:
    """Write fake klines/funding/F&G files so the whole pipeline can run offline.

    The generator hides a *weak* mean-reversion + volume signal so the models have
    something to find. Results on it say NOTHING about real markets - it's a smoke test.
    """
    rng = np.random.default_rng(seed)
    n = days * 24
    ts = pd.date_range(end=pd.Timestamp.now("UTC").tz_localize(None).floor("h") - pd.Timedelta(hours=1),
                       periods=n, freq="h")
    vol_regime = np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.3 - 0.3 * np.arange(n) / n)
    vol_regime = 0.004 * vol_regime / vol_regime.mean()
    mkt = rng.normal(0, 1, n) * vol_regime
    syms = C.SYMBOLS[:n_symbols]
    for s_i, sym in enumerate(syms):
        beta = 1.0 if sym == C.MARKET_SYMBOL else rng.uniform(0.7, 1.4)
        idio_vol = rng.uniform(0.003, 0.008)
        r = np.zeros(n)
        eps = rng.normal(0, 1, n) * idio_vol * (vol_regime / vol_regime.mean())
        for t in range(1, n):
            lo = max(0, t - 24)
            r[t] = beta * mkt[t] + eps[t] - 0.01 * r[lo:t].sum() * 0.5  # weak 24h mean reversion
        close = 100 * rng.uniform(0.5, 20) * np.exp(np.cumsum(r))
        open_ = np.r_[close[0], close[:-1]]
        spread = np.abs(rng.normal(0, 1, n)) * idio_vol * 0.8
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        qv = rng.lognormal(15, 0.5, n) * (1 + 40 * np.abs(r))
        df = pd.DataFrame({"ts": ts, "open": open_, "high": high, "low": low, "close": close,
                           "volume": qv / close, "quote_volume": qv,
                           "trades": (qv / 800).astype(int) + 1,
                           "taker_buy_quote": qv * np.clip(0.5 + 8 * r + rng.normal(0, 0.05, n), 0.05, 0.95)})
        store.write(df, store.path(C.RAW_DIR / "klines", sym))
        f_ts = ts[ts.hour % 8 == 0]
        fr = 0.0001 + 0.02 * pd.Series(mkt, index=ts).rolling(24, min_periods=1).sum().reindex(f_ts).values \
            + rng.normal(0, 0.00005, len(f_ts))
        store.write(pd.DataFrame({"ts": f_ts, "funding_rate": fr}), store.path(C.RAW_DIR / "funding", sym))
    d_ts = pd.date_range(ts[0].floor("D"), ts[-1].floor("D"), freq="D")
    fng = np.clip(50 + np.cumsum(rng.normal(0, 3, len(d_ts))), 5, 95)
    store.write(pd.DataFrame({"ts": d_ts, "fng": fng}), store.path(C.RAW_DIR, "fear_greed"))
    log.info("synthetic data written for %d symbols, %d hourly bars each", len(syms), n)


# ------------------------------------------------------------------ orchestration
def download_all(symbols: list[str] | None = None) -> None:
    """Incrementally refresh every raw source."""
    symbols = symbols or C.SYMBOLS
    update_fear_greed()
    for s in symbols:
        update_symbol(s)
        update_funding(s)  # silently skipped for pairs without a perpetual contract


def load_panel(since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Combine all raw sources into ONE long table: one row per (symbol, hour).

    Funding (8h) and Fear&Greed (daily) are joined as-of, i.e. each hourly bar only sees the
    latest value that was *already published* at that time -> no look-ahead.
    """
    frames = []
    kdir = C.RAW_DIR / "klines"
    for p in sorted(kdir.glob(f"*{store.EXT}")):
        sym = p.name.removesuffix(store.EXT)
        k = store.read(p)
        if since is not None:
            k = k[k["ts"] >= since]
        if k.empty:
            continue
        k = k.assign(symbol=sym).sort_values("ts")
        f = store.read(store.path(C.RAW_DIR / "funding", sym))
        if f is not None:
            k = pd.merge_asof(k, f.sort_values("ts"), on="ts", direction="backward")
        else:
            k["funding_rate"] = np.nan
        frames.append(k)
    if not frames:
        raise FileNotFoundError("No raw data found. Run `python -m src.pipeline download` first.")
    panel = pd.concat(frames, ignore_index=True).sort_values(["ts", "symbol"])
    fng = store.read(store.path(C.RAW_DIR, "fear_greed"))
    if fng is not None:
        # a daily value stamped 00:00 is only known by the END of that day -> shift by 1 day
        fng = fng.assign(ts=fng["ts"] + pd.Timedelta(days=1)).sort_values("ts")
        panel = pd.merge_asof(panel, fng, on="ts", direction="backward")
    else:
        panel["fng"] = np.nan
    return panel.reset_index(drop=True)
