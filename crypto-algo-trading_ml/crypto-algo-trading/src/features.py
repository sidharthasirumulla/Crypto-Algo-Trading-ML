"""Feature engineering (all features use ONLY information available at the close of bar t).

Feature groups
--------------
NUMERIC (36): returns, volatility, oscillators, volume/flow, range/candle shape,
              distance to 30d extremes, BTC market factor, F&G, funding, cross-sectional ranks
DUMMIES (48): hour-of-day, day-of-week, weekend, volatility regime, RSI zone,
               F&G zone, 24h-return bin, funding sign
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import store

H = C.HORIZON_H

NUMERIC = [
    # returns
    "ret_1h", "ret_4h", "ret_12h", "ret_24h", "ret_72h", "ret_168h",
    # volatility
    "vol_24h", "vol_168h", "vol_ratio", "atr_pct",
    # oscillators / trend
    "rsi_14", "macd_hist", "bb_pos",
    # volume & order flow
    "vol_z_24", "vol_z_168", "trades_z_24", "taker_ratio", "taker_ratio_24", "log_dollar_vol_24",
    # candle shape
    "range_pct", "body_pct", "upper_wick", "lower_wick",
    # position inside 30-day range
    "dist_high_30d", "dist_low_30d",
    # market factor (BTC)
    "btc_ret_1h", "btc_ret_24h", "btc_vol_24h", "rel_btc_24h", "corr_btc_168",
    # alternative data
    "fng", "fng_chg_7d", "funding_rate", "funding_24h_mean",
    # cross-sectional
    "xs_rank_ret_24h", "xs_rank_volume",
]

_VOL_REG = ["low", "mid", "high"]
_RSI_ZONE = ["oversold", "neutral", "overbought"]
_FNG_ZONE = ["fear", "neutral", "greed"]
_RET_BIN = ["crash", "down", "flat", "up", "pump"]
_FUND = ["neg", "pos"]

DUMMIES = (
    [f"hour_{h}" for h in range(24)] + [f"dow_{d}" for d in range(7)] + ["is_weekend"]
    + [f"volreg_{v}" for v in _VOL_REG] + [f"rsi_{z}" for z in _RSI_ZONE]
    + [f"fng_{z}" for z in _FNG_ZONE] + [f"ret24_{b}" for b in _RET_BIN] + [f"fund_{f}" for f in _FUND]
)
ALL_FEATURES = NUMERIC + DUMMIES
BASE_COLS = ["ts", "symbol", "open", "high", "low", "close"]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _symbol_features(g: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("ts").reset_index(drop=True)
    c, o, h, l = g["close"], g["open"], g["high"], g["low"]
    out = g[BASE_COLS].copy()

    r1 = c.pct_change()
    for n in (1, 4, 12, 24, 72, 168):
        out[f"ret_{n}h"] = c.pct_change(n)
    out["vol_24h"] = r1.rolling(24).std()
    out["vol_168h"] = r1.rolling(168).std()
    out["vol_ratio"] = out["vol_24h"] / out["vol_168h"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c

    out["rsi_14"] = _rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    out["bb_pos"] = (c - ma20) / (2 * sd20)

    qv, tb, tr_n = g["quote_volume"], g["taker_buy_quote"], g["trades"]
    for w in (24, 168):
        out[f"vol_z_{w}"] = (qv - qv.rolling(w).mean()) / qv.rolling(w).std()
    out["trades_z_24"] = (tr_n - tr_n.rolling(24).mean()) / tr_n.rolling(24).std()
    out["taker_ratio"] = tb / qv
    out["taker_ratio_24"] = tb.rolling(24).sum() / qv.rolling(24).sum()
    out["log_dollar_vol_24"] = np.log1p(qv.rolling(24).sum())

    out["range_pct"] = (h - l) / c
    out["body_pct"] = (c - o) / o
    out["upper_wick"] = (h - np.maximum(o, c)) / c
    out["lower_wick"] = (np.minimum(o, c) - l) / c
    out["dist_high_30d"] = c / h.rolling(720, min_periods=720).max() - 1
    out["dist_low_30d"] = c / l.rolling(720, min_periods=720).min() - 1

    m = out[["ts"]].merge(btc, on="ts", how="left")
    out["btc_ret_1h"], out["btc_ret_24h"], out["btc_vol_24h"] = m["btc_ret_1h"], m["btc_ret_24h"], m["btc_vol_24h"]
    out["rel_btc_24h"] = out["ret_24h"] - out["btc_ret_24h"]
    out["corr_btc_168"] = r1.rolling(168).corr(m["btc_ret_1h"])

    out["fng"] = g["fng"].fillna(50.0)
    out["fng_chg_7d"] = out["fng"] - out["fng"].shift(168)
    fr = g["funding_rate"]
    out["funding_rate"] = fr.ffill().fillna(0.0)
    out["funding_24h_mean"] = out["funding_rate"].rolling(24, min_periods=1).mean()

    out["volume_raw"] = qv  # kept only for the cross-sectional rank below
    # target: robust to missing bars (looks up price exactly H hours ahead by timestamp)
    fut = pd.Series(c.values, index=g["ts"]).reindex(g["ts"] + pd.Timedelta(hours=H)).values
    out[C.TO_PREDICT_REG] = fut / c.values - 1
    return out


def _btc_frame(panel: pd.DataFrame) -> pd.DataFrame:
    b = panel[panel["symbol"] == C.MARKET_SYMBOL].sort_values("ts")
    r1 = b["close"].pct_change()
    return pd.DataFrame({"ts": b["ts"].values, "btc_ret_1h": r1.values,
                         "btc_ret_24h": b["close"].pct_change(24).values,
                         "btc_vol_24h": r1.rolling(24).std().values})


def _add_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Binned / categorical features with FIXED category sets so columns never drift between runs."""
    d = {}
    hour, dow = df["ts"].dt.hour, df["ts"].dt.dayofweek
    for h in range(24):
        d[f"hour_{h}"] = (hour == h)
    for k in range(7):
        d[f"dow_{k}"] = (dow == k)
    d["is_weekend"] = dow >= 5
    vr = df["vol_ratio"]
    for name, mask in zip(_VOL_REG, [vr < 0.8, (vr >= 0.8) & (vr <= 1.25), vr > 1.25]):
        d[f"volreg_{name}"] = mask
    rsi = df["rsi_14"]
    for name, mask in zip(_RSI_ZONE, [rsi < 30, (rsi >= 30) & (rsi <= 70), rsi > 70]):
        d[f"rsi_{name}"] = mask
    f = df["fng"]
    for name, mask in zip(_FNG_ZONE, [f < 25, (f >= 25) & (f <= 75), f > 75]):
        d[f"fng_{name}"] = mask
    r = df["ret_24h"]
    edges = [-np.inf, -0.08, -0.02, 0.02, 0.08, np.inf]
    for name, lo, hi in zip(_RET_BIN, edges[:-1], edges[1:]):
        d[f"ret24_{name}"] = (r > lo) & (r <= hi)
    d["fund_neg"], d["fund_pos"] = df["funding_rate"] < 0, df["funding_rate"] >= 0
    return pd.concat([df, pd.DataFrame(d, index=df.index).astype("int8")], axis=1)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """panel (long, one row per symbol-hour) -> feature table. Rows near the end keep NaN targets."""
    btc = _btc_frame(panel)
    parts = [_symbol_features(g, btc) for _, g in panel.groupby("symbol", sort=False)]
    df = pd.concat(parts, ignore_index=True)
    grp = df.groupby("ts")
    df["xs_rank_ret_24h"] = grp["ret_24h"].rank(pct=True)
    df["xs_rank_volume"] = grp["volume_raw"].rank(pct=True)
    df = df.drop(columns="volume_raw")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=NUMERIC)
    df = _add_dummies(df)
    df[C.TO_PREDICT] = np.where(df[C.TO_PREDICT_REG].isna(), np.nan,
                                (df[C.TO_PREDICT_REG] > C.TARGET_THRESHOLD).astype(float))
    return df.sort_values(["ts", "symbol"]).reset_index(drop=True)


def update_features(panel_loader) -> pd.DataFrame:
    """Incremental transformation.

    Rows older than ``RECOMPUTE_MARGIN_H`` before the last stored bar are final (their target is
    known) and are kept untouched; everything after is recomputed from a tail of the raw panel
    that includes ``LOOKBACK_H`` hours of warm-up history.
    """
    p = store.path(C.PROC_DIR, "features")
    old = store.read(p)
    if old is None:
        df = build_features(panel_loader(None))
    else:
        boundary = old["ts"].max() - pd.Timedelta(hours=C.RECOMPUTE_MARGIN_H)
        tail = panel_loader(boundary - pd.Timedelta(hours=C.LOOKBACK_H))
        fresh = build_features(tail)
        fresh = fresh[fresh["ts"] > boundary]
        df = pd.concat([old[old["ts"] <= boundary], fresh], ignore_index=True)
        df = df.sort_values(["ts", "symbol"]).reset_index(drop=True)
    store.write(df, p)
    return df


def load_features() -> pd.DataFrame:
    df = store.read(store.path(C.PROC_DIR, "features"))
    if df is None:
        raise FileNotFoundError("features file missing - run `python -m src.pipeline features` first")
    return df


def training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a known label (the last HORIZON_H hours per symbol are unlabeled)."""
    return df.dropna(subset=[C.TO_PREDICT, C.TO_PREDICT_REG]).reset_index(drop=True)
