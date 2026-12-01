"""Deeper exploratory analysis (used by notebook 01 and by ``python -m src.pipeline eda``).

Questions answered
------------------
* data quality        - coverage, gaps, history length per symbol (survivorship / delistings show up here)
* return statistics   - fat tails, skew, volatility clustering (ACF of |r|), why 'up > 1% in 24h' is a rare-ish event
* feature statistics  - distributions, outliers, **drift** (KS test: first third vs last third of history)
* predictive content  - pooled Spearman, per-year sign stability, **cross-sectional rank-IC per hour (+ ICIR)**,
                        mutual information (captures non-linear dependence that correlation misses)
* regimes             - base rate by year / BTC-volatility regime / Fear&Greed zone, rolling cross-asset correlation
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, kurtosis, skew

from . import config as C
from .features import NUMERIC

log = logging.getLogger(__name__)
Y, YR = C.TO_PREDICT, C.TO_PREDICT_REG


# ------------------------------------------------------------------ data quality
def data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage per symbol: first/last bar, bars present vs expected, missing share, longest gap."""
    rows = []
    for s, g in df.groupby("symbol"):
        t = g["ts"].sort_values()
        exp = int((t.iloc[-1] - t.iloc[0]).total_seconds() // 3600) + 1
        gaps = t.diff().dt.total_seconds().div(3600).dropna()
        rows.append(dict(symbol=s, first=t.iloc[0], last=t.iloc[-1], bars=len(t), expected=exp,
                         missing_pct=100 * (1 - len(t) / exp), longest_gap_h=float(gaps.max()) if len(gaps) else 0.0,
                         history_days=round(exp / 24, 1)))
    return pd.DataFrame(rows).set_index("symbol").sort_values("history_days", ascending=False)


# ------------------------------------------------------------------ returns
def return_stats(tf: pd.DataFrame) -> pd.DataFrame:
    """Moments of 1h and 24h returns: heavy tails (kurtosis >> 3) and skew justify robust, rank-based features."""
    rows = []
    for name, col in [("1h return", "ret_1h"), ("24h return (past)", "ret_24h"), ("24h forward return (target)", YR)]:
        x = tf[col].dropna()
        sd = x.std()
        rows.append(dict(series=name, n=len(x), mean=x.mean(), std=sd, skew=skew(x), excess_kurtosis=kurtosis(x),
                         pct_beyond_3sd=float((np.abs(x - x.mean()) > 3 * sd).mean() * 100),
                         p1=x.quantile(.01), p99=x.quantile(.99)))
    return pd.DataFrame(rows).set_index("series")


def acf_table(tf: pd.DataFrame, lags=(1, 2, 3, 6, 12, 24, 48, 72, 168)) -> pd.DataFrame:
    """Average (over symbols) autocorrelation of returns, |returns| and squared returns.

    Raw returns ~ 0 (hard to predict); |r| strongly positive for many lags = volatility clustering."""
    acc = {"ret": [], "abs_ret": [], "sq_ret": []}
    for _, g in tf.sort_values("ts").groupby("symbol"):
        r = g["ret_1h"].dropna()
        if len(r) < 500:
            continue
        for k, x in (("ret", r), ("abs_ret", r.abs()), ("sq_ret", r ** 2)):
            acc[k].append([x.autocorr(l) for l in lags])
    return pd.DataFrame({k: np.nanmean(v, axis=0) for k, v in acc.items()}, index=pd.Index(lags, name="lag_h"))


def rolling_cross_corr(tf: pd.DataFrame, window_days: int = 30) -> pd.Series:
    """Mean pairwise correlation of hourly returns across symbols in a rolling window (diversification shrinks in stress)."""
    p = tf.pivot_table(index="ts", columns="symbol", values="ret_1h", aggfunc="last").sort_index()
    w = window_days * 24
    out = {}
    for i in range(w, len(p) + 1, 24):                           # step one day
        c = p.iloc[i - w:i].corr().to_numpy()
        iu = np.triu_indices_from(c, 1)
        out[p.index[i - 1]] = np.nanmean(c[iu])
    return pd.Series(out, name="mean_pairwise_corr")


# ------------------------------------------------------------------ features
def feature_summary(tf: pd.DataFrame) -> pd.DataFrame:
    d = tf[NUMERIC].describe(percentiles=[.01, .5, .99]).T
    d["skew"] = [skew(tf[c].dropna()) for c in NUMERIC]
    d["excess_kurtosis"] = [kurtosis(tf[c].dropna()) for c in NUMERIC]
    return d.drop(columns="count")


def feature_drift(tf: pd.DataFrame, n: int = 20000, seed: int = C.SEED) -> pd.DataFrame:
    """Two-sample KS statistic between the first and last third of history. Large D = the feature's distribution moved,
    so a model trained on the past sees different inputs in the future (a reason for walk-forward + retraining)."""
    ts = tf["ts"]
    q1, q2 = ts.quantile(1 / 3), ts.quantile(2 / 3)
    a, b = tf[ts <= q1], tf[ts > q2]
    rng = np.random.default_rng(seed)
    a = a.iloc[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b.iloc[rng.choice(len(b), min(n, len(b)), replace=False)]
    rows = []
    for c in NUMERIC:
        r = ks_2samp(a[c].dropna(), b[c].dropna())
        rows.append(dict(feature=c, ks_stat=r.statistic, p_value=r.pvalue))
    return pd.DataFrame(rows).set_index("feature").sort_values("ks_stat", ascending=False)


def cross_sectional_ic(tf: pd.DataFrame, min_symbols: int = 5) -> pd.DataFrame:
    """Per-hour Spearman correlation between feature and forward return ACROSS symbols (the 'rank-IC'), averaged over hours.

    This is the quantity a ranking strategy actually monetises: 'is the feature higher for the assets that will do better
    than their peers in the same hour?'. ICIR = mean/std (annualised with sqrt(24*365) is NOT used: hourly ICs overlap
    heavily, so we report the plain ratio and a conservative t-stat that treats ~one independent draw per day)."""
    d = tf[["ts", YR] + NUMERIC].copy()
    n_sym = d.groupby("ts")[YR].transform("count")
    d = d[n_sym >= min_symbols]
    g = d.groupby("ts")
    ry = g[YR].rank(pct=True)
    out = {}
    for c in NUMERIC:
        rf = g[c].rank(pct=True)
        t = pd.DataFrame({"ts": d["ts"], "f": rf, "y": ry}).dropna()
        t["fy"], t["ff"], t["yy"] = t["f"] * t["y"], t["f"] ** 2, t["y"] ** 2
        s = t.groupby("ts").agg(n=("f", "size"), sf=("f", "sum"), sy=("y", "sum"), sfy=("fy", "sum"), sff=("ff", "sum"), syy=("yy", "sum"))
        cov = s["sfy"] / s["n"] - (s["sf"] / s["n"]) * (s["sy"] / s["n"])
        vf = s["sff"] / s["n"] - (s["sf"] / s["n"]) ** 2
        vy = s["syy"] / s["n"] - (s["sy"] / s["n"]) ** 2
        ic = (cov / np.sqrt(vf * vy)).replace([np.inf, -np.inf], np.nan).dropna()
        by_year = ic.groupby(ic.index.year).mean()
        daily_n = max(len(ic) / 24, 1)
        out[c] = dict(mean_ic=ic.mean(), std_ic=ic.std(), icir=ic.mean() / ic.std() if ic.std() > 0 else np.nan,
                      t_stat_daily_equiv=ic.mean() / ic.std() * np.sqrt(daily_n) if ic.std() > 0 else np.nan,
                      pct_years_same_sign=float((np.sign(by_year) == np.sign(ic.mean())).mean()) if len(by_year) else np.nan,
                      n_years=len(by_year))
    return pd.DataFrame(out).T.sort_values("mean_ic", key=lambda s: s.abs(), ascending=False)


def pooled_correlation(tf: pd.DataFrame) -> pd.DataFrame:
    """Pooled Spearman with the forward return (all symbols/hours together) and its value by calendar year."""
    base = tf[NUMERIC + [YR]].corr(method="spearman")[YR].drop(YR).rename("spearman_all")
    yearly = {y: g[NUMERIC + [YR]].corr(method="spearman")[YR].drop(YR) for y, g in tf.groupby(tf["ts"].dt.year) if len(g) > 2000}
    out = pd.concat([base, pd.DataFrame(yearly)], axis=1)
    out["sign_stable"] = (np.sign(out.drop(columns="spearman_all")).nunique(axis=1) == 1)
    return out.reindex(base.abs().sort_values(ascending=False).index)


def mutual_information(tf: pd.DataFrame, n: int = 30000, seed: int = C.SEED) -> pd.Series:
    """Mutual information (nats) between each numeric feature and target_up - sees non-linear structure Spearman misses."""
    from sklearn.feature_selection import mutual_info_classif
    s = tf.sample(min(n, len(tf)), random_state=seed)
    mi = mutual_info_classif(s[NUMERIC].fillna(0).to_numpy(), s[Y].astype(int).to_numpy(), n_neighbors=5, random_state=seed)
    return pd.Series(mi, index=NUMERIC, name="mutual_info").sort_values(ascending=False)


# ------------------------------------------------------------------ regimes
def base_rate_by(tf: pd.DataFrame, key) -> pd.DataFrame:
    g = tf.groupby(key)
    return pd.DataFrame({"n": g.size(), "P(up)": g[Y].mean(), "mean_fwd_ret": g[YR].mean(), "std_fwd_ret": g[YR].std()})


def regime_tables(tf: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"by_year": base_rate_by(tf, tf["ts"].dt.year)}
    vr = np.select([tf["volreg_low"] == 1, tf["volreg_mid"] == 1, tf["volreg_high"] == 1], ["low", "mid", "high"], "?")
    out["by_vol_regime"] = base_rate_by(tf, pd.Series(vr, index=tf.index, name="vol_regime")).drop(index="?", errors="ignore")
    fz = np.select([tf["fng_fear"] == 1, tf["fng_neutral"] == 1, tf["fng_greed"] == 1], ["fear", "neutral", "greed"], "?")
    out["by_fng_zone"] = base_rate_by(tf, pd.Series(fz, index=tf.index, name="fng_zone")).drop(index="?", errors="ignore")
    return out


# ------------------------------------------------------------------ orchestration
def _savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_eda(df: pd.DataFrame, tf: pd.DataFrame, out_dir: Path | None = None, with_mi: bool = True) -> dict:
    """Write all EDA tables (csv) and figures (png) into ``out_dir`` (default REPORT_DIR/eda)."""
    out = Path(out_dir or C.REPORT_DIR / "eda")
    out.mkdir(parents=True, exist_ok=True)
    res = dict(quality=data_quality(df), returns=return_stats(tf), acf=acf_table(tf), features=feature_summary(tf),
               drift=feature_drift(tf), ic=cross_sectional_ic(tf), pooled=pooled_correlation(tf), **regime_tables(tf))
    res["cross_corr"] = rolling_cross_corr(tf)
    if with_mi:
        res["mi"] = mutual_information(tf)
    for k, v in res.items():
        v.to_csv(out / f"eda_{k}.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    tf[YR].clip(-.3, .3).hist(bins=120, ax=ax[0]); ax[0].axvline(C.TARGET_THRESHOLD, c="r"); ax[0].set_title("24h forward return (clipped)")
    tf.set_index("ts")[Y].resample("30D").mean().plot(ax=ax[1], title="share of up-labels per 30 days (base-rate drift)")
    res["acf"].plot(marker="o", ax=ax[2], title="autocorrelation: returns vs |returns|"); ax[2].set_xscale("log"); ax[2].axhline(0, c="k", lw=.5)
    _savefig(fig, out / "eda_target_and_acf.png")

    top = res["ic"].head(15).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].barh(top.index, top["mean_ic"]); ax[0].set_title("mean cross-sectional rank-IC (top 15 |IC|)")
    d = res["drift"].head(15).iloc[::-1]
    ax[1].barh(d.index, d["ks_stat"]); ax[1].set_title("feature drift: KS stat first vs last third")
    _savefig(fig, out / "eda_ic_and_drift.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    res["cross_corr"].plot(ax=ax[0], title="mean pairwise correlation of hourly returns (rolling 30d)")
    res["by_year"]["P(up)"].plot.bar(ax=ax[1], title="P(up) by year")
    _savefig(fig, out / "eda_regimes.png")
    if "mi" in res:
        fig, ax = plt.subplots(figsize=(6, 6))
        res["mi"].head(15).iloc[::-1].plot.barh(ax=ax, title="mutual information with target_up")
        _savefig(fig, out / "eda_mutual_info.png")
    log.info("EDA written to %s", out)
    return res
