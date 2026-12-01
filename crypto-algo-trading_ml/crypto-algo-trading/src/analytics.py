"""Advanced performance analytics: does the strategy really beat a benchmark, and is it more than luck?

What is added on top of ``simulate.metrics`` (which stays the quick hourly summary):

* daily-return based Sharpe / Sortino / Calmar / VaR / CVaR / skew / kurtosis / drawdown duration / exposure
* Sharpe-ratio **confidence interval** (circular block bootstrap)
* **Probabilistic Sharpe Ratio** and **Deflated Sharpe Ratio** (Bailey & Lopez de Prado) - corrects for the
  number of strategies we tried
* benchmark comparison: excess CAGR, **alpha / beta** (OLS with Newey-West errors), information ratio,
  tracking error, up/down capture, paired bootstrap P(strategy Sharpe > benchmark Sharpe)
* **per-fold stability** (did it win in every walk-forward window or in one lucky one?)
* **random-signal permutation test**: shuffle the model's probabilities across symbols inside each hour; if the
  real ranking is not clearly better than the shuffled ones, the "edge" is noise
* **cost sensitivity**: re-run the exact simulation with 0x / 0.5x / 1x / 2x fees+slippage (break-even cost)

Everything here is read-only post-processing of the walk-forward predictions and the simulated equity curves.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from . import config as C
from .simulate import SimConfig, build_runs, exact_sim

log = logging.getLogger(__name__)
ANN = 365                      # crypto trades every day -> 365 daily periods per year
EULER = 0.5772156649015329
BENCH = ("BTC buy&hold", "Equal-weight buy&hold")


def is_benchmark(name: str) -> bool:
    return "buy&hold" in name


# ------------------------------------------------------------------ basic series helpers
def daily_returns(equity: pd.Series) -> pd.Series:
    e = equity.resample("1D").last().dropna()
    return e.pct_change().dropna()


def sharpe(r: pd.Series | np.ndarray, ann: int = ANN) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ann)) if len(r) > 2 and sd > 0 else float("nan")


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def max_dd_duration_days(equity: pd.Series) -> float:
    """Longest stretch (days) spent below a previous equity peak."""
    e = equity.resample("1D").last().dropna()
    under = (e < e.cummax()).to_numpy()
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return float(best)


# ------------------------------------------------------------------ Sharpe statistics
def probabilistic_sharpe(r: pd.Series, sr_benchmark_ann: float = 0.0) -> float:
    """P(true Sharpe > benchmark Sharpe) given sample length, skew and kurtosis (Bailey & Lopez de Prado, 2012)."""
    r = np.asarray(r, float)
    n = len(r)
    if n < 10 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)                       # per-period Sharpe
    sr_b = sr_benchmark_ann / math.sqrt(ANN)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr_b) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(sharpes_ann: list[float], n_trials: int) -> float:
    """Expected best annualised Sharpe among ``n_trials`` skill-less strategies (the 'deflation' benchmark)."""
    s = np.asarray([x for x in sharpes_ann if np.isfinite(x)], float)
    if n_trials < 2 or len(s) < 2:
        return 0.0
    sd = s.std(ddof=1)
    return float(sd * ((1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * math.e))))


def deflated_sharpe(r: pd.Series, sharpes_ann: list[float], n_trials: int) -> float:
    return probabilistic_sharpe(r, expected_max_sharpe(sharpes_ann, n_trials))


def _block_idx(n: int, n_boot: int, block: int, rng) -> np.ndarray:
    k = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, k))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def bootstrap_sharpe_ci(r: pd.Series, n_boot: int = 2000, block: int = 7, seed: int = C.SEED, level: float = 0.95):
    """Circular block bootstrap CI for the annualised Sharpe ratio (blocks keep short-term autocorrelation)."""
    r = np.asarray(r, float)
    if len(r) < 20:
        return float("nan"), float("nan")
    idx = _block_idx(len(r), n_boot, block, np.random.default_rng(seed))
    s = r[idx]
    sr = s.mean(1) / s.std(1, ddof=1) * math.sqrt(ANN)
    a = (1 - level) / 2
    return float(np.nanquantile(sr, a)), float(np.nanquantile(sr, 1 - a))


def paired_bootstrap_vs_benchmark(rs: pd.Series, rb: pd.Series, n_boot: int = 2000, block: int = 7, seed: int = C.SEED):
    """Resample the SAME days for strategy and benchmark. Returns CI of the mean daily active return
    (annualised) and P(Sharpe_strategy > Sharpe_benchmark)."""
    x = pd.concat([rs, rb], axis=1, join="inner").dropna().to_numpy()
    if len(x) < 20:
        return dict(active_ann_lo=np.nan, active_ann_hi=np.nan, p_sharpe_beats=np.nan)
    idx = _block_idx(len(x), n_boot, block, np.random.default_rng(seed))
    a, b = x[idx, 0], x[idx, 1]
    act = (a - b).mean(1) * ANN
    sa = a.mean(1) / a.std(1, ddof=1)
    sb = b.mean(1) / b.std(1, ddof=1)
    return dict(active_ann_lo=float(np.quantile(act, .025)), active_ann_hi=float(np.quantile(act, .975)),
                p_sharpe_beats=float(np.mean(sa > sb)))


# ------------------------------------------------------------------ regression vs benchmark
def _ols_hac(y: np.ndarray, X: np.ndarray, lags: int = 5):
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    xu = X * u[:, None]
    S = xu.T @ xu
    for l in range(1, lags + 1):                        # Newey-West (Bartlett kernel)
        g = xu[l:].T @ xu[:-l]
        S += (1 - l / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(xtx_inv @ S @ xtx_inv))
    r2 = 1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, se, r2


def alpha_beta(rs: pd.Series, rb: pd.Series) -> dict:
    d = pd.concat([rs.rename("s"), rb.rename("b")], axis=1, join="inner").dropna()
    if len(d) < 30:
        return {}
    y, x = d["s"].to_numpy(), d["b"].to_numpy()
    b, se, r2 = _ols_hac(y, np.column_stack([np.ones(len(x)), x]))
    act = y - x
    up, dn = x > 0, x < 0
    return dict(alpha_ann=float(b[0] * ANN), alpha_t=float(b[0] / se[0]) if se[0] > 0 else np.nan, beta=float(b[1]),
                r2=float(r2), info_ratio=float(act.mean() / act.std(ddof=1) * math.sqrt(ANN)) if act.std() > 0 else np.nan,
                tracking_error=float(act.std(ddof=1) * math.sqrt(ANN)),
                up_capture=float(y[up].mean() / x[up].mean()) if up.any() else np.nan,
                down_capture=float(y[dn].mean() / x[dn].mean()) if dn.any() else np.nan)


# ------------------------------------------------------------------ tables
def _exposure(trades: pd.DataFrame | None, equity: pd.Series) -> float:
    if trades is None or trades.empty:
        return float("nan")
    hours = (pd.to_datetime(trades["exit_ts"]) - pd.to_datetime(trades["entry_ts"])).dt.total_seconds() / 3600 + 1
    return float((trades["size"] * hours).sum() / (equity.mean() * len(equity)))


def performance_table(equities: dict[str, pd.Series], trades: dict[str, pd.DataFrame] | None = None,
                      n_trials: int | None = None) -> pd.DataFrame:
    """One row per strategy / benchmark with the extended metric set (daily-return based)."""
    trades = trades or {}
    strat = [n for n in equities if not is_benchmark(n)]
    daily = {n: daily_returns(e) for n, e in equities.items()}
    sharpes = [sharpe(daily[n]) for n in strat]
    n_trials = n_trials or max(len(strat), 2)
    rows = []
    for n, e in equities.items():
        r = daily[n]
        yrs = max((e.index[-1] - e.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
        total = e.iloc[-1] / e.iloc[0] - 1
        dd = drawdown(e).min()
        neg = r[r < 0]
        var95 = r.quantile(0.05)
        lo, hi = bootstrap_sharpe_ci(r)
        cagr = (1 + total) ** (1 / yrs) - 1 if total > -1 else -1.0
        row = dict(strategy=n, total_return=total, cagr=cagr, vol_ann=r.std(ddof=1) * math.sqrt(ANN), sharpe=sharpe(r),
                   sharpe_ci_lo=lo, sharpe_ci_hi=hi, psr_vs_0=probabilistic_sharpe(r, 0.0),
                   sortino=r.mean() / neg.std(ddof=1) * math.sqrt(ANN) if len(neg) > 2 and neg.std() > 0 else np.nan,
                   max_drawdown=dd, max_dd_days=max_dd_duration_days(e), calmar=cagr / abs(dd) if dd < 0 else np.nan,
                   var95_daily=var95, cvar95_daily=r[r <= var95].mean(), skew=skew(r), kurtosis=kurtosis(r, fisher=False),
                   best_day=r.max(), worst_day=r.min(), pct_up_days=(r > 0).mean(),
                   avg_exposure=_exposure(trades.get(n), e))
        if n in strat:
            row["dsr"] = deflated_sharpe(r, sharpes, n_trials)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def benchmark_comparison(equities: dict[str, pd.Series], benchmarks: tuple[str, ...] = BENCH) -> pd.DataFrame:
    """Every strategy against every benchmark: excess CAGR, alpha/beta, IR, paired-bootstrap evidence."""
    daily = {n: daily_returns(e) for n, e in equities.items()}
    rows = []
    for n, e in equities.items():
        if is_benchmark(n):
            continue
        for b in benchmarks:
            if b not in equities:
                continue
            eb = equities[b]
            yrs = max((e.index[-1] - e.index[0]).total_seconds() / (365.25 * 86400), 1e-9)

            def cagr(x):
                t = x.iloc[-1] / x.iloc[0] - 1
                return (1 + t) ** (1 / yrs) - 1 if t > -1 else -1.0
            rows.append(dict(strategy=n, benchmark=b, strat_cagr=cagr(e), bench_cagr=cagr(eb), excess_cagr=cagr(e) - cagr(eb),
                             strat_sharpe=sharpe(daily[n]), bench_sharpe=sharpe(daily[b]),
                             **alpha_beta(daily[n], daily[b]),
                             **paired_bootstrap_vs_benchmark(daily[n], daily[b])))
    return pd.DataFrame(rows).set_index(["strategy", "benchmark"])


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    m = equity.resample("ME").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] / equity.iloc[0] - 1
    t = pd.DataFrame({"y": r.index.year, "m": r.index.month, "r": r.values})
    return t.pivot(index="y", columns="m", values="r")


def fold_performance(equities: dict[str, pd.Series], preds: pd.DataFrame) -> pd.DataFrame:
    """Return of every strategy inside each walk-forward test window (rows = folds)."""
    win = preds.groupby("fold")["ts"].agg(["min", "max"])
    out = {}
    for n, e in equities.items():
        vals = []
        for _, w in win.iterrows():
            seg = e[(e.index >= w["min"]) & (e.index <= w["max"])]
            vals.append(seg.iloc[-1] / seg.iloc[0] - 1 if len(seg) > 1 else np.nan)
        out[n] = vals
    df = pd.DataFrame(out, index=win.index.rename("fold"))
    df.insert(0, "window", [f"{a:%Y-%m-%d} -> {b:%Y-%m-%d}" for a, b in zip(win["min"], win["max"])])
    return df


# ------------------------------------------------------------------ random-signal permutation test
def random_signal_test(preds: pd.DataFrame, col: str = "proba_ens", thr: float | None = None, top_n: int = 3,
                       n_perm: int = 500, seed: int = C.SEED) -> dict:
    """Null hypothesis: the model's probabilities carry no cross-sectional information.

    Inside every hour the probabilities are randomly re-assigned to the symbols that existed in that hour
    (returns stay where they are) and the S2 rule (top-N with P >= thr, hold 24h) is re-evaluated. The statistic is the
    mean net return per trade. p-value = share of shuffles that do at least as well as the real ranking.
    NOTE: it tests the *ranking* skill only, not the market-timing (when-to-trade) skill.
    """
    thr = C.PROB_THRESHOLD if thr is None else thr
    P = preds.pivot_table(index="ts", columns="symbol", values=col, aggfunc="last")
    R = preds.pivot_table(index="ts", columns="symbol", values=C.TO_PREDICT_REG, aggfunc="last") - 2 * C.COST
    R = R.reindex_like(P)
    valid = (P.notna() & R.notna()).to_numpy()
    n_sym = valid.sum(1)
    keep = n_sym >= max(top_n, 2)
    P_, R_, V_ = P.to_numpy()[keep], R.to_numpy()[keep], valid[keep]
    pos = np.argsort(~V_, axis=1, kind="stable")                      # valid columns first
    Pv = np.take_along_axis(np.where(V_, P_, -np.inf), pos, 1)
    Rv = np.take_along_axis(np.where(V_, R_, 0.0), pos, 1)
    Vv = np.take_along_axis(V_, pos, 1)

    def stat(Pm):
        idx = np.argpartition(-Pm, top_n - 1, axis=1)[:, :top_n]
        sp, sr = np.take_along_axis(Pm, idx, 1), np.take_along_axis(Rv, idx, 1)
        ok = sp >= thr
        n = int(ok.sum())
        return (float(sr[ok].mean()) if n else float("nan")), n

    actual, n_act = stat(Pv)
    rng = np.random.default_rng(seed)
    null, n_null = [], []
    for _ in range(n_perm):
        keys = rng.random(Pv.shape)
        keys[~Vv] = np.inf
        Pp = np.take_along_axis(Pv, np.argsort(keys, axis=1), 1)
        s, n = stat(np.where(Vv, Pp, -np.inf))
        null.append(s)
        n_null.append(n)
    null = np.asarray(null, float)
    good = null[np.isfinite(null)]
    p = (1 + float((good >= actual).sum())) / (len(good) + 1) if np.isfinite(actual) and len(good) else float("nan")
    return dict(statistic="mean net return per trade (S2 rule: top-%d, P>=thr, 24h hold)" % top_n, threshold=float(thr),
                actual=actual, actual_trades=n_act, null_mean=float(good.mean()) if len(good) else np.nan,
                null_std=float(good.std()) if len(good) else np.nan, null_p95=float(np.quantile(good, .95)) if len(good) else np.nan,
                z=float((actual - good.mean()) / good.std()) if len(good) > 1 and good.std() > 0 else np.nan,
                p_value=p, n_perm=int(len(good)), null_values=good.tolist())


# ------------------------------------------------------------------ AUC uncertainty
def auc_day_bootstrap(preds: pd.DataFrame, col: str, n_boot: int = 200, seed: int = C.SEED):
    """AUC with a 95% CI from resampling whole DAYS (hours inside a day are strongly dependent, so resampling single
    rows would give an over-optimistic interval). Returns (auc, lo, hi)."""
    from sklearn.metrics import roc_auc_score
    codes, _ = pd.factorize(preds["ts"].dt.floor("D"))
    y, p = preds[C.TO_PREDICT].to_numpy(), preds[col].to_numpy()
    order = np.argsort(codes, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < y[idx].mean() < 1:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(roc_auc_score(y, p)), float(np.quantile(aucs, .025)), float(np.quantile(aucs, .975))


# ------------------------------------------------------------------ cost sensitivity
def cost_sensitivity(preds: pd.DataFrame, col: str, thr: float, multipliers=(0.0, 0.5, 1.0, 2.0)) -> pd.DataFrame:
    """Re-run every exact strategy with the per-side cost scaled. Shows how fragile the edge is to fees/slippage."""
    rows = []
    for name, (sg, cfg) in build_runs(preds, col, thr).items():
        if sg.empty:
            continue
        for m in multipliers:
            eq, _ = exact_sim(preds, sg, dataclasses.replace(cfg, cost=cfg.cost * m))
            e = eq.resample("1D").last().dropna()
            tot = e.iloc[-1] / e.iloc[0] - 1
            rows.append(dict(strategy=name, cost_multiplier=m, per_side_cost_pct=100 * C.COST * m, total_return=tot,
                             sharpe=sharpe(e.pct_change().dropna()), max_drawdown=drawdown(eq).min()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def _save(fig, path):
    """path given -> write a PNG; path None -> show inline (notebooks)."""
    fig.tight_layout()
    if path is None:
        plt.show()
        return
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_benchmark_bars(perf: pd.DataFrame, path=None):
    names = [n.split(" ")[0] if not is_benchmark(n) else n.replace(" buy&hold", " B&H") for n in perf.index]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, (col, title, fmt) in zip(ax, [("cagr", "CAGR", 100), ("sharpe", "Sharpe (daily, ann.)", 1), ("max_drawdown", "Max drawdown", 100)]):
        v = perf[col] * fmt
        a.bar(names, v, color=["#888" if is_benchmark(n) else "#2a6fdb" for n in perf.index])
        if col == "sharpe":
            lo, hi = perf["sharpe_ci_lo"], perf["sharpe_ci_hi"]
            a.errorbar(names, v, yerr=[v - lo, hi - v], fmt="none", ecolor="k", capsize=3, lw=1)
        a.axhline(0, c="k", lw=.5); a.set_title(title + (" [%]" if fmt == 100 else "")); a.tick_params(axis="x", rotation=45); a.grid(alpha=.3, axis="y")
    _save(fig, path)


def plot_underwater(equities: dict[str, pd.Series], path=None):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for n, e in equities.items():
        ax.plot(e.index, drawdown(e) * 100, lw=1, ls="--" if is_benchmark(n) else "-", label=n)
    ax.set_title("Underwater plot (drawdown from previous peak, %)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    _save(fig, path)


def plot_rolling_sharpe(equities: dict[str, pd.Series], path=None, window: int = 90):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for n, e in equities.items():
        r = daily_returns(e)
        rs = r.rolling(window).mean() / r.rolling(window).std() * math.sqrt(ANN)
        ax.plot(rs.index, rs, lw=1, ls="--" if is_benchmark(n) else "-", label=n)
    ax.axhline(0, c="k", lw=.5); ax.set_title(f"Rolling {window}-day Sharpe"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    _save(fig, path)


def plot_monthly_heatmap(equity: pd.Series, title: str, path=None):
    t = monthly_returns(equity) * 100
    fig, ax = plt.subplots(figsize=(10, max(2.2, 0.55 * len(t) + 1)))
    lim = max(5, np.nanmax(np.abs(t.values)))
    im = ax.imshow(t.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t.index)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"Monthly returns [%] - {title}"); fig.colorbar(im, ax=ax, shrink=.8)
    _save(fig, path)


def plot_random_null(test: dict, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(np.asarray(test["null_values"]) * 100, bins=40, color="#999")
    ax.axvline(test["actual"] * 100, c="r", lw=2, label=f"real ranking (p={test['p_value']:.3f})")
    ax.set_title("Mean net return per trade: shuffled probabilities vs real [%]"); ax.legend(); ax.grid(alpha=.3)
    _save(fig, path)


def plot_cost_sensitivity(cs: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for n, g in cs.groupby("strategy"):
        ax.plot(g["per_side_cost_pct"], g["total_return"] * 100, marker="o", label=n.split(" ")[0])
    ax.axhline(0, c="k", lw=.5); ax.set_xlabel("cost per side [%] (fee + slippage)"); ax.set_ylabel("total return [%]")
    ax.set_title("Cost sensitivity of the exact simulation"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    _save(fig, path)


# ------------------------------------------------------------------ orchestration
def analyze(equities: dict[str, pd.Series], trades: dict[str, pd.DataFrame], preds: pd.DataFrame, col: str, thr: float,
            out_dir: Path | None = None, n_perm: int = 500, with_costs: bool = True) -> dict:
    """Write all extended-analysis tables / plots into ``out_dir`` and return them."""
    out = Path(out_dir or C.REPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    perf = performance_table(equities, trades, n_trials=len([n for n in equities if not is_benchmark(n)]))
    comp = benchmark_comparison(equities)
    folds = fold_performance(equities, preds)
    perf.to_csv(out / "performance_extended.csv")
    comp.to_csv(out / "benchmark_comparison.csv")
    folds.to_csv(out / "fold_performance.csv")
    plot_benchmark_bars(perf, out / "benchmark_bars.png")
    plot_underwater(equities, out / "underwater.png")
    plot_rolling_sharpe(equities, out / "rolling_sharpe.png")
    strat = perf.drop(index=[n for n in perf.index if is_benchmark(n)])
    best = strat["sharpe"].idxmax() if len(strat) else None
    if best:
        plot_monthly_heatmap(equities[best], best, out / "monthly_returns_best.png")
        monthly_returns(equities[best]).to_csv(out / "monthly_returns_best.csv")
    rs = random_signal_test(preds, col, thr, n_perm=n_perm)
    plot_random_null(rs, out / "random_signal_null.png")
    (out / "random_signal_test.json").write_text(json.dumps({k: v for k, v in rs.items() if k != "null_values"}, indent=2))
    res = dict(perf=perf, comp=comp, folds=folds, random=rs, best=best)
    if with_costs:
        cs = cost_sensitivity(preds, col, thr)
        cs.to_csv(out / "cost_sensitivity.csv", index=False)
        plot_cost_sensitivity(cs, out / "cost_sensitivity.png")
        res["costs"] = cs
    log.info("extended analysis written to %s (best strategy by Sharpe: %s)", out, best)
    return res
