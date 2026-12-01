"""Trading simulation.

1. Vector simulations   - ``sim{k}_<model>`` columns on the prediction table (fast, approximate)
2. Exact simulation     - event-driven loop over time with cash, concurrent positions, compounding,
                          stop-loss / take-profit evaluated on the hourly high/low path, fees+slippage
3. Metrics & benchmarks - CAGR, Sharpe, Sortino, max drawdown, Calmar, rolling returns, BTC buy&hold
4. Error analysis       - precision by ticker / hour / month / fold and the worst "confident misses"

Execution model (no look-ahead): a signal is computed from the CLOSE of bar t, the order is filled at
the OPEN of bar t+1. Stops/targets are checked against the high/low of every later bar; if both are
touched inside the same bar the stop is assumed to hit first (conservative).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)


# =================================================================== 1. vector simulations
def add_vector_sims(preds: pd.DataFrame, models: list[str], thr: float = C.PROB_THRESHOLD,
                    top_n: int = 3) -> pd.DataFrame:
    """Add per-row net trade return columns.

    sim1_<m>: buy every asset with P(up) >= thr, hold HORIZON_H hours
    sim2_<m>: buy only the top-N assets per hour by P(up) (and P >= thr)
    Net return = future_ret - 2*COST (entry + exit costs). Rows without a signal are 0.
    """
    out = preds.copy()
    net = out[C.TO_PREDICT_REG] - 2 * C.COST
    for m in models:
        p = out[f"proba_{m}"]
        s1 = p >= thr
        rank = out.groupby("ts")[f"proba_{m}"].rank(ascending=False, method="first")
        s2 = s1 & (rank <= top_n)
        out[f"sim1_{m}"] = np.where(s1, net, 0.0)
        out[f"sim2_{m}"] = np.where(s2, net, 0.0)
        out[f"sig1_{m}"], out[f"sig2_{m}"] = s1.astype(int), s2.astype(int)
    return out


def vector_summary(sim_df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Per model/strategy: trades, hit rate, mean net return, and an approximate compounded return.

    Approximation: every hour 1/HORIZON_H of the capital is deployed (24 overlapping tranches), split
    equally across that hour's signals - this matches how capital would be recycled in practice.
    """
    rows = []
    for m in models:
        for k in (1, 2):
            sig, ret = sim_df[f"sig{k}_{m}"], sim_df[f"sim{k}_{m}"]
            n = int(sig.sum())
            agg = pd.DataFrame({"ts": sim_df["ts"], "r": ret, "s": sig}).groupby("ts").sum()
            per_hour = (agg["r"] / agg["s"].where(agg["s"] > 0)).fillna(0.0)
            tr = per_hour / C.HORIZON_H
            yrs = max((per_hour.index.max() - per_hour.index.min()).days / 365.25, 1e-9)
            tot = float((1 + tr).prod() - 1)
            rows.append(dict(model=m, strategy=f"sim{k}", trades=n,
                             hit_rate=float((ret[sig == 1] > 0).mean()) if n else np.nan,
                             mean_net_ret=float(ret[sig == 1].mean()) if n else np.nan,
                             approx_total_return=tot,
                             approx_cagr=(1 + tot) ** (1 / yrs) - 1 if tot > -1 else -1.0))
    return pd.DataFrame(rows)


# =================================================================== signals for the exact simulator
def _conf(p: pd.Series, thr: float) -> pd.Series:
    return ((p - thr) / (1 - thr)).clip(0, 1)


def sig_threshold(preds, col, thr=C.PROB_THRESHOLD) -> pd.DataFrame:
    s = preds[preds[col] >= thr]
    return pd.DataFrame({"ts": s["ts"], "symbol": s["symbol"], "side": 1, "score": s[col], "conf": _conf(s[col], thr)})


def sig_topn(preds, col, thr=C.PROB_THRESHOLD, n=3) -> pd.DataFrame:
    s = preds[preds[col] >= thr].copy()
    s["r"] = s.groupby("ts")[col].rank(ascending=False, method="first")
    s = s[s["r"] <= n]
    return pd.DataFrame({"ts": s["ts"], "symbol": s["symbol"], "side": 1, "score": s[col], "conf": _conf(s[col], thr)})


def sig_regime(preds, col, thr=C.PROB_THRESHOLD, n=3) -> pd.DataFrame:
    """Top-N long signals, but ONLY while BTC volatility is above its own expanding median (high-vol regime)."""
    b = preds.drop_duplicates("ts").sort_values("ts")[["ts", "btc_vol_24h"]]
    b["high"] = b["btc_vol_24h"] > b["btc_vol_24h"].expanding(min_periods=24 * 14).median().shift(1)
    s = sig_topn(preds, col, thr, n).merge(b[["ts", "high"]], on="ts")
    return s[s["high"]].drop(columns="high")


def sig_longshort(preds, col, k=2, min_spread=0.10) -> pd.DataFrame:
    """Long the k highest P(up), short the k lowest, only when the cross-sectional spread is wide."""
    rows = []
    for ts, g in preds.groupby("ts"):
        if len(g) < 2 * k:
            continue
        g = g.sort_values(col)
        lo, hi = g.head(k), g.tail(k)
        if hi[col].mean() - lo[col].mean() < min_spread:
            continue
        rows += [(ts, r.symbol, 1, getattr(r, col), 0.5) for r in hi.itertuples()]
        rows += [(ts, r.symbol, -1, getattr(r, col), 0.5) for r in lo.itertuples()]
    return pd.DataFrame(rows, columns=["ts", "symbol", "side", "score", "conf"])


# =================================================================== 2. exact simulation
@dataclass
class SimConfig:
    capital: float = C.INITIAL_CAPITAL
    max_positions: int = C.MAX_POSITIONS
    hold_h: int = C.HORIZON_H
    stop_loss: float | None = C.STOP_LOSS
    take_profit: float | None = C.TAKE_PROFIT
    size_boost: float = 1.0          # position = base * (1 + boost*confidence)  (0 -> equal sizing)
    cost: float = C.COST


@dataclass
class Position:
    symbol: str
    side: int
    entry_ts: pd.Timestamp
    entry: float
    units: float
    margin: float


def exact_sim(preds: pd.DataFrame, signals: pd.DataFrame, cfg: SimConfig = SimConfig()):
    """Event-driven simulation with reinvestment of gains and capital recycling.

    Returns (equity: pd.Series indexed by ts, trades: pd.DataFrame).
    """
    px = {k: preds.pivot_table(index="ts", columns="symbol", values=k, aggfunc="last").sort_index()
          for k in ("open", "high", "low", "close")}
    idx = px["close"].index
    cols = {s: i for i, s in enumerate(px["close"].columns)}
    O, Hh, L, Cl = (px[k].ffill().to_numpy() for k in ("open", "high", "low", "close"))
    sig_by_ts = {ts: g.sort_values(["conf", "score"], ascending=False) for ts, g in signals.groupby("ts")}
    cash, positions, trades, eq = cfg.capital, [], [], []
    prev_sigs = None
    hold = pd.Timedelta(hours=cfg.hold_h - 1)

    def close_pos(pos: Position, price: float, ts, reason: str):
        nonlocal cash
        pnl = pos.side * pos.units * (price - pos.entry)
        fee = pos.units * price * cfg.cost
        cash += pos.margin + pnl - fee
        fee_in = pos.margin * cfg.cost
        trades.append(dict(symbol=pos.symbol, side=pos.side, entry_ts=pos.entry_ts, exit_ts=ts, entry=pos.entry,
                           exit=price, net_pnl=pnl - fee - fee_in, ret=(pnl - fee - fee_in) / pos.margin,
                           reason=reason, size=pos.margin))

    for i, ts in enumerate(idx):
        # ---- 1) entries from the PREVIOUS bar's signals, filled at this bar's open
        if prev_sigs is not None and len(positions) < cfg.max_positions:
            held = {p.symbol for p in positions}
            equity_open = cash + sum(p.margin + p.side * p.units * (O[i, cols[p.symbol]] - p.entry) for p in positions)
            base = equity_open / cfg.max_positions
            for r in prev_sigs.itertuples():
                if len(positions) >= cfg.max_positions:
                    break
                j = cols.get(r.symbol)
                if j is None or r.symbol in held or np.isnan(O[i, j]):
                    continue
                size = min(base * (1 + cfg.size_boost * r.conf), cash / (1 + cfg.cost))
                if size < 10:
                    continue
                cash -= size * (1 + cfg.cost)
                positions.append(Position(r.symbol, int(r.side), ts, O[i, j], size / O[i, j], size))
                held.add(r.symbol)
        # ---- 2) manage exits on this bar's high/low/close
        still = []
        for p in positions:
            j = cols[p.symbol]
            o, h, l, c = O[i, j], Hh[i, j], L[i, j], Cl[i, j]
            stop = tp = None
            if cfg.stop_loss:
                stop = p.entry * (1 - cfg.stop_loss) if p.side == 1 else p.entry * (1 + cfg.stop_loss)
            if cfg.take_profit:
                tp = p.entry * (1 + cfg.take_profit) if p.side == 1 else p.entry * (1 - cfg.take_profit)
            hit_stop = stop is not None and ((l <= stop) if p.side == 1 else (h >= stop))
            hit_tp = tp is not None and ((h >= tp) if p.side == 1 else (l <= tp))
            if hit_stop:  # gap-aware fill, stop wins ties
                px_ = min(stop, o) if p.side == 1 else max(stop, o)
                close_pos(p, px_ if p.entry_ts != ts else stop, ts, "stop")
            elif hit_tp:
                px_ = max(tp, o) if p.side == 1 else min(tp, o)
                close_pos(p, px_ if p.entry_ts != ts else tp, ts, "target")
            elif ts - p.entry_ts >= hold:
                close_pos(p, c, ts, "time")
            else:
                still.append(p)
        positions = still
        # ---- 3) mark to market at the close
        eq.append(cash + sum(p.margin + p.side * p.units * (Cl[i, cols[p.symbol]] - p.entry) for p in positions))
        prev_sigs = sig_by_ts.get(ts)
    for p in positions:  # liquidate whatever is left at the final close
        close_pos(p, Cl[-1, cols[p.symbol]], idx[-1], "end")
    eq[-1] = cash
    return pd.Series(eq, index=idx, name="equity"), pd.DataFrame(trades)


# =================================================================== 3. metrics
def metrics(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    r = equity.pct_change().dropna()
    yrs = max((equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    dd = equity / equity.cummax() - 1
    neg = r[r < 0]
    out = dict(total_return=total, cagr=(1 + total) ** (1 / yrs) - 1 if total > -1 else -1.0,
               sharpe=r.mean() / r.std() * np.sqrt(C.HOURS_PER_YEAR) if r.std() > 0 else np.nan,
               sortino=r.mean() / neg.std() * np.sqrt(C.HOURS_PER_YEAR) if len(neg) > 1 and neg.std() > 0 else np.nan,
               max_drawdown=dd.min(), calmar=np.nan, vol_ann=r.std() * np.sqrt(C.HOURS_PER_YEAR))
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else np.nan
    if trades is not None and len(trades):
        out.update(n_trades=len(trades), win_rate=float((trades["net_pnl"] > 0).mean()),
                   avg_trade_ret=float(trades["ret"].mean()),
                   pct_stops=float((trades["reason"] == "stop").mean()))
    return out


def benchmarks(preds: pd.DataFrame, capital: float = C.INITIAL_CAPITAL) -> dict[str, pd.Series]:
    close = preds.pivot_table(index="ts", columns="symbol", values="close", aggfunc="last").sort_index().ffill()
    out = {}
    if C.MARKET_SYMBOL in close:
        out["BTC buy&hold"] = close[C.MARKET_SYMBOL] / close[C.MARKET_SYMBOL].iloc[0] * capital
    norm = (close / close.bfill().iloc[0])
    out["Equal-weight buy&hold"] = norm.mean(axis=1) * capital
    return out


def rolling_returns(equity: pd.Series, days: int = 30) -> pd.Series:
    return equity.pct_change(days * 24).dropna()


# =================================================================== orchestration
def resolve_threshold(preds: pd.DataFrame, col: str = "proba_ens", thr: float = C.PROB_THRESHOLD) -> float:
    """Model probabilities are often compressed; if almost nothing passes ``thr`` use the 97th percentile."""
    share = (preds[col] >= thr).mean()
    if share < 0.002:
        new = float(preds[col].quantile(0.97))
        log.warning("threshold %.2f yields %.3f%% signals; using %.3f instead", thr, 100 * share, new)
        return new
    return thr


def build_runs(preds: pd.DataFrame, col: str = "proba_ens", thr: float = C.PROB_THRESHOLD) -> dict:
    """name -> (signals, SimConfig) for the five strategies (thr must already be resolved)."""
    plain = SimConfig(stop_loss=None, take_profit=None, size_boost=0.0)
    risk = SimConfig()
    return {
        "S1 threshold, equal size, no risk mgmt": (sig_threshold(preds, col, thr), plain),
        "S2 top-3 per hour, equal size": (sig_topn(preds, col, thr), plain),
        "S3 top-3 + stop/target + prob-sized": (sig_topn(preds, col, thr), risk),
        "S4 S3 only in high-vol regime": (sig_regime(preds, col, thr), risk),
        "S5 long-short (top/bottom 2)": (sig_longshort(preds, col), risk),
    }


def run_strategies(preds: pd.DataFrame, col: str = "proba_ens", thr: float = C.PROB_THRESHOLD):
    """Run all exact strategies. Returns (summary DataFrame, equity dict, trades dict, threshold used)."""
    thr = resolve_threshold(preds, col, thr)
    runs = build_runs(preds, col, thr)
    equities, trade_logs, rows = {}, {}, []
    for name, (sg, cfg) in runs.items():
        if sg.empty:
            log.warning("%s: no signals", name)
            continue
        eq, tr = exact_sim(preds, sg, cfg)
        equities[name], trade_logs[name] = eq, tr
        rows.append({"strategy": name, **metrics(eq, tr)})
    for name, eq in benchmarks(preds).items():
        equities[name] = eq
        rows.append({"strategy": name, **metrics(eq)})
    return pd.DataFrame(rows).set_index("strategy"), equities, trade_logs, thr


# =================================================================== 4. error analysis
def error_analysis(preds: pd.DataFrame, col: str = "proba_ens", thr: float = C.PROB_THRESHOLD) -> dict[str, pd.DataFrame]:
    d = preds.copy()
    d["pred"] = (d[col] >= thr).astype(int)
    d["hour"], d["month"] = d["ts"].dt.hour, d["ts"].dt.to_period("M").astype(str)

    def prec(g):
        sel = g[g["pred"] == 1]
        return pd.Series({"signals": len(sel), "precision": sel[C.TO_PREDICT].mean() if len(sel) else np.nan,
                          "base_rate": g[C.TO_PREDICT].mean(),
                          "avg_fwd_ret_on_signal": sel[C.TO_PREDICT_REG].mean() if len(sel) else np.nan})

    res = {k: d.groupby(k).apply(prec, include_groups=False) for k in ("symbol", "hour", "month", "fold")}
    miss = d[(d["pred"] == 1) & (d[C.TO_PREDICT] == 0)].nlargest(15, col)
    res["worst_confident_misses"] = miss[["ts", "symbol", col, C.TO_PREDICT_REG, "btc_ret_24h", "vol_ratio"]]
    return res
