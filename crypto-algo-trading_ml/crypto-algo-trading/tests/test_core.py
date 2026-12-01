"""Unit tests for the parts where silent bugs would invalidate the results
(look-ahead leakage, simulator accounting, walk-forward purging)."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.features import NUMERIC, build_features
from src.simulate import SimConfig, exact_sim, metrics
from src.train import walk_forward_splits


def make_panel(n=1500, symbols=("BTCUSDT", "ETHUSDT", "ADAUSDT"), seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    frames = []
    for s in symbols:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        open_ = np.r_[close[0], close[:-1]]
        qv = rng.lognormal(12, 0.3, n)
        frames.append(pd.DataFrame({
            "ts": ts, "symbol": s, "open": open_, "close": close,
            "high": np.maximum(open_, close) * 1.002, "low": np.minimum(open_, close) * 0.998,
            "volume": qv / close, "quote_volume": qv, "trades": (qv / 100).astype(int),
            "taker_buy_quote": qv * 0.5, "funding_rate": 1e-4, "fng": 50.0}))
    return pd.concat(frames, ignore_index=True)


def test_features_have_no_lookahead():
    panel = make_panel()
    cut = panel["ts"].iloc[1100]
    a = build_features(panel)
    future_changed = panel.copy()
    m = future_changed["ts"] > cut
    future_changed.loc[m, ["open", "high", "low", "close"]] *= 3.0     # rewrite the future
    b = build_features(future_changed)
    ka = a[a["ts"] <= cut].set_index(["ts", "symbol"]).sort_index()
    kb = b[b["ts"] <= cut].set_index(["ts", "symbol"]).sort_index()
    pd.testing.assert_frame_equal(ka[NUMERIC], kb[NUMERIC])


def _preds(prices):
    ts = pd.date_range("2024-01-01", periods=len(prices), freq="h")
    p = np.asarray(prices, float)
    o = np.r_[p[0], p[:-1]]
    return pd.DataFrame({"ts": ts, "symbol": "AAAUSDT", "open": o, "high": np.maximum(o, p),
                         "low": np.minimum(o, p), "close": p})


def _signal(preds, i=0):
    return pd.DataFrame({"ts": [preds["ts"].iloc[i]], "symbol": ["AAAUSDT"], "side": [1], "score": [0.9], "conf": [0.0]})


def test_exact_sim_time_exit_pnl():
    prices = [100] * 3 + [110] * 30           # entry at open of bar 1 (=100), exit at bar 24's close (=110)
    preds = _preds(prices)
    cfg = SimConfig(capital=1000, max_positions=1, stop_loss=None, take_profit=None, size_boost=0.0, hold_h=24)
    eq, tr = exact_sim(preds, _signal(preds), cfg)
    assert len(tr) == 1 and tr["reason"].iloc[0] == "time"
    assert eq.iloc[-1] == pytest.approx(1000 + 1000 / (1 + C.COST) * (0.10 - 1.1 * C.COST) , rel=2e-3)


def test_stop_loss_caps_the_loss():
    prices = [100, 100, 90, 90, 90, 90]       # -10% crash on bar 2
    preds = _preds(prices)
    cfg = SimConfig(capital=1000, max_positions=1, stop_loss=0.03, take_profit=None, size_boost=0.0)
    _, tr = exact_sim(preds, _signal(preds), cfg)
    assert tr["reason"].iloc[0] == "stop"
    assert tr["exit"].iloc[0] <= 97.0 + 1e-9 and tr["ret"].iloc[0] > -0.15


def test_no_free_lunch_with_zero_signals():
    preds = _preds(np.linspace(100, 120, 50))
    sig = pd.DataFrame(columns=["ts", "symbol", "side", "score", "conf"])
    eq, tr = exact_sim(preds, sig, SimConfig(capital=500))
    assert (eq == 500).all() and tr.empty


def test_metrics_cagr():
    idx = pd.date_range("2024-01-01", periods=24 * 365 + 1, freq="h")
    eq = pd.Series(np.linspace(1000, 2000, len(idx)), index=idx)
    assert metrics(eq)["cagr"] == pytest.approx(1.0, abs=0.01)


def test_walk_forward_is_purged_and_ordered():
    ts = pd.Series(pd.date_range("2022-01-01", periods=24 * 900, freq="h"))
    folds = list(walk_forward_splits(ts))
    assert folds
    for tr, te in folds:
        assert ts[tr].max() + pd.Timedelta(hours=C.GAP_H) <= ts[te].min()
        assert not (tr & te).any()
