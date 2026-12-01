"""Known-answer tests for the extended analytics (Sharpe statistics, alpha/beta, permutation test)."""
import numpy as np
import pandas as pd
import pytest

from src import analytics as A
from src import config as C


def _daily(mu, sd, n=900, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sd, n), index=pd.date_range("2023-01-01", periods=n, freq="D"))


def _equity_from_daily(r, start=1000.0):
    idx = pd.date_range(r.index[0] - pd.Timedelta(days=1), r.index[-1], freq="D")
    return pd.Series(start * np.r_[1.0, (1 + r.values).cumprod()], index=idx)


def test_sharpe_matches_formula():
    r = _daily(0.001, 0.02)
    assert A.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(365), rel=1e-9)


def test_psr_is_half_on_average_for_zero_edge_and_high_for_real_edge():
    # one zero-edge sample can have any Sharpe by chance, so average over many independent samples
    avg = np.mean([A.probabilistic_sharpe(_daily(0.0, 0.02, seed=s)) for s in range(60)])
    assert 0.4 < avg < 0.6
    assert A.probabilistic_sharpe(_daily(0.004, 0.01, seed=2)) > 0.99


def test_deflated_sharpe_is_not_above_psr():
    r = _daily(0.0015, 0.02, seed=3)
    others = [A.sharpe(_daily(0.0, 0.02, seed=s)) for s in range(4, 9)]
    assert A.deflated_sharpe(r, others + [A.sharpe(r)], n_trials=20) <= A.probabilistic_sharpe(r) + 1e-12


def test_bootstrap_ci_contains_point_estimate_and_is_ordered():
    r = _daily(0.001, 0.02, seed=5)
    lo, hi = A.bootstrap_sharpe_ci(r, n_boot=500)
    assert lo < A.sharpe(r) < hi


def test_alpha_beta_recovers_planted_values():
    rb = _daily(0.0005, 0.03, seed=6)
    noise = _daily(0.0, 0.002, seed=7)
    noise = noise - noise.mean()                                     # exact zero-mean noise -> exact planted alpha
    rs = 0.0004 + 0.5 * rb + noise                                   # alpha 4bp/day, beta 0.5
    ab = A.alpha_beta(rs, rb)
    assert ab["beta"] == pytest.approx(0.5, abs=0.02)
    assert ab["alpha_ann"] == pytest.approx(0.0004 * 365, abs=0.03)
    assert ab["r2"] > 0.9


def test_drawdown_and_duration():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    e = pd.Series([100, 120, 90, 95, 100, 130], index=idx, dtype=float)
    assert A.drawdown(e).min() == pytest.approx(90 / 120 - 1)
    assert A.max_dd_duration_days(e) == 3                            # below the 120 peak on days 3,4,5


def test_monthly_returns_compound_to_total():
    r = _daily(0.001, 0.01, n=200, seed=8)
    e = _equity_from_daily(r)
    m = A.monthly_returns(e).stack()
    assert (1 + m).prod() - 1 == pytest.approx(e.iloc[-1] / e.iloc[0] - 1, rel=1e-6)


def _panel(signal_strength, n_hours=1500, n_sym=8, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n_hours, freq="h")
    rows = []
    for s in range(n_sym):
        fut = rng.normal(0.0, 0.03, n_hours)
        proba = np.clip(0.45 + signal_strength * fut + rng.normal(0, 0.05, n_hours), 0.01, 0.99)
        rows.append(pd.DataFrame({"ts": ts, "symbol": f"S{s}USDT", C.TO_PREDICT_REG: fut, "proba_ens": proba, "fold": 1}))
    return pd.concat(rows, ignore_index=True)


def test_permutation_test_detects_planted_ranking_skill():
    real = A.random_signal_test(_panel(6.0), thr=0.55, n_perm=200)
    assert real["actual"] > real["null_p95"] and real["p_value"] < 0.05


def test_permutation_test_does_not_flatter_pure_noise():
    noise = A.random_signal_test(_panel(0.0, seed=11), thr=0.55, n_perm=200)
    assert noise["p_value"] > 0.05


def test_performance_table_runs_and_flags_benchmarks():
    r = _daily(0.001, 0.02, seed=9)
    eq = {"S1 test": _equity_from_daily(r), "BTC buy&hold": _equity_from_daily(_daily(0.0005, 0.03, seed=10))}
    t = A.performance_table(eq)
    assert "dsr" in t.columns and np.isnan(t.loc["BTC buy&hold", "dsr"])
    c = A.benchmark_comparison(eq)
    assert ("S1 test", "BTC buy&hold") in c.index and 0 <= c["p_sharpe_beats"].iloc[0] <= 1
