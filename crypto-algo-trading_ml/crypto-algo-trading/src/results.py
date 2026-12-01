"""Turn the CSV/JSON files in REPORT_DIR into a readable RESULTS.md and (optionally) the README results block.

Nothing here is typed in by hand: every number comes from files written by `simulate` / `analyze`, and the
verdict flags are computed by fixed rules, so the write-up can never drift away from the evidence.
The report starts with the DATA SOURCE (real vs synthetic) so smoke-test numbers cannot be mistaken for results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _pct(x, d=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _num(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def _read(d: Path, name: str, **kw):
    p = d / name
    return pd.read_csv(p, **kw) if p.exists() else None


def _short(n: str) -> str:
    """'S3 top-3 + stop/target ...' -> 'S3'; benchmarks keep their name."""
    return n if "buy&hold" in n else n.split(" ")[0]


def _legend(names) -> str:
    rows = [f"**{_short(n)}** = {n.split(' ', 1)[1]}" for n in names if "buy&hold" not in n]
    return "Strategies: " + "; ".join(rows) + "." if rows else ""


def build_results_md(report_dir: Path | None = None) -> str:
    d = Path(report_dir or C.REPORT_DIR)
    info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
    src = info.get("data_source", C.data_source())
    perf = _read(d, "performance_extended.csv", index_col=0)
    comp = _read(d, "benchmark_comparison.csv", index_col=[0, 1])
    folds = _read(d, "fold_performance.csv", index_col=0)
    cost = _read(d, "cost_sensitivity.csv")
    met = _read(d, "model_metrics.csv")
    rs = json.loads((d / "random_signal_test.json").read_text()) if (d / "random_signal_test.json").exists() else None
    L: list[str] = []

    if src == "synthetic":
        L += ["> ## WARNING - SYNTHETIC DATA", ">",
              "> Everything below comes from the offline *synthetic* generator (random walks with a planted weak signal).",
              "> It exercises the code; it says **nothing** about real markets and must not be quoted as a result.",
              "> Run `make real` (needs internet) to produce real-market numbers in `reports/`.", ""]
    elif src == "real":
        L += ["> Data source: **real** (Binance spot klines, Binance futures funding, alternative.me Fear & Greed).", ""]
    else:
        L += [f"> Data source: **{src}** (provenance not recorded for this run).", ""]

    if info:
        L += [f"Test period (all walk-forward windows pooled): **{info.get('test_start', '?')[:10]} -> {info.get('test_end', '?')[:10]}**, "
              f"{info.get('n_folds', '?')} folds, {info.get('n_symbols', '?')} symbols, probability threshold used "
              f"**{_num(info.get('threshold_used'), 3)}**, generated {info.get('run_at', '?')[:16]} UTC.", ""]

    if met is not None:
        m = met.groupby("model")[["auc", "avg_precision", "prec_top10", "base_rate"]].mean()
        m["edge_vs_base (top decile)"] = m["prec_top10"] - m["base_rate"]
        L += ["### 1. Model quality (mean over walk-forward folds)", "",
              _md_table(m.round(4)), "",
              "AUC per fold (a stable edge should stay above 0.5 in every fold):", "",
              _md_table(met.pivot(index="fold", columns="model", values="auc").round(3)), ""]

    if perf is not None:
        legend = _legend(perf.index)
        perf_full = perf
        perf = perf.copy()
        perf.index = perf.index.map(_short)               # every column below aligns on the SAME short index
        t = pd.DataFrame(index=perf.index)
        t.index.name = "strategy"
        t["CAGR"] = perf["cagr"].map(_pct)
        t["Sharpe [95% CI]"] = [f"{_num(a)} [{_num(b)}, {_num(c)}]" for a, b, c in zip(perf["sharpe"], perf["sharpe_ci_lo"], perf["sharpe_ci_hi"])]
        t["Sortino"] = perf["sortino"].map(_num)
        t["Max DD"] = perf["max_drawdown"].map(_pct)
        t["DD days"] = perf["max_dd_days"].map(lambda x: _num(x, 0))
        t["Calmar"] = perf["calmar"].map(_num)
        t["PSR(>0)"] = perf["psr_vs_0"].map(_num)
        t["DSR"] = perf["dsr"].map(_num) if "dsr" in perf else "n/a"
        t["Exposure"] = perf["avg_exposure"].map(_pct)
        L += ["### 2. Strategies vs buy-and-hold benchmarks (after 0.10% fee + 0.05% slippage per side)", "", legend, "",
              _md_table(t), "",
              "Sharpe/Sortino use **daily** returns (x sqrt(365)); CI = 95% circular block bootstrap. PSR = probability the true Sharpe is > 0; "
              "DSR = same but deflated for having compared several strategies (>0.95 is the usual bar).", ""]

    if comp is not None:
        b = comp.xs("BTC buy&hold", level="benchmark") if "BTC buy&hold" in comp.index.get_level_values("benchmark") else comp
        b = b.copy()
        b.index = b.index.map(_short)
        t = pd.DataFrame(index=b.index)
        t.index.name = "strategy vs BTC buy&hold"
        t["excess CAGR"] = b["excess_cagr"].map(_pct)
        t["alpha (ann.)"] = b["alpha_ann"].map(_pct)
        t["alpha t-stat"] = b["alpha_t"].map(_num)
        t["beta"] = b["beta"].map(_num)
        t["info ratio"] = b["info_ratio"].map(_num)
        t["P(Sharpe > BTC)"] = b["p_sharpe_beats"].map(_num)
        L += ["### 3. Is the outperformance real? (daily returns, Newey-West t-stats, paired block bootstrap)", "", _md_table(t), ""]

    if folds is not None:
        f = folds.copy()
        f.columns = [c if c == "window" else _short(c) for c in f.columns]
        for c in f.columns[1:]:
            f[c] = f[c].map(_pct)
        L += ["### 4. Stability across walk-forward windows (return inside each test window)", "", _md_table(f), ""]

    if rs:
        L += ["### 5. Random-signal permutation test (ranking skill)", "",
              f"Real mean net return per trade **{_pct(rs['actual'], 2)}** over {rs['actual_trades']} trades vs "
              f"**{_pct(rs['null_mean'], 2)}** +/- {_pct(rs['null_std'], 2)} when the probabilities are shuffled across symbols inside each hour "
              f"({rs['n_perm']} shuffles): z = {_num(rs['z'])}, **p = {_num(rs['p_value'], 3)}**.", ""]

    if cost is not None:
        pv = cost.pivot(index="strategy", columns="cost_multiplier", values="total_return").map(_pct)
        pv.index = pv.index.map(_short)
        pv.columns = [f"{c:g}x cost" for c in pv.columns]
        L += ["### 6. Cost sensitivity (total return of the exact simulation)", "", _md_table(pv), ""]

    # ---- rule-based verdict (facts, not opinions)
    if perf is not None:
        perf = perf_full
        strat = perf[[("buy&hold" not in n) for n in perf.index]]
        if len(strat):
            best = strat["sharpe"].idxmax()
            p = strat.loc[best]
            btc = perf.loc["BTC buy&hold"] if "BTC buy&hold" in perf.index else None
            flags = [f"- Best strategy by Sharpe: **{_short(best)}** - CAGR {_pct(p['cagr'])}, Sharpe {_num(p['sharpe'])} "
                     f"[{_num(p['sharpe_ci_lo'])}, {_num(p['sharpe_ci_hi'])}], max drawdown {_pct(p['max_drawdown'])}."]
            if btc is not None:
                flags += [f"- BTC buy&hold over the same period: CAGR {_pct(btc['cagr'])}, Sharpe {_num(btc['sharpe'])}, max drawdown {_pct(btc['max_drawdown'])}.",
                          f"- Beats BTC buy&hold on CAGR: **{'yes' if p['cagr'] > btc['cagr'] else 'no'}**; on Sharpe: **{'yes' if p['sharpe'] > btc['sharpe'] else 'no'}**; "
                          f"on max drawdown: **{'yes' if p['max_drawdown'] > btc['max_drawdown'] else 'no'}**."]
            flags += [f"- Sharpe 95% CI excludes 0: **{'yes' if p['sharpe_ci_lo'] > 0 else 'no'}**; deflated Sharpe > 0.95: **{'yes' if p.get('dsr', 0) > 0.95 else 'no'}**."]
            if rs:
                flags += [f"- Ranking beats shuffled probabilities at 5%: **{'yes' if rs['p_value'] < 0.05 else 'no'}** (p = {_num(rs['p_value'], 3)})."]
            if folds is not None and best in folds.columns and "BTC buy&hold" in folds.columns:
                k = int((folds[best] > folds["BTC buy&hold"]).sum())
                pos = int((folds[best] > 0).sum())
                flags += [f"- Best strategy beat BTC in **{k} of {len(folds)}** windows and was positive in **{pos} of {len(folds)}**."]
            if cost is not None:
                c = cost[cost["strategy"] == best].set_index("cost_multiplier")["total_return"]
                if 2.0 in c.index:
                    flags += [f"- With 2x the assumed costs the best strategy returns {_pct(c[2.0])} (1x: {_pct(c.get(1.0, np.nan))}, 0x: {_pct(c.get(0.0, np.nan))})."]
            L += ["### Verdict flags (computed by fixed rules - interpret them in the README)", ""] + flags + [""]
    return "\n".join(L).strip() + "\n"


def write_results(report_dir: Path | None = None, readme: Path | None = None) -> str:
    """Write RESULTS.md next to the reports; replace the README block between the RESULTS markers if README exists."""
    d = Path(report_dir or C.REPORT_DIR)
    md = build_results_md(d)
    (d / "RESULTS.md").write_text(md)
    readme = Path(readme) if readme else C.ROOT / "README.md"
    if readme.exists() and d.resolve() == (C.ROOT / "reports").resolve():
        txt = readme.read_text()
        if START in txt and END in txt:
            block = f"{START}\n\n{md}\n{END}"
            readme.write_text(re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, txt, flags=re.S))
    return md
