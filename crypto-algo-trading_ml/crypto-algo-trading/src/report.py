"""Plots + CSV reports written to REPORT_DIR (small files, safe to commit)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .simulate import rolling_returns


def plot_equity(equities: dict[str, pd.Series], path=None):
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for n, e in equities.items():
        bench = "buy&hold" in n
        ax[0].plot(e.index, e / e.iloc[0], label=n, ls="--" if bench else "-", lw=1.2 if bench else 1.6)
        ax[1].plot(e.index, e / e.cummax() - 1, lw=1)
    ax[0].set_title("Equity curves (normalised, after fees & slippage)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].set_title("Drawdown"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path or C.REPORT_DIR / "equity_curves.png", dpi=120); plt.close(fig)


def plot_rolling(equities: dict[str, pd.Series], days: int = 30, path=None):
    fig, ax = plt.subplots(figsize=(11, 4))
    for n, e in equities.items():
        rolling_returns(e, days).plot(ax=ax, label=n, lw=1)
    ax.axhline(0, c="k", lw=.5); ax.set_title(f"Rolling {days}-day returns"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path or C.REPORT_DIR / "rolling_30d.png", dpi=120); plt.close(fig)


def plot_precision_by_symbol(tbl: pd.DataFrame, path=None):
    t = tbl.dropna(subset=["precision"]).sort_values("precision")
    fig, ax = plt.subplots(figsize=(8, max(4, len(t) * .25)))
    ax.barh(t.index, t["precision"]); ax.axvline(t["base_rate"].mean(), c="r", ls="--", label="avg base rate")
    ax.set_title("Signal precision by ticker"); ax.legend()
    fig.tight_layout(); fig.savefig(path or C.REPORT_DIR / "precision_by_symbol.png", dpi=120); plt.close(fig)


def plot_importance(imp: pd.DataFrame, top: int = 20, path=None):
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(t["feature"], t["importance"])
    ax.set_title("Feature importance (tree model)"); fig.tight_layout()
    fig.savefig(path or C.REPORT_DIR / "feature_importance.png", dpi=120); plt.close(fig)
