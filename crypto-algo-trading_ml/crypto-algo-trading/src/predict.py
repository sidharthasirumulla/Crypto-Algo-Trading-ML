"""Latest-signal generation: features (already incrementally updated) -> models -> trade list."""
from __future__ import annotations

import logging

import pandas as pd

from . import config as C
from .features import load_features
from .train import load_final

log = logging.getLogger(__name__)


def latest_signals(top_n: int = C.MAX_POSITIONS, thr: float = C.PROB_THRESHOLD) -> pd.DataFrame:
    """Score the most recent closed bar of every symbol and return the buy list."""
    bundle = load_final()
    df = load_features()
    last_ts = df["ts"].max()
    cur = df[df["ts"] == last_ts].copy()
    X = cur[bundle["features"]]
    for name in bundle["classifiers"]:
        cur[f"proba_{name}"] = bundle["models"][name].predict_proba(X)[:, 1]
    cur["proba_ens"] = cur[[f"proba_{n}" for n in bundle["classifiers"]]].mean(axis=1)
    cur["pred_ret_ridge"] = bundle["models"]["ridge"].predict(X)
    cur = cur.sort_values("proba_ens", ascending=False)
    cur["signal"] = (cur["proba_ens"] >= thr) & (cur["proba_ens"].rank(ascending=False, method="first") <= top_n)
    cur["entry_after"] = last_ts + pd.Timedelta(hours=1)
    cols = ["ts", "entry_after", "symbol", "close", "proba_ens", "pred_ret_ridge", "signal"] + \
           [f"proba_{n}" for n in bundle["classifiers"]]
    out = cur[cols].reset_index(drop=True)
    out.to_csv(C.REPORT_DIR / "latest_signals.csv", index=False)
    log_p = C.REPORT_DIR / "signal_log.csv"
    out[out["signal"]].to_csv(log_p, mode="a", header=not log_p.exists(), index=False)
    log.info("latest bar %s: %d buy signals (models trained until %s)", last_ts, int(out["signal"].sum()),
             bundle["trained_until"])
    return out
