"""Monitoring dashboard:  streamlit run dashboard/app.py

Reads the small report files written by the pipeline (REPORT_DIR) and the equity-curve file in
DATA_DIR/processed, so it can run next to the cron job and refresh live (the app re-reads files
every 60 s). To make it public: deploy the container on any VM / Cloud Run / Streamlit Community
Cloud and mount the same REPORT_DIR / DATA_DIR volume (see deploy/README.md).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config as C, store  # noqa: E402

st.set_page_config(page_title="Crypto algo-trading monitor", layout="wide")
st.title("Crypto algo-trading monitor")
R = C.REPORT_DIR


@st.cache_data(ttl=60)
def csv(name, **kw):
    p = R / name
    return pd.read_csv(p, **kw) if p.exists() else None


info = R / "run_info.json"
if info.exists():
    i = json.loads(info.read_text())
    st.caption(f"Last simulation run: {i['run_at']} | test period {i['test_start']} -> {i['test_end']} | threshold {i['threshold_used']:.3f}")

st.header("Latest signals")
sig = csv("latest_signals.csv")
if sig is None:
    st.info("No signals yet - run `python -m src.pipeline predict`.")
else:
    st.dataframe(sig.style.apply(lambda r: ["background-color:#16351f" if r["signal"] else "" for _ in r], axis=1), use_container_width=True)

st.header("Strategy performance (out-of-sample, after costs)")
s = csv("strategy_summary.csv", index_col=0)
if s is not None:
    st.dataframe(s.round(3), use_container_width=True)
eq = store.read(store.path(C.PROC_DIR, "equity_curves"))
if eq is not None:
    e = eq.set_index("ts")
    st.line_chart(e / e.iloc[0])
    st.line_chart(e / e.cummax() - 1)

c1, c2 = st.columns(2)
with c1:
    st.header("Model quality per fold")
    m = csv("model_metrics.csv")
    if m is not None:
        st.dataframe(m.groupby("model")[["auc", "avg_precision", "prec_top10", "base_rate"]].mean().round(4))
        st.line_chart(m.pivot(index="fold", columns="model", values="auc"))
with c2:
    st.header("Feature importance")
    fi = csv("feature_importance.csv")
    if fi is not None:
        st.bar_chart(fi.head(20).set_index("feature")["importance"])

st.header("Signal history")
h = csv("signal_log.csv")
if h is not None:
    st.dataframe(h.tail(200), use_container_width=True)
