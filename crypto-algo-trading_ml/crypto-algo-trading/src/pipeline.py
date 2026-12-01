"""End-to-end workflow CLI.

    python -m src.pipeline download   --source api|synthetic|file
    python -m src.pipeline features
    python -m src.pipeline train      [--no-tune] [--models lr rf xgb mlp]
    python -m src.pipeline simulate   [--threshold 0.55]
    python -m src.pipeline predict    [--notify]
    python -m src.pipeline eda                         # deep EDA tables + figures (reports/eda/)
    python -m src.pipeline analyze    [--n-perm 500]   # extended metrics, benchmark tests, cost sensitivity
    python -m src.pipeline results                     # RESULTS.md (+ README results block) from reports/
    python -m src.pipeline all        --source api     # what cron runs
    python -m src.pipeline full       --source api     # research run: everything above, in order

Two regimes
-----------
api / synthetic : refresh raw data (incrementally) and recompute features for the new rows
file            : no downloading; reuse the feature file already on disk / Drive
                  (optionally fetched from FEATURES_URL on first use)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import pandas as pd

from . import config as C
from . import store
from .data_loader import download_all, load_panel, make_synthetic
from .analytics import analyze
from .eda import run_eda
from .features import load_features, training_frame, update_features
from .results import write_results
from .notify import notify_signals
from .predict import latest_signals
from .report import plot_equity, plot_importance, plot_precision_by_symbol, plot_rolling
from .simulate import add_vector_sims, error_analysis, run_strategies, vector_summary
from .train import CLASSIFIERS, feature_importance, fit_final, walk_forward_predict

log = logging.getLogger("pipeline")
PRED_PATH = store.path(C.PROC_DIR, "predictions")


# ------------------------------------------------------------------ stages
def stage_download(source: str, n_symbols: int | None = None, synthetic_days: int = 900):
    if source == "api":
        download_all(C.SYMBOLS[:n_symbols] if n_symbols else None)
        C.set_data_source("real")
    elif source == "synthetic":
        make_synthetic(n_symbols or 10, synthetic_days)
        C.set_data_source("synthetic")
    elif source == "file":
        ensure_features_file()
    else:
        raise ValueError(source)


def ensure_features_file():
    """`file` regime: make sure a feature file exists, downloading it from FEATURES_URL if needed."""
    p = store.path(C.PROC_DIR, "features")
    if p.exists():
        return p
    url = os.getenv("FEATURES_URL")
    if not url:
        raise FileNotFoundError(f"{p} missing and FEATURES_URL not set (put the shared-drive file there)")
    import requests
    log.info("downloading features from %s", url)
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    p.write_bytes(r.content)
    return p


def stage_features() -> pd.DataFrame:
    df = update_features(lambda since: load_panel(since))
    log.info("features: %d rows, %d symbols, %s -> %s", len(df), df["symbol"].nunique(), df["ts"].min(), df["ts"].max())
    return df


def stage_train(models=CLASSIFIERS, tune: bool = True, n_trials: int = 15):
    df = training_frame(load_features())
    log.info("training frame: %d rows", len(df))
    preds, met, params = walk_forward_predict(df, models=models, tune_models=("xgb", "rf") if tune else (),
                                              n_trials=n_trials)
    store.write(preds, PRED_PATH)
    met.to_csv(C.REPORT_DIR / "model_metrics.csv", index=False)
    (C.REPORT_DIR / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    bundle = fit_final(df, models=models, params=params)
    imp = feature_importance(bundle)
    imp.to_csv(C.REPORT_DIR / "feature_importance.csv", index=False)
    plot_importance(imp)
    log.info("model metrics (mean over folds):\n%s",
             met.groupby("model")[["auc", "avg_precision", "prec_top10", "base_rate"]].mean().round(4))
    return preds


def stage_simulate(thr: float = C.PROB_THRESHOLD):
    preds = store.read(PRED_PATH)
    if preds is None:
        raise FileNotFoundError("run `train` first")
    models = [c.removeprefix("proba_") for c in preds.columns if c.startswith("proba_")]
    sim_df = add_vector_sims(preds, models, thr=thr)
    vs = vector_summary(sim_df, models)
    vs.to_csv(C.REPORT_DIR / "vector_sims.csv", index=False)
    summary, equities, trades, used_thr = run_strategies(preds, "proba_ens", thr)
    summary.to_csv(C.REPORT_DIR / "strategy_summary.csv")
    for n, t in trades.items():
        t.to_csv(C.REPORT_DIR / f"trades_{n.split()[0]}.csv", index=False)
    store.write(pd.DataFrame({n: e for n, e in equities.items()}).reset_index(names="ts"),
                store.path(C.PROC_DIR, "equity_curves"))
    plot_equity(equities)
    plot_rolling(equities)
    ea = error_analysis(preds, "proba_ens", used_thr)
    for k, v in ea.items():
        v.to_csv(C.REPORT_DIR / f"errors_{k}.csv")
    plot_precision_by_symbol(ea["symbol"])
    (C.REPORT_DIR / "run_info.json").write_text(json.dumps(
        {"threshold_used": used_thr, "data_source": C.data_source(), "run_at": str(pd.Timestamp.now("UTC")),
         "n_symbols": int(preds["symbol"].nunique()), "n_folds": int(preds["fold"].nunique()),
         "test_start": str(preds["ts"].min()), "test_end": str(preds["ts"].max())}, indent=2))
    pd.set_option("display.width", 200)
    log.info("vector sims:\n%s", vs.round(4).to_string(index=False))
    log.info("exact simulation summary:\n%s",
             summary[["total_return", "cagr", "sharpe", "max_drawdown", "n_trades", "win_rate"]].round(3))
    return summary


def stage_eda(with_mi: bool = True):
    df = load_features()
    return run_eda(df, training_frame(df), with_mi=with_mi)


def stage_analyze(n_perm: int = 500, with_costs: bool = True):
    """Extended performance analytics on the stored predictions / equity curves (no retraining)."""
    preds = store.read(PRED_PATH)
    eqs = store.read(store.path(C.PROC_DIR, "equity_curves"))
    if preds is None or eqs is None:
        raise FileNotFoundError("run `train` and `simulate` first")
    equities = {c: eqs.set_index("ts")[c].dropna() for c in eqs.columns if c != "ts"}
    trades = {}
    for n in equities:
        f = C.REPORT_DIR / f"trades_{n.split()[0]}.csv"
        if "buy&hold" not in n and f.exists():
            trades[n] = pd.read_csv(f, parse_dates=["entry_ts", "exit_ts"])
    thr = json.loads((C.REPORT_DIR / "run_info.json").read_text())["threshold_used"]
    res = analyze(equities, trades, preds, "proba_ens", thr, n_perm=n_perm, with_costs=with_costs)
    log.info("random-signal permutation test: actual %.4f vs null %.4f (p=%.3f)", res["random"]["actual"],
             res["random"]["null_mean"], res["random"]["p_value"])
    return res


def stage_results():
    return write_results(C.REPORT_DIR)


def stage_predict(notify: bool = False):
    sig = latest_signals()
    print(sig.head(10).to_string(index=False))
    if notify:
        notify_signals(sig)
    return sig


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "features", "train", "simulate", "predict", "eda", "analyze", "results",
                                      "all", "full"])
    ap.add_argument("--source", choices=["api", "synthetic", "file"], default="api")
    ap.add_argument("--n-symbols", type=int, help="use only the first N symbols (quick runs)")
    ap.add_argument("--synthetic-days", type=int, default=900)
    ap.add_argument("--models", nargs="+", default=CLASSIFIERS)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--n-trials", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=C.PROB_THRESHOLD)
    ap.add_argument("--n-perm", type=int, default=500, help="permutations for the random-signal test")
    ap.add_argument("--notify", action="store_true", help="send Telegram message with the latest signals")
    ap.add_argument("--retrain", action="store_true", help="in `all`: also retrain (default: only when no model exists)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.stage in ("download", "all", "full"):
        stage_download(a.source, a.n_symbols, a.synthetic_days)
    if a.stage == "features" or (a.stage in ("all", "full") and a.source != "file"):
        stage_features()
    if a.stage == "full":
        stage_train(a.models, not a.no_tune, a.n_trials)
        stage_simulate(a.threshold)
        stage_eda()
        stage_analyze(a.n_perm)
        stage_results()
        stage_predict(False)
        return 0
    if a.stage == "eda":
        stage_eda()
    if a.stage == "analyze":
        stage_analyze(a.n_perm)
    if a.stage == "results":
        stage_results()
    if a.stage == "train":
        stage_train(a.models, not a.no_tune, a.n_trials)
    if a.stage == "all":
        if a.retrain or not (C.MODEL_DIR / "bundle.joblib").exists():
            stage_train(a.models, not a.no_tune, a.n_trials)
            stage_simulate(a.threshold)
        stage_predict(a.notify)
    if a.stage == "simulate":
        stage_simulate(a.threshold)
    if a.stage == "predict":
        stage_predict(a.notify)


if __name__ == "__main__":
    sys.exit(main())
