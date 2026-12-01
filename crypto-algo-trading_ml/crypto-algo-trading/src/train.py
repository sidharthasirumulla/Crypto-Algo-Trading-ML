"""Modelling: walk-forward validation, several models, hyper-parameter tuning, ensemble.

Models
------
lr      LogisticRegression (baseline, scaled)
rf      RandomForestClassifier (lecture model)
xgb     XGBoost classifier (falls back to sklearn HistGradientBoosting if xgboost is missing)
ridge   Ridge regression on the forward return (regression variant)
mlp     small neural net (sklearn MLP; deep-learning stand-in that needs no GPU/torch)

Validation is an *expanding-window walk-forward* with a purge gap equal to the label horizon,
so no training label overlaps the test period.
"""
from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import ALL_FEATURES, NUMERIC, DUMMIES

log = logging.getLogger(__name__)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False
try:
    import optuna
    HAS_OPTUNA = True
except ImportError:  # pragma: no cover
    HAS_OPTUNA = False

FEATS = ALL_FEATURES


# ------------------------------------------------------------------ models
def make_model(name: str, params: dict | None = None):
    p = dict(params or {})
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p.get("C", 0.1), max_iter=500))
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth", 8),
            min_samples_leaf=p.get("min_samples_leaf", 200), max_features=p.get("max_features", 0.3),
            max_samples=p.get("max_samples", 0.3), n_jobs=-1, random_state=C.SEED)
    if name == "xgb":
        if HAS_XGB:
            return XGBClassifier(
                n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth", 4),
                learning_rate=p.get("learning_rate", 0.05), subsample=p.get("subsample", 0.7),
                colsample_bytree=p.get("colsample_bytree", 0.7), min_child_weight=p.get("min_child_weight", 50),
                reg_lambda=p.get("reg_lambda", 5.0), tree_method="hist", n_jobs=-1,
                eval_metric="logloss", random_state=C.SEED)
        return HistGradientBoostingClassifier(
            max_iter=p.get("n_estimators", 200), max_depth=p.get("max_depth", 4),
            learning_rate=p.get("learning_rate", 0.05), min_samples_leaf=p.get("min_child_weight", 200),
            l2_regularization=p.get("reg_lambda", 5.0), random_state=C.SEED)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=60, random_state=C.SEED))
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1000.0)))
    raise ValueError(name)


CLASSIFIERS = ["lr", "rf", "xgb", "mlp"]


# ------------------------------------------------------------------ splits
def walk_forward_splits(ts: pd.Series, n_splits=C.N_SPLITS, test_days=C.TEST_DAYS,
                        min_train_days=C.MIN_TRAIN_DAYS, gap_h=C.GAP_H):
    """Yield (train_mask, test_mask). The LAST ``n_splits`` test windows end at the last timestamp."""
    end = ts.max()
    for k in range(n_splits, 0, -1):
        t_end = end - pd.Timedelta(days=test_days * (k - 1))
        t_start = t_end - pd.Timedelta(days=test_days)
        train = ts < (t_start - pd.Timedelta(hours=gap_h))
        test = (ts >= t_start) & (ts < t_end if k > 1 else ts <= t_end)
        if train.any() and (ts[train].max() - ts[train].min()).days >= min_train_days:
            yield train.values, test.values
        elif train.any():
            log.warning("fold %d skipped: only %d training days", k, (ts[train].max() - ts[train].min()).days)


# ------------------------------------------------------------------ tuning
def precision_at_top(y, p, q=0.9):
    thr = np.quantile(p, q)
    sel = p >= thr
    return float(y[sel].mean()) if sel.any() else 0.0


def tune(name: str, X: pd.DataFrame, y: pd.Series, ts: pd.Series, n_trials: int = 15) -> dict:
    """Tune on the FIRST training window only (inner time split) so test folds stay untouched."""
    cut = ts.quantile(0.75)
    tr, va = (ts < cut - pd.Timedelta(hours=C.GAP_H)).values, (ts >= cut).values
    space = {
        "xgb": lambda t: dict(max_depth=t.suggest_int("max_depth", 2, 6),
                              learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                              n_estimators=t.suggest_int("n_estimators", 100, 400, step=50),
                              min_child_weight=t.suggest_int("min_child_weight", 20, 400, log=True),
                              reg_lambda=t.suggest_float("reg_lambda", 0.5, 30, log=True)),
        "rf": lambda t: dict(max_depth=t.suggest_int("max_depth", 4, 12),
                             min_samples_leaf=t.suggest_int("min_samples_leaf", 50, 1000, log=True),
                             max_features=t.suggest_float("max_features", 0.1, 0.6)),
    }[name]

    def score(params):
        m = make_model(name, params).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        return roc_auc_score(y[va], p) + 0.5 * average_precision_score(y[va], p)

    if HAS_OPTUNA:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
        study.optimize(lambda t: score(space(t)), n_trials=n_trials, show_progress_bar=False)
        best = study.best_params
    else:  # tiny random search fallback
        rng = np.random.default_rng(C.SEED)
        best, best_s = {}, -1
        grid = {"xgb": dict(max_depth=[2, 3, 4, 5], learning_rate=[0.02, 0.05, 0.1], n_estimators=[100, 200, 300],
                            min_child_weight=[50, 150, 400], reg_lambda=[1.0, 5.0, 20.0]),
                "rf": dict(max_depth=[4, 6, 8, 10], min_samples_leaf=[100, 300, 800], max_features=[0.2, 0.4, 0.6])}[name]
        for _ in range(min(n_trials, 8)):
            cand = {k: v[rng.integers(len(v))] for k, v in grid.items()}
            s = score(cand)
            if s > best_s:
                best, best_s = cand, s
    log.info("tuned %s -> %s", name, best)
    return best


# ------------------------------------------------------------------ walk-forward
def walk_forward_predict(df: pd.DataFrame, models=CLASSIFIERS, tune_models=("xgb",), n_trials=15,
                         params: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (predictions on all test windows, metrics per fold/model, tuned params)."""
    df = df.sort_values("ts").reset_index(drop=True)
    X, y, yr, ts = df[FEATS], df[C.TO_PREDICT], df[C.TO_PREDICT_REG], df["ts"]
    folds = list(walk_forward_splits(ts))
    if not folds:
        raise RuntimeError("Not enough history for walk-forward (need > MIN_TRAIN_DAYS + one test window).")
    params = dict(params or {})
    first_tr = folds[0][0] & (np.arange(len(df)) % C.TRAIN_STRIDE == 0)
    for m in tune_models:
        if m in models and m not in params:
            params[m] = tune(m, X[first_tr], y[first_tr], ts[first_tr], n_trials=n_trials)

    preds, metrics = [], []
    for i, (tr_mask, te_mask) in enumerate(folds, 1):
        tr = tr_mask & (np.arange(len(df)) % C.TRAIN_STRIDE == 0)
        out = df.loc[te_mask, ["ts", "symbol", "open", "high", "low", "close", C.TO_PREDICT, C.TO_PREDICT_REG,
                               "btc_vol_24h", "vol_ratio", "btc_ret_24h"]].copy()
        out["fold"] = i
        for name in models:
            m = make_model(name, params.get(name)).fit(X[tr], y[tr])
            out[f"proba_{name}"] = m.predict_proba(X[te_mask])[:, 1]
            yt = y[te_mask].values
            metrics.append(dict(fold=i, model=name, auc=roc_auc_score(yt, out[f"proba_{name}"]),
                                avg_precision=average_precision_score(yt, out[f"proba_{name}"]),
                                base_rate=yt.mean(), prec_top10=precision_at_top(yt, out[f"proba_{name}"].values),
                                n_test=int(te_mask.sum()), test_start=out["ts"].min()))
        rg = make_model("ridge", params.get("ridge")).fit(X[tr], yr[tr])
        out["pred_ret_ridge"] = rg.predict(X[te_mask])
        preds.append(out)
        log.info("fold %d/%d done (train %d, test %d)", i, len(folds), tr.sum(), te_mask.sum())
    preds = pd.concat(preds, ignore_index=True)
    pc = [f"proba_{m}" for m in models]
    # rank-free ensemble: plain mean of calibrated-ish probabilities
    preds["proba_ens"] = preds[pc].mean(axis=1)
    return preds, pd.DataFrame(metrics), params


# ------------------------------------------------------------------ final models (for live predictions)
def fit_final(df: pd.DataFrame, models=CLASSIFIERS, params: dict | None = None) -> dict:
    df = df.sort_values("ts").reset_index(drop=True)
    tr = np.arange(len(df)) % C.TRAIN_STRIDE == 0
    X, y = df.loc[tr, FEATS], df.loc[tr, C.TO_PREDICT]
    fitted = {n: make_model(n, (params or {}).get(n)).fit(X, y) for n in models}
    fitted["ridge"] = make_model("ridge").fit(X, df.loc[tr, C.TO_PREDICT_REG])
    bundle = {"models": fitted, "features": FEATS, "trained_until": df["ts"].max(),
              "params": params or {}, "classifiers": list(models)}
    joblib.dump(bundle, C.MODEL_DIR / "bundle.joblib")
    return bundle


def load_final() -> dict:
    p = C.MODEL_DIR / "bundle.joblib"
    if not p.exists():
        raise FileNotFoundError("no trained models - run `python -m src.pipeline train`")
    return joblib.load(p)


def feature_importance(bundle: dict) -> pd.DataFrame:
    """Impurity importance of the first tree model available (RF preferred)."""
    out = pd.DataFrame({"feature": bundle["features"], "importance": 0.0})
    for name in ("rf", "xgb"):
        m = bundle["models"].get(name)
        if m is not None and hasattr(m, "feature_importances_"):
            out["importance"], out["source"] = m.feature_importances_, name
            break
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
