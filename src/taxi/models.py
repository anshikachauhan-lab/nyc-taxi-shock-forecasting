"""
Step 4-5: baselines and gradient boosting, plus (NEW) tuning on a validation window.

Every model is a `fit_predict(X_train, y_train, X_test) -> predictions` function, so the same
backtest code runs baselines, LightGBM and every retraining policy.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .dataset import FEATURES, I

try:
    import lightgbm as lgb
except ImportError:            # the team notebook falls back the same way
    lgb = None


# ---------------------------------------------------------------- baselines (Step 4)
def fp_seasonal_week(X_tr, y_tr, X_te):
    return X_te[:, I["same_hour_week"]]


def fp_seasonal_day(X_tr, y_tr, X_te):
    return X_te[:, I["same_hour_day"]]


def make_fp_hist_avg(Z: int):
    def fp(X_tr, y_tr, X_te):
        key = lambda X: (X[:, I["zone"]] * 168 + X[:, I["dayofweek"]] * 24 + X[:, I["hour_of_day"]]).astype(int)
        k_tr, k_te = key(X_tr), key(X_te)
        sums = np.bincount(k_tr, weights=y_tr, minlength=Z * 168)
        cnt = np.bincount(k_tr, minlength=Z * 168)
        return np.where(cnt > 0, sums / np.maximum(cnt, 1), y_tr.mean())[k_te]
    return fp


def baselines(Z: int) -> dict:
    return {"seasonal naive (same hour last week)": fp_seasonal_week,
            "seasonal naive (same hour, nearest day)": fp_seasonal_day,
            "historical average (static)": make_fp_hist_avg(Z)}


# ---------------------------------------------------------------- LightGBM (Step 5)
def make_fp_gbm(params: dict | None = None, log: list | None = None):
    """Team settings by default. `log` collects fit seconds (the 'cost' of a retraining policy)."""
    p = dict(C.TEAM_GBM, **(params or {}))

    def fit_predict(X_tr, y_tr, X_te):
        t0 = time.time()
        if lgb is not None:
            m = lgb.LGBMRegressor(**p)
            m.fit(X_tr, y_tr, categorical_feature=[I["zone"]])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(loss="poisson", max_iter=p["n_estimators"],
                                              learning_rate=p["learning_rate"], max_leaf_nodes=p["num_leaves"],
                                              min_samples_leaf=p["min_child_samples"],
                                              categorical_features=[I["zone"]])
            m.fit(X_tr, y_tr)
        if log is not None:
            log.append(time.time() - t0)
        fit_predict.last_model = m
        return m.predict(X_te)
    return fit_predict


# ---------------------------------------------------------------- tuning (NEW)
def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def tune_gbm(ctx, ds, grid=None, max_trees=None, out_dir=None) -> tuple[dict, pd.DataFrame]:
    """Choose LightGBM settings on a validation window that lies before TEST_START.

    Train Jan 2018 - Mar 2019, validate Apr - Jun 2019, early stopping on the validation loss.
    Reports train and validation WAPE for each setting, which is the overfitting-vs-underfitting
    evidence the blog rubric asks for. Returns the best settings with the tree count fixed.
    """
    assert lgb is not None, "tuning needs lightgbm (pip install lightgbm)"
    grid = grid or C.TUNE_GRID
    max_trees = max_trees or C.MAX_TREES
    hrs = ctx.hours
    h_idx = ds["hour_idx"]
    a = hrs.searchsorted(pd.Timestamp(C.TUNE_TRAIN_END))
    b = hrs.searchsorted(pd.Timestamp(C.TUNE_VAL_END))
    ok = ds["valid"] & ~ctx.dst_hour[h_idx]
    tr, va = ok & (h_idx < a), ok & (h_idx >= a) & (h_idx < b)
    rows = []
    for g in grid:
        t0 = time.time()
        p = dict(C.TEAM_GBM, **g, n_estimators=max_trees)
        m = lgb.LGBMRegressor(**p)
        m.fit(ds["X"][tr], ds["y_fit"][tr], categorical_feature=[I["zone"]],
              eval_set=[(ds["X"][va], ds["y_fit"][va])],
              callbacks=[lgb.early_stopping(C.EARLY_STOP, verbose=False)])
        best = int(m.best_iteration_ or max_trees)
        pt = np.clip(m.predict(ds["X"][tr], num_iteration=best), 0, None) * ds["scale"][tr]
        pv = np.clip(m.predict(ds["X"][va], num_iteration=best), 0, None) * ds["scale"][va]
        rows.append(dict(**g, best_trees=best, train_wape=wape(ds["y_true"][tr], pt),
                         val_wape=wape(ds["y_true"][va], pv), seconds=round(time.time() - t0, 1)))
        print(f"  {g} -> {best} trees, train WAPE {rows[-1]['train_wape']:.3f}, "
              f"val WAPE {rows[-1]['val_wape']:.3f} ({rows[-1]['seconds']}s)", flush=True)
    res = pd.DataFrame(rows)
    res["gap_val_minus_train"] = res["val_wape"] - res["train_wape"]
    best = res.loc[res["val_wape"].idxmin()]
    params = {k: (int(best[k]) if k in ("num_leaves", "min_child_samples") else best[k]) for k in grid[0]}
    params["n_estimators"] = int(best["best_trees"])
    if out_dir is not None:
        res.to_csv(out_dir / f"tuning_h{ds['h']}_{'norm' if ds['normalize'] else 'raw'}.csv", index=False)
        (out_dir / f"best_params_h{ds['h']}.json").write_text(json.dumps(params, indent=1))
    return params, res


def feature_importance(model) -> pd.DataFrame:
    gain = model.booster_.feature_importance(importance_type="gain")
    names = list(FEATURES)
    names[FEATURES.index("roll168")] = "roll168 (log level if normalized)"
    df = pd.DataFrame({"feature": names, "gain": gain})
    df["share"] = df["gain"] / df["gain"].sum()
    return df.sort_values("share", ascending=False)
