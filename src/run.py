#!/usr/bin/env python3
"""
NYC taxi demand through a shock: the whole project, end to end.

    python run.py --stage all     --panel data/panel.parquet          # everything (hours on a CPU)
    python run.py --stage all     --panel data/panel.parquet --quick  # 15 zones, few trees: minutes
    python run.py --stage evaluate                                    # tables + figures from saved predictions

Stages, in order (each saves its predictions, so any stage can be rerun alone):
    data       build panel.parquet from the raw TLC files (skip if you already have it)
    check      leakage check on every feature table
    baselines  seasonal naive x2, historical average             (Step 4)
    gbm        LightGBM raw and normalized, 3 horizons, static   (Step 5)
    tune       NEW: choose LightGBM settings on Apr-Jun 2019    (Step 5b)
    policies   retraining policies, 24 hours ahead               (Step 6)
    drift      Page-Hinkley alarms, sensitivity, drift-triggered retrain (Step 7)
    fm         zero-shot foundation models                       (Step 8)
    evaluate   tables, significance tests, figures, summary.md   (Step 9)
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from taxi import config as C
from taxi import drift as D
from taxi import evaluate as E
from taxi import models as M
from taxi.dataset import build_dataset, check_no_lookahead, load_ctx, make_splits, splits_from_dates
from taxi.dataset import backtest
from taxi.store import Store

STAGES = ["data", "check", "baselines", "gbm", "tune", "policies", "drift", "fm", "evaluate"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------ stages
def stage_data(a):
    from taxi import data as P
    raw, out = Path(a.raw_dir), Path(a.panel)
    P.download(C.START, C.END, raw)
    hourly_path = out.parent / "hourly_pickups.parquet"
    P.aggregate(raw, hourly_path, C.START, C.END)
    lookup = pd.read_csv(raw / "taxi_zone_lookup.csv")
    panel = P.build_panel(pd.read_parquet(hourly_path), lookup, top_zones=C.TOP_ZONES)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    log(f"panel saved: {panel.shape}, {panel['hour'].min()} to {panel['hour'].max()}")


def stage_check(ctx, S, a):
    for h in C.HORIZONS:
        for norm in (False, True):
            ds = build_dataset(ctx, h, norm)
            check_no_lookahead(ctx, ds)
            del ds
            gc.collect()
        log(f"h={h}: 200 random rows per table match a manual lookup; nothing after the origin is used")


def gbm_params(a, extra=None):
    p = dict(extra or {})
    if a.quick:
        p.setdefault("n_estimators", C.QUICK_TREES)
    return p


def run_and_store(ctx, S, name, h, ds, fp, splits, fit_log=None, force=False, **info):
    if S.has(name, h) and not force:
        log(f"  {name} (h={h}): already saved, skipping")
        return S.load(name, h)
    t0 = time.time()
    p = backtest(ctx, ds, fp, splits)
    S.save(name, h, p, n_fits=len(splits), fit_seconds=round(sum(fit_log) if fit_log else time.time() - t0, 1),
           wall_seconds=round(time.time() - t0, 1), **info)
    log(f"  {name} (h={h}): {len(splits)} fit(s), {time.time() - t0:.0f}s")
    return p


def stage_baselines(ctx, S, a):
    static = make_splits(ctx)
    for h in C.HORIZONS:
        ds = build_dataset(ctx, h)
        for name, fp in M.baselines(ctx.Z).items():
            run_and_store(ctx, S, name, h, ds, fp, static, force=a.force)
        del ds
        gc.collect()


def stage_gbm(ctx, S, a, paths):
    static = make_splits(ctx)
    for h in C.HORIZONS:
        for norm, name in [(False, "GBM raw (static)"), (True, "GBM normalized (static)")]:
            ds = build_dataset(ctx, h, norm)
            fl = []
            fp = M.make_fp_gbm(gbm_params(a), log=fl)
            run_and_store(ctx, S, name, h, ds, fp, static, fit_log=fl, force=a.force)
            if h == 24 and norm and hasattr(fp, "last_model") and M.lgb is not None:
                imp = M.feature_importance(fp.last_model)
                imp.to_csv(paths["tables"] / "feature_importance_gbm_normalized_static_h24.csv", index=False)
                E.fig_importance(imp, paths["figures"], "GBM normalized (static), h=24")
            del ds
            gc.collect()


def stage_tune(ctx, S, a, paths):
    hs = C.HORIZONS if a.tune_all else [24]
    grid = C.TUNE_GRID[:2] if a.quick else C.TUNE_GRID
    for h in hs:
        ds = build_dataset(ctx, h, normalize=True)
        log(f"tuning normalized GBM, h={h}, {len(grid)} settings (validation = Apr-Jun 2019)")
        params, res = M.tune_gbm(ctx, ds, grid=grid, max_trees=200 if a.quick else None, out_dir=paths["tables"])
        log(f"  best: {params}")
        fl = []
        fp = M.make_fp_gbm(params, log=fl)
        run_and_store(ctx, S, "GBM normalized tuned (static)", h, ds, fp, make_splits(ctx), fit_log=fl,
                      force=a.force, params=json.dumps(params))
        if h == 24 and hasattr(fp, "last_model"):
            imp = M.feature_importance(fp.last_model)
            imp.to_csv(paths["tables"] / "feature_importance_gbm_normalized_tuned_h24.csv", index=False)
            E.fig_importance(imp, paths["figures"], "GBM normalized tuned, h=24")
        del ds
        gc.collect()


def stage_policies(ctx, S, a):
    h = C.POLICY_HORIZON
    ds = build_dataset(ctx, h, normalize=True)
    pol = dict(C.POLICIES, **(C.OPTIONAL_POLICIES if a.monthly else {}))
    for name, kw in pol.items():
        fl = []
        run_and_store(ctx, S, f"GBM normalized, {name}", h, ds, M.make_fp_gbm(gbm_params(a), log=fl),
                      make_splits(ctx, **kw), fit_log=fl, force=a.force)
    del ds
    gc.collect()


def stage_drift(ctx, S, a, paths):
    h = 24
    if not S.has("GBM raw (static)", h):
        raise SystemExit("run --stage gbm first (the detector watches the static raw GBM)")
    dw = D.daily_wape(ctx, S.load("GBM raw (static)", h))
    onset, collapse = D.shock_onset(ctx)
    alarm_dates = D.alarms(dw)
    desc = D.describe(alarm_dates, onset)
    log(f"shock onset {onset.date()}, collapse {collapse.date()}; default detector: {desc}")
    sens = D.sensitivity(dw, onset)
    sens.to_csv(paths["tables"] / "drift_detector_sensitivity.csv", index=False)
    pd.DataFrame({"alarm_date": alarm_dates}).to_csv(paths["tables"] / "drift_alarms_default.csv", index=False)
    (paths["tables"] / "drift_summary.json").write_text(json.dumps(
        dict(onset=str(onset.date()), collapse=str(collapse.date()), **{k: str(v) for k, v in desc.items()}), indent=1))
    log("sensitivity (first alarm, days after onset, false alarms before shock):\n" +
        sens[["delta", "threshold", "first_at_shock", "days_after_onset", "false_before_shock", "n_alarms"]]
        .to_string(index=False))
    E.fig_drift(dw, alarm_dates, onset, paths["figures"])
    ds = build_dataset(ctx, h, normalize=True)
    fl = []
    run_and_store(ctx, S, "GBM normalized, drift-triggered retrain", h, ds, M.make_fp_gbm(gbm_params(a), log=fl),
                  splits_from_dates(ctx, alarm_dates), fit_log=fl, force=a.force,
                  alarms=", ".join(str(d.date()) for d in alarm_dates))
    del ds
    gc.collect()


def stage_fm(ctx, S, a, paths):
    from taxi import fm_forecast as F
    fm_data = paths["fm"] / "data"
    fm_data.mkdir(parents=True, exist_ok=True)
    ctx.panel.to_parquet(fm_data / "panel.parquet", index=False)            # same zones as this run
    sn = C.REFERENCE
    if S.has(sn, 24):
        np.save(fm_data / "pred_h24_seasonal_naive.npy", S.load(sn, 24))
        F.selftest(fm_data, paths["fm"] / "runs")                          # alignment must hold first
    mask = np.isnan(S.load(sn, 24)) if S.has(sn, 24) else None              # skip DST hours like the GBM
    for model in a.fm_models:
        run_dir = F.run(model, fm_data, paths["fm"] / "runs", ctx=512, device=a.device)
        q = F.assemble(run_dir)
        label = f"{model} (zero-shot)" if model != "seasonal-naive-check" else "FM pipeline check (seasonal naive)"
        sec = pd.read_csv(run_dir / "timing.csv", header=None)[2].sum() if (run_dir / "timing.csv").exists() else np.nan
        for qq, arr in q.items():
            arr = arr.copy()
            if mask is not None:
                arr[mask] = np.nan
            name = label if qq == 0.5 else f"{label} q{int(qq * 100)}"
            S.save(name, 24, arr, n_fits=0, fit_seconds=float(sec), kind="q50" if qq == 0.5 else "quantile")
        log(f"  {label}: saved median and 10/90% quantiles")


def stage_evaluate(ctx, S, a, paths):
    T_, F_ = paths["tables"], paths["figures"]
    E.fig_eda(ctx, F_)
    lines = ["# Results summary (auto-generated by run.py --stage evaluate)", "",
             f"Zones: {ctx.Z} | hours: {ctx.T:,} | test: {C.TEST_START} to {C.TEST_END} | quick mode: {ctx.quick}", ""]
    w24 = None
    for h in C.HORIZONS:
        if not E.point_models(S, h):
            continue
        wape, rel, dm, common, P = E.period_tables(ctx, S, h, T_)
        E.fig_period_bars(wape, h, F_)
        E.fig_monthly_ratio(ctx, P, common, h, F_)
        lines += [f"## {h} hours ahead: WAPE by period", "", wape.round(3).to_markdown(), "",
                  "Relative to seasonal naive (below 1 = better):", "", rel.round(2).to_markdown(), ""]
        sig = dm[dm.vs != C.REFERENCE] if h == 24 else dm[dm.model.str.contains("GBM normalized \\(static\\)")]
        if len(sig):
            lines += [f"Diebold-Mariano tests ({'vs the static normalized GBM' if h == 24 else 'normalized GBM vs seasonal naive'}; "
                      "negative = row model better):", "", sig.to_markdown(index=False), ""]
        if h == 24:
            w24 = wape
            if "GBM normalized (static)" in P:
                nf = E.noise_floor(ctx, P["GBM normalized (static)"], common, T_)
                E.fig_noise(nf, F_)
                lines += ["## Noise floor (24 h, GBM normalized static)", "", nf.to_markdown(index=False), ""]
    if w24 is not None:
        E.fig_policies(w24, S, F_)
    prob = E.probabilistic(ctx, S, T_)
    if len(prob):
        lines += ["## Foundation models: ranges", "", prob.to_markdown(index=False), ""]
    cost = E.cost_table(S, T_)
    lines += ["## Cost of each model / policy", "", cost.to_markdown(index=False), ""]
    for f in ["drift_detector_sensitivity.csv", "tuning_h24_norm.csv"]:
        if (T_ / f).exists():
            lines += [f"## {f}", "", pd.read_csv(T_ / f).to_markdown(index=False), ""]
    (paths["out"] / "summary.md").write_text("\n".join(lines))
    log(f"summary -> {paths['out'] / 'summary.md'}; tables -> {T_}; figures -> {F_}")


# ------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all"])
    ap.add_argument("--panel", default="data/panel.parquet")
    ap.add_argument("--raw-dir", default="data/raw", help="only for --stage data")
    ap.add_argument("--out", default=None, help="results folder (default results/ or results_quick/)")
    ap.add_argument("--quick", action="store_true", help=f"{C.QUICK_ZONES} zones, {C.QUICK_TREES} trees: smoke test")
    ap.add_argument("--force", action="store_true", help="recompute predictions that already exist")
    ap.add_argument("--monthly", action="store_true", help="also run monthly retraining (66 fits)")
    ap.add_argument("--tune-all", action="store_true", help="tune every horizon, not only 24 h")
    ap.add_argument("--fm-models", nargs="*", default=C.FM_MODELS)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu for the foundation models")
    a = ap.parse_args()

    stages = STAGES if "all" in a.stage else a.stage
    if "data" in stages:
        if Path(a.panel).exists() and "all" in a.stage:
            log(f"{a.panel} exists, skipping the data stage (run --stage data to rebuild it)")
        else:
            stage_data(a)
        stages = [s for s in stages if s != "data"]
    if not stages:
        return
    paths = C.paths(Path(a.out or ("results_quick" if a.quick else "results")))
    ctx = load_ctx(a.panel, quick=a.quick)
    S = Store(paths["preds"])
    log(f"panel: {ctx.Z} zones x {ctx.T:,} hours | results -> {paths['out']}")
    for st in stages:
        t0 = time.time()
        log(f"===== {st}")
        {"check": lambda: stage_check(ctx, S, a), "baselines": lambda: stage_baselines(ctx, S, a),
         "gbm": lambda: stage_gbm(ctx, S, a, paths), "tune": lambda: stage_tune(ctx, S, a, paths),
         "policies": lambda: stage_policies(ctx, S, a), "drift": lambda: stage_drift(ctx, S, a, paths),
         "fm": lambda: stage_fm(ctx, S, a, paths), "evaluate": lambda: stage_evaluate(ctx, S, a, paths)}[st]()
        log(f"----- {st} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
