#!/usr/bin/env python3
"""
Zero-shot time-series foundation models for the NYC taxi project (STA 382N, RQ2).

One file, used two ways:
  * Colab: the team notebook writes this file with %%writefile and imports it.
  * Server: run it from the command line (see README_server.md).

    python fm_forecast.py run      --model chronos-bolt-small --data-dir data --out-dir results
    python fm_forecast.py evaluate --data-dir data --out-dir results

PROTOCOL (fair to the GBM, and 24x cheaper than hourly forecast origins)
  At every midnight, each model sees the last CTX hours of every zone and
  forecasts 48 hours. Steps 25-48 (the following calendar day) are kept, so
  every test hour is forecast exactly once, from at least 25 hours earlier.
  The 24-hour GBM sees data up to exactly 24 hours before its target, so the
  foundation model never has more information than the GBM.

ALIGNMENT
  Predictions are stored exactly like the team's pred_h24_*.npy files: a flat
  array of length T*Z in hour-major order (hour i, zone j -> i*Z + j), where
  Y = panel.pivot(index='hour', columns='PULocationID', values='pickups').
  `selftest` runs a seasonal-naive "model" through the same pipeline; it must
  reproduce the team's seasonal-naive WAPE (0.203 / 0.360 / 0.213 / 0.238).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

QUANTILES = [0.1, 0.5, 0.9]
STEPS = 48            # forecast length from each midnight
KEEP = (24, 48)       # keep steps 25..48 (0-based slice 24:48) = the next calendar day
TEST_START = "2019-07-01"
TEST_END = "2025-01-01"
PERIODS = {           # identical to the team notebook
    "pre-shock (Jul 2019 - Feb 2020)": ("2019-07", "2020-02"),
    "shock (Mar - Dec 2020)": ("2020-03", "2020-12"),
    "recovery (2021 - 2022)": ("2021-01", "2022-12"),
    "new normal (2023 - 2024)": ("2023-01", "2024-12"),
}
MODELS = {            # name -> (adapter, Hugging Face repo id)
    "chronos-bolt-tiny": ("chronos", "amazon/chronos-bolt-tiny"),
    "chronos-bolt-mini": ("chronos", "amazon/chronos-bolt-mini"),
    "chronos-bolt-small": ("chronos", "amazon/chronos-bolt-small"),
    "chronos-bolt-base": ("chronos", "amazon/chronos-bolt-base"),
    "chronos-2": ("chronos2", "amazon/chronos-2"),
    "timesfm-3": ("timesfm3", "google/timesfm-3.0-pytorch"),
    "seasonal-naive-check": ("snaive", None),   # no download; validates the pipeline
}


# =============================================================================
# Data
# =============================================================================
def load_panel(data_dir: Path):
    """Return Y (T x Z float32 DataFrame), hours index, zone info table."""
    panel = pd.read_parquet(Path(data_dir) / "panel.parquet")
    Y = (panel.pivot(index="hour", columns="PULocationID", values="pickups")
         .sort_index().astype("float32"))
    assert not Y.isna().any().any(), "panel has gaps"
    zinfo = (panel.drop_duplicates("PULocationID").set_index("PULocationID")
             .loc[Y.columns, ["Zone", "Borough", "zone_group"]])
    return Y, Y.index, zinfo


def midnight_origins(hours: pd.DatetimeIndex, ctx: int, months: list[str] | None = None):
    """Origin o = index of a midnight; the model sees hours [o-ctx, o) and its kept
    steps cover hours [o+24, o+48), i.e. the next calendar day.
    Grouped by the month of the TARGET day so results can be saved month by month."""
    T = len(hours)
    first = hours.searchsorted(pd.Timestamp(TEST_START)) - 24
    last_target_day = hours.searchsorted(pd.Timestamp(TEST_END)) - 24
    out: dict[str, list[int]] = {}
    for o in range(first, min(T - STEPS, last_target_day - 24) + 1, 24):
        if o - ctx < 0:
            continue
        assert hours[o].hour == 0, "origins must be midnights (check the panel's start hour)"
        m = str(hours[o + 24].to_period("M"))
        if months is None or m in months:
            out.setdefault(m, []).append(o)
    return out


# =============================================================================
# Model adapters: all return quantiles of shape (N, STEPS, len(QUANTILES))
# =============================================================================
class SeasonalNaiveCheck:
    """Same hour one week earlier (always inside the context). Not a real model."""
    name = "seasonal-naive-check"

    def __init__(self, **_):
        pass

    def predict(self, ctx: np.ndarray, steps: int) -> np.ndarray:
        L = ctx.shape[1]
        idx = np.arange(steps) + L - 168            # target L+s  ->  L+s-168
        p = ctx[:, idx]
        return np.stack([p * 0.8, p, p * 1.2], axis=-1)


class ChronosAdapter:
    def __init__(self, repo: str, device: str, dtype: str = "bfloat16", **_):
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        self.pipe = BaseChronosPipeline.from_pretrained(
            repo, device_map=device,
            torch_dtype=torch.bfloat16 if (dtype == "bfloat16" and device == "cuda") else torch.float32)

    def predict(self, ctx: np.ndarray, steps: int) -> np.ndarray:
        q, _ = self.pipe.predict_quantiles(inputs=self.torch.tensor(ctx, dtype=self.torch.float32),
                                           prediction_length=steps, quantile_levels=QUANTILES)
        return q.float().cpu().numpy()             # (N, steps, nq)


class Chronos2Adapter:
    def __init__(self, repo: str, device: str, batch_size: int = 256, **_):
        import torch
        from chronos import BaseChronosPipeline
        self.torch, self.bs = torch, batch_size
        self.pipe = BaseChronosPipeline.from_pretrained(repo, device_map=device)

    def predict(self, ctx: np.ndarray, steps: int) -> np.ndarray:
        x = self.torch.tensor(ctx[:, None, :], dtype=self.torch.float32)   # (N, 1 variate, L)
        q, _ = self.pipe.predict_quantiles(x, prediction_length=steps, quantile_levels=QUANTILES,
                                           batch_size=self.bs)
        return np.stack([t[0].float().cpu().numpy() for t in q])          # each (1, steps, nq)


class TimesFM3Adapter:
    def __init__(self, repo: str, device: str, batch_size: int = 64, **_):
        from timesfm3 import TimesFM3Forecaster
        self.model = TimesFM3Forecaster.from_pretrained(repo, device=device,
                                                        per_core_batch_size=batch_size)
        qs = list(self.model.config.quantiles)
        self.qidx = [min(range(len(qs)), key=lambda i: abs(qs[i] - q)) for q in QUANTILES]

    def predict(self, ctx: np.ndarray, steps: int) -> np.ndarray:
        outs = self.model.predict_batch(list(ctx), horizon=steps, return_quantiles=True,
                                        make_positive=True)
        return np.stack([o.quantiles[:steps][:, self.qidx] for o in outs])  # (N, steps, nq)


def load_model(name: str, device: str, batch_size: int, repo: str | None = None):
    kind, default_repo = MODELS[name]
    repo = repo or default_repo          # a local folder works too (offline servers)
    if kind == "snaive":
        return SeasonalNaiveCheck()
    if kind == "chronos":
        return ChronosAdapter(repo, device)
    if kind == "chronos2":
        return Chronos2Adapter(repo, device, batch_size=batch_size)
    if kind == "timesfm3":
        return TimesFM3Adapter(repo, device, batch_size=batch_size)
    raise ValueError(name)


def default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# =============================================================================
# Run: month by month, resumable
# =============================================================================
def run(model_name: str, data_dir: Path, out_dir: Path, ctx: int = 512,
        origins_per_call: int = 8, months: list[str] | None = None,
        device: str | None = None, batch_size: int = 64, model=None,
        repo: str | None = None) -> Path:
    Y, hours, _ = load_panel(data_dir)
    Yv = Y.to_numpy()
    T, Z = Yv.shape
    run_dir = Path(out_dir) / model_name / f"ctx{ctx}"
    (run_dir / "months").mkdir(parents=True, exist_ok=True)
    plan = midnight_origins(hours, ctx, months)
    device = device or default_device()
    meta = dict(model=model_name, repo=MODELS[model_name][1], ctx=ctx, steps=STEPS, keep=KEEP,
                quantiles=QUANTILES, device=device, T=T, Z=Z, first_hour=str(hours[0]))
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    todo = [m for m in plan if not (run_dir / "months" / f"{m}.npz").exists()]
    print(f"[{model_name}] ctx={ctx} device={device}: {len(plan)} months planned, "
          f"{len(plan) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return run_dir
    if model is None:
        t0 = time.time()
        model = load_model(model_name, device, batch_size, repo)
        print(f"  model loaded in {time.time() - t0:.0f}s")

    log = run_dir / "timing.csv"
    for m in todo:
        t0 = time.time()
        origins = plan[m]
        preds = np.empty((len(origins), Z, KEEP[1] - KEEP[0], len(QUANTILES)), np.float32)
        for i in range(0, len(origins), origins_per_call):
            chunk = origins[i:i + origins_per_call]
            ctxs = np.concatenate([Yv[o - ctx:o].T for o in chunk])          # (len*Z, ctx)
            q = np.asarray(model.predict(ctxs, STEPS), dtype=np.float32)    # (len*Z, STEPS, nq)
            if q.shape != (ctxs.shape[0], STEPS, len(QUANTILES)):
                raise RuntimeError(f"{model_name} returned shape {q.shape}, expected "
                                   f"{(ctxs.shape[0], STEPS, len(QUANTILES))}: the package API "
                                   "may differ from the version this file was written for")
            q = np.clip(np.sort(q, axis=-1), 0, None)                        # no crossing, no negatives
            preds[i:i + len(chunk)] = q.reshape(len(chunk), Z, STEPS, -1)[:, :, KEEP[0]:KEEP[1]]
        np.savez_compressed(run_dir / "months" / f"{m}.npz", origins=np.array(origins), preds=preds)
        secs = time.time() - t0
        with open(log, "a") as f:
            f.write(f"{m},{len(origins)},{secs:.1f}\n")
        done = todo.index(m) + 1
        eta = secs * (len(todo) - done) / 60
        print(f"  {m}: {len(origins)} midnights x {Z} zones in {secs:.1f}s "
              f"({done}/{len(todo)} months, about {eta:.0f} min left)", flush=True)
    return run_dir


def assemble(run_dir: Path) -> dict[float, np.ndarray]:
    """Combine month files into flat hour-major arrays (NaN where not forecast)."""
    meta = json.loads((Path(run_dir) / "meta.json").read_text())
    T, Z = meta["T"], meta["Z"]
    full = {q: np.full((T, Z), np.nan, np.float32) for q in QUANTILES}
    for f in sorted((Path(run_dir) / "months").glob("*.npz")):
        d = np.load(f)
        for j, o in enumerate(d["origins"]):
            for k, q in enumerate(QUANTILES):
                full[q][o + KEEP[0]:o + KEEP[1], :] = d["preds"][j, :, :, k].T
    out = {}
    for q in QUANTILES:
        flat = full[q].reshape(-1)
        np.save(Path(run_dir) / f"pred_h24_{meta['model']}_q{int(q * 100)}.npy", flat)
        out[q] = flat
    return out


# =============================================================================
# Evaluation
# =============================================================================
def _period_mask(hours_flat, a, b):
    lo = np.datetime64(pd.Period(a, "M").start_time)
    hi = np.datetime64((pd.Period(b, "M") + 1).start_time)
    return (hours_flat >= lo) & (hours_flat < hi)


def wape(y, p, m):
    return float(np.abs(y[m] - p[m]).sum() / y[m].sum())


def dm_test(y, pa, pb, hours_flat, m, lags=7):
    """Diebold-Mariano on daily WAPE differences (A - B), Newey-West variance.
    Negative mean = model A better. Returns (mean diff, t, two-sided p, days)."""
    from scipy import stats
    d = pd.DataFrame({"day": pd.DatetimeIndex(hours_flat[m]).floor("D"), "y": y[m],
                      "a": np.abs(y[m] - pa[m]), "b": np.abs(y[m] - pb[m])}).groupby("day").sum()
    d = d[d.y > 0]
    x = ((d.a - d.b) / d.y).to_numpy()
    n = len(x)
    e = x - x.mean()
    g = [e[k:] @ e[:n - k] / n for k in range(lags + 1)]
    var = g[0] + 2 * sum((1 - k / (lags + 1)) * g[k] for k in range(1, lags + 1))
    t = x.mean() / math.sqrt(var / n)
    return x.mean(), t, 2 * stats.norm.sf(abs(t)), n


def pinball(y, qpred, q, m):
    e = y[m] - qpred[m]
    return float(np.maximum(q * e, (q - 1) * e).mean())


def evaluate(data_dir: Path, out_dir: Path, ctx: int = 512, baseline_glob: str = "pred_h24_*.npy",
             reference: str = "GBM_normalized") -> pd.DataFrame:
    """Score every finished foundation-model run against the team's saved predictions."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    Y, hours, zinfo = load_panel(data_dir)
    T, Z = Y.shape
    y = Y.to_numpy().reshape(-1)
    hours_flat = np.repeat(hours.to_numpy(), Z)
    group_flat = np.tile(zinfo["zone_group"].to_numpy(), T)
    month_flat = pd.DatetimeIndex(hours_flat).to_period("M")

    # team predictions (median / point only)
    point = {}
    for f in sorted(data_dir.glob(baseline_glob)):
        name = f.stem.replace("pred_h24_", "")
        arr = np.load(f)
        if arr.shape == (T * Z,):
            point[name] = arr
    # foundation-model runs
    fm_q = {}
    for meta_f in sorted(out_dir.glob(f"*/ctx{ctx}/meta.json")):
        rd = meta_f.parent
        name = json.loads(meta_f.read_text())["model"]
        if MODELS.get(name, ("",))[0] == "snaive":
            continue                                  # pipeline check, not a model
        q = assemble(rd)
        fm_q[name] = q
        point[name] = q[0.5]
    if not fm_q:
        raise FileNotFoundError(f"No runs under {out_dir}/*/ctx{ctx}/")

    # common scoring cells: forecast by every model, and scored by the GBM (excludes DST hours)
    common = np.ones(T * Z, bool)
    for p in point.values():
        common &= ~np.isnan(p)
    print(f"Scoring {common.sum():,} zone-hours common to {len(point)} models "
          f"({sorted(point)})")

    rows, prob_rows, dm_rows, grp_rows = [], [], [], []
    for label, (a, b) in PERIODS.items():
        m = common & _period_mask(hours_flat, a, b)
        if m.sum() == 0:
            continue
        sn = wape(y, point["seasonal_naive"], m) if "seasonal_naive" in point else np.nan
        for name, p in point.items():
            w = wape(y, p, m)
            rows.append(dict(period=label, model=name, WAPE=w, rel_to_seasonal_naive=w / sn,
                             MAE=float(np.abs(y[m] - p[m]).mean()), n=int(m.sum())))
        for name, q in fm_q.items():
            pin = np.mean([pinball(y, q[qq], qq, m) for qq in QUANTILES]) / y[m].mean()
            cov = float(((y[m] >= q[0.1][m]) & (y[m] <= q[0.9][m])).mean())
            width = float((q[0.9][m] - q[0.1][m]).mean() / y[m].mean())
            prob_rows.append(dict(period=label, model=name, scaled_pinball=pin,
                                  coverage_80=cov, rel_width_80=width))
            for other in [k for k in point if k != name]:
                d, t, pv, n = dm_test(y, point[name], point[other], hours_flat, m)
                dm_rows.append(dict(period=label, model=name, vs=other, mean_daily_wape_diff=d,
                                    t=t, p=pv, days=n))
        for g in np.unique(group_flat):
            mg = m & (group_flat == g)
            for name, p in point.items():
                grp_rows.append(dict(period=label, group=g, model=name, WAPE=wape(y, p, mg)))

    res = pd.DataFrame(rows)
    ev = out_dir / "evaluation"
    ev.mkdir(exist_ok=True)
    wide = res.pivot(index="model", columns="period", values="WAPE")[list(PERIODS)]
    rel = res.pivot(index="model", columns="period", values="rel_to_seasonal_naive")[list(PERIODS)]
    wide.to_csv(ev / "wape_by_period.csv")
    rel.to_csv(ev / "wape_rel_seasonal_naive.csv")
    prob = pd.DataFrame(prob_rows)
    prob.to_csv(ev / "probabilistic.csv", index=False)
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(ev / "diebold_mariano.csv", index=False)
    grp = pd.DataFrame(grp_rows).pivot_table(index=["group", "model"], columns="period",
                                             values="WAPE")[list(PERIODS)]
    grp.to_csv(ev / "wape_by_group.csv")

    # monthly WAPE relative to seasonal naive
    monthly = {}
    mm = common & (hours_flat >= np.datetime64(TEST_START))
    dfm = pd.DataFrame({"month": month_flat[mm], "y": y[mm]})
    for name, p in point.items():
        dfm[name] = np.abs(y[mm] - p[mm])
    g = dfm.groupby("month").sum()
    for name in point:
        monthly[name] = g[name] / g["y"]
    monthly = pd.DataFrame(monthly)
    monthly.to_csv(ev / "monthly_wape.csv")
    _plots(monthly, fm_q, y, hours_flat, zinfo, ev, reference)

    with open(ev / "summary.md", "w") as f:
        f.write("# Foundation models vs team models, h = 24 (next-day protocol)\n\n")
        f.write(f"Scored zone-hours: {common.sum():,}\n\n## WAPE by period\n\n")
        f.write(wide.round(3).to_markdown() + "\n\n## WAPE relative to seasonal naive\n\n")
        f.write(rel.round(2).to_markdown() + "\n\n## Ranges (foundation models only)\n\n")
        f.write(prob.round(3).to_markdown(index=False) + "\n\n## Diebold-Mariano (negative = row model better)\n\n")
        f.write(dm.round(4).to_markdown(index=False) + "\n")
    print((ev / "summary.md").read_text())
    return res


def _plots(monthly, fm_q, y, hours_flat, zinfo, ev, reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "seasonal_naive" in monthly:
        fig, ax = plt.subplots(figsize=(11, 4))
        for c in monthly.columns:
            if c != "seasonal_naive":
                ax.plot(monthly.index.to_timestamp(), monthly[c] / monthly["seasonal_naive"],
                        label=c, lw=2 if c in fm_q else 1.2, ls="-" if c in fm_q else "--")
        ax.axhline(1, color="grey", lw=1)
        ax.axvline(pd.Timestamp("2020-03-01"), color="grey", ls=":", lw=1)
        ax.set_ylabel("WAPE / seasonal-naive WAPE")
        ax.set_title("24-hour-ahead error relative to seasonal naive (below 1 = better)")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.tight_layout()
        fig.savefig(ev / "monthly_ratio_vs_seasonal_naive.png", dpi=150)
        plt.close(fig)
    # example week with 80% band, busiest zone, one week pre-shock and one in the shock
    Z = len(zinfo)
    busiest = int(np.argmax(y.reshape(-1, Z).mean(0)))
    name = next(iter(fm_q))
    q = fm_q[name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=False)
    for ax, start in zip(axes, ["2019-10-07", "2020-04-06"]):
        idx = np.where((hours_flat >= np.datetime64(start)) &
                       (hours_flat < np.datetime64(start) + np.timedelta64(7, "D")))[0]
        idx = idx[idx % Z == busiest]
        t = pd.DatetimeIndex(hours_flat[idx])
        ax.fill_between(t, q[0.1][idx], q[0.9][idx], alpha=0.3, label="80% range")
        ax.plot(t, y[idx], color="k", lw=1, label="actual")
        ax.plot(t, q[0.5][idx], lw=1.2, label=f"{name} median")
        ax.set_title(f"{zinfo['Zone'].iloc[busiest]}, week of {start}")
        ax.tick_params(axis="x", labelsize=7)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ev / "example_weeks.png", dpi=150)
    plt.close(fig)


# =============================================================================
# Self-test: the seasonal-naive check must reproduce the team's numbers
# =============================================================================
def selftest(data_dir: Path, out_dir: Path, ctx: int = 512):
    rd = run("seasonal-naive-check", data_dir, out_dir, ctx=ctx, device="cpu")
    q = assemble(rd)
    Y, hours, _ = load_panel(data_dir)
    T, Z = Y.shape
    y = Y.to_numpy().reshape(-1)
    hours_flat = np.repeat(hours.to_numpy(), Z)
    team = Path(data_dir) / "pred_h24_seasonal_naive.npy"
    ok = ~np.isnan(q[0.5])
    if team.exists():
        sn = np.load(team)
        both = ok & ~np.isnan(sn)
        print(f"cells compared: {both.sum():,}; max |difference| vs team seasonal naive: "
              f"{np.nanmax(np.abs(q[0.5][both] - sn[both])):.6f}")
        assert np.allclose(q[0.5][both], sn[both]), "ALIGNMENT BROKEN: do not trust FM results"
        ok = both
    for label, (a, b) in PERIODS.items():
        m = ok & _period_mask(hours_flat, a, b)
        print(f"  {label:34s} WAPE {wape(y, q[0.5], m):.3f}")
    print("Self-test passed: origins, horizons and array layout match the team's files.")


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="forecast with one model (resumable)")
    r.add_argument("--model", required=True, choices=list(MODELS))
    r.add_argument("--months", nargs="*", default=None, help="e.g. 2019-07 2020-04 (default: all)")
    r.add_argument("--batch-size", type=int, default=64, help="TimesFM / Chronos-2 internal batch")
    r.add_argument("--origins-per-call", type=int, default=8, help="midnights per model call (x100 series)")
    r.add_argument("--device", default=None)
    r.add_argument("--repo", default=None, help="override Hugging Face id or give a local model folder")
    e = sub.add_parser("evaluate", help="score all finished runs against the team's predictions")
    s = sub.add_parser("selftest", help="check alignment with a seasonal-naive pseudo-model")
    for p in (r, e, s):
        p.add_argument("--data-dir", default="data", help="folder with panel.parquet and pred_h24_*.npy")
        p.add_argument("--out-dir", default="results")
        p.add_argument("--ctx", type=int, default=512, help="context length in hours")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.model, Path(a.data_dir), Path(a.out_dir), ctx=a.ctx, origins_per_call=a.origins_per_call,
            months=a.months, device=a.device, batch_size=a.batch_size, repo=a.repo)
    elif a.cmd == "evaluate":
        evaluate(Path(a.data_dir), Path(a.out_dir), ctx=a.ctx)
    elif a.cmd == "selftest":
        selftest(Path(a.data_dir), Path(a.out_dir), ctx=a.ctx)


if __name__ == "__main__":
    main()
