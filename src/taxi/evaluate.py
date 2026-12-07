"""
Step 9: score every saved prediction on the same zone-hours and produce the tables and figures
for the slides and the blog. Nothing here trains a model.
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})
EVENTS = [("2020-03-22", "NY PAUSE"), ("2020-06-08", "Phase 1"), ("2022-12-19", "Fare +23%")]


# ---------------------------------------------------------------- helpers
class Scorer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.y = ctx.Y.to_numpy().reshape(-1)
        self.hf = np.repeat(ctx.hours.to_numpy(), ctx.Z)
        self.group = np.tile(ctx.zinfo["zone_group"].to_numpy(), ctx.T)

    def period(self, a, b):
        return (self.hf >= np.datetime64(pd.Period(a, "M").start_time)) & \
               (self.hf < np.datetime64((pd.Period(b, "M") + 1).start_time))

    def wape(self, p, m):
        return float(np.abs(self.y[m] - p[m]).sum() / self.y[m].sum())

    def dm(self, pa, pb, m, lags=7):
        """Diebold-Mariano on daily WAPE differences, Newey-West variance. Negative = A better."""
        from scipy import stats
        d = pd.DataFrame({"day": pd.DatetimeIndex(self.hf[m]).floor("D"), "y": self.y[m],
                          "a": np.abs(self.y[m] - pa[m]), "b": np.abs(self.y[m] - pb[m])}).groupby("day").sum()
        d = d[d.y > 0]
        x = ((d.a - d.b) / d.y).to_numpy()
        n = len(x)
        e = x - x.mean()
        g = [e[k:] @ e[:n - k] / n for k in range(lags + 1)]
        v = g[0] + 2 * sum((1 - k / (lags + 1)) * g[k] for k in range(1, lags + 1))
        if not v > 0:                       # identical forecasts: no test possible
            return x.mean(), float("nan"), float("nan")
        t = x.mean() / math.sqrt(v / n)
        return x.mean(), t, 2 * stats.norm.sf(abs(t))


def point_models(store, h):
    return [n for n in store.models(h) if store.reg[store.key(n, h)].get("kind", "point") in ("point", "q50")]


def common_mask(store, h, names):
    m = np.ones(len(store.load(names[0], h)), bool)
    for n in names:
        m &= ~np.isnan(store.load(n, h))
    return m


# ---------------------------------------------------------------- tables
def period_tables(ctx, store, h, tables_dir):
    S = Scorer(ctx)
    names = point_models(store, h)
    P = {n: store.load(n, h) for n in names}
    common = common_mask(store, h, names)
    rows = {}
    for n, p in P.items():
        rows[n] = {lab: S.wape(p, common & S.period(a, b)) for lab, (a, b) in C.PERIODS.items()}
    wape = pd.DataFrame(rows).T[list(C.PERIODS)]
    rel = wape / wape.loc[C.REFERENCE] if C.REFERENCE in wape.index else wape * np.nan
    wape.round(4).to_csv(tables_dir / f"wape_h{h}.csv")
    rel.round(3).to_csv(tables_dir / f"wape_rel_seasonal_naive_h{h}.csv")

    # significance: every model vs seasonal naive, and (h = 24) every GBM variant vs the static one
    dm_rows = []
    refs = [C.REFERENCE] + (["GBM normalized (static)"] if "GBM normalized (static)" in P else [])
    for ref in refs:
        for n in names:
            if n == ref or (ref != C.REFERENCE and "GBM" not in n and "zero-shot" not in n):
                continue
            for lab, (a, b) in C.PERIODS.items():
                d, t, pv = S.dm(P[n], P[ref], common & S.period(a, b))
                dm_rows.append(dict(model=n, vs=ref, period=lab, mean_daily_wape_diff=round(d, 4),
                                    t=round(t, 2), p=round(pv, 4), significant_5pct=pv < 0.05))
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(tables_dir / f"diebold_mariano_h{h}.csv", index=False)

    # zone groups
    grows = []
    for g in np.unique(S.group):
        for n, p in P.items():
            grows.append(dict(group=g, model=n, **{lab: S.wape(p, common & S.period(a, b) & (S.group == g))
                                                   for lab, (a, b) in C.PERIODS.items()}))
    pd.DataFrame(grows).round(4).to_csv(tables_dir / f"wape_by_group_h{h}.csv", index=False)
    return wape, rel, dm, common, P


def cost_table(store, tables_dir):
    info = store.info()
    if info.empty:
        return info
    cols = [c for c in ["name", "h", "n_fits", "fit_seconds", "kind"] if c in info]
    out = info[cols].sort_values(["h", "name"])
    out.to_csv(tables_dir / "cost_retrains_and_seconds.csv", index=False)
    return out


def noise_floor(ctx, preds, common, tables_dir, name="GBM normalized (static)"):
    """Is the lasting error drift, or just fewer trips? Error by recent-volume bucket, with the best
    achievable WAPE if pickups were Poisson around their mean (the team's 8.3 analysis)."""
    from scipy.stats import poisson
    S = Scorer(ctx)
    level = ctx.Y.rolling(168).mean().shift(24).to_numpy().reshape(-1)
    bins = [0, 2, 5, 10, 25, 50, 100, 250, np.inf]
    pre, new = list(C.PERIODS.values())[0], list(C.PERIODS.values())[3]
    mp, mn = common & S.period(*pre) & ~np.isnan(level), common & S.period(*new) & ~np.isnan(level)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        bp, bn = mp & (level >= lo) & (level < hi), mn & (level >= lo) & (level < hi)
        lam = S.y[bp | bn].mean() if (bp | bn).any() else np.nan
        k = np.arange(0, int((lam if lam == lam else 0) + 12 * np.sqrt(lam if lam == lam else 0) + 40))
        floor = float((poisson.pmf(k, lam) * np.abs(k - lam)).sum() / lam) if lam and lam == lam else np.nan
        rows.append({"trailing avg pickups/hr": f"[{lo}, {hi})", "noise floor": floor,
                     "WAPE pre-shock": S.wape(preds, bp) if bp.sum() > 500 else np.nan,
                     "WAPE new normal": S.wape(preds, bn) if bn.sum() > 500 else np.nan,
                     "% rows pre-shock": 100 * bp.sum() / mp.sum(), "% rows new normal": 100 * bn.sum() / mn.sum()})
    df = pd.DataFrame(rows).round(3)
    df.to_csv(tables_dir / "noise_floor_h24.csv", index=False)
    return df


def probabilistic(ctx, store, tables_dir):
    """Pinball loss and 80% coverage for models that return quantiles (the foundation models)."""
    S = Scorer(ctx)
    rows = []
    for k, v in store.reg.items():
        if v.get("kind") != "q50":
            continue
        base = v["name"]
        q = {qq: store.load(f"{base} q{int(qq * 100)}", 24) for qq in (0.1, 0.9)}
        q[0.5] = store.load(base, 24)
        ok = ~np.isnan(q[0.5])
        for lab, (a, b) in C.PERIODS.items():
            m = ok & S.period(a, b)
            pin = np.mean([np.maximum(qq * (S.y[m] - q[qq][m]), (qq - 1) * (S.y[m] - q[qq][m])).mean()
                           for qq in (0.1, 0.5, 0.9)]) / S.y[m].mean()
            rows.append(dict(model=base, period=lab, scaled_pinball=round(pin, 4),
                             coverage_80=round(float(((S.y[m] >= q[0.1][m]) & (S.y[m] <= q[0.9][m])).mean()), 3),
                             rel_width_80=round(float((q[0.9][m] - q[0.1][m]).mean() / S.y[m].mean()), 3)))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(tables_dir / "probabilistic_fm.csv", index=False)
    return df


# ---------------------------------------------------------------- figures
def _events(ax):
    lo, hi = ax.get_ylim()
    for i, (d, n) in enumerate(EVENTS):
        ax.axvline(pd.Timestamp(d), color="grey", ls="--", lw=0.8)
        ax.text(pd.Timestamp(d), hi - (hi - lo) * (0.02 + 0.07 * (i % 2)), f" {n}", fontsize=8,
                color="grey", va="top")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_eda(ctx, fig_dir):
    Y = ctx.Y
    daily = Y.sum(axis=1).resample("D").sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily, color="#bbb", lw=0.6)
    ax.plot(daily.index, daily.rolling(28, center=True).mean(), color="#1f5fa8", lw=2)
    ax.set_ylabel("pickups per day")
    ax.set_title(f"Daily yellow-taxi pickups, {ctx.Z} busiest zones")
    _events(ax)
    _save(fig, fig_dir / "eda_01_daily_demand.png")

    city = Y.sum(axis=1)
    fig, ax = plt.subplots(figsize=(12, 4))
    for (lab, (a, b)), col in zip(C.PERIODS.items(), ["#1f5fa8", "#d62728", "#f28e2b", "#2ca02c"]):
        s = city.loc[a:b]
        prof = s.groupby(s.index.dayofweek * 24 + s.index.hour).mean()
        ax.plot(prof.index, prof / prof.mean(), label=lab, color=col, lw=1.5)
    ax.set_xticks(range(12, 168, 24))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("relative demand (mean = 1)")
    ax.set_title("Weekly demand shape by period: the pattern changed, not only the level")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, fig_dir / "eda_02_weekly_shape.png")

    if 70 in Y.columns and 138 in Y.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        mon = Y[[70, 138]].resample("MS").mean()
        axes[0].plot(mon.index, mon[70], color="#d62728", label="East Elmhurst (70)")
        ax2 = axes[0].twinx()
        ax2.plot(mon.index, mon[138], color="#1f5fa8", label="LaGuardia (138)")
        axes[0].set_title("Monthly pickups / hour (red: East Elmhurst, blue: LaGuardia)", fontsize=10)
        for lab, z, yr, col in [("East Elmhurst 2018", 70, "2018", "#999"),
                                ("East Elmhurst 2023", 70, "2023", "#d62728"), ("LaGuardia 2023", 138, "2023", "#1f5fa8")]:
            s = Y[z].loc[yr]
            g = s.groupby(s.index.hour).mean()
            axes[1].plot(g.index, g / g.sum(), label=lab, color=col, lw=2)
        axes[1].set_title("Hour-of-day shape", fontsize=10)
        axes[1].legend(fontsize=8)
        _save(fig, fig_dir / "eda_03_east_elmhurst_vs_laguardia.png")


def fig_period_bars(wape, h, fig_dir):
    order = [n for n in wape.index]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(wape.columns))
    w = 0.8 / len(order)
    for i, n in enumerate(order):
        b = ax.bar(x + (i - (len(order) - 1) / 2) * w, wape.loc[n], w, label=n)
        if len(order) <= 6:
            ax.bar_label(b, fmt="%.2f", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" (", "\n(") for c in wape.columns], fontsize=9)
    ax.set_ylabel("WAPE (lower is better)")
    ax.set_title(f"{h}-hour-ahead error by period")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, fig_dir / f"wape_by_period_h{h}.png")


def fig_monthly_ratio(ctx, P, common, h, fig_dir):
    if C.REFERENCE not in P:
        return
    S = Scorer(ctx)
    mm = common & (S.hf >= np.datetime64(C.TEST_START))
    df = pd.DataFrame({"m": pd.DatetimeIndex(S.hf[mm]).to_period("M"), "y": S.y[mm],
                       **{n: np.abs(S.y[mm] - p[mm]) for n, p in P.items()}}).groupby("m").sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    t = df.index.to_timestamp()
    for n in P:
        if n != C.REFERENCE and "seasonal" not in n and "historical" not in n:
            ax.plot(t, df[n] / df[C.REFERENCE], label=n, lw=2 if "zero-shot" in n else 1.3)
    ax.axhline(1, color="k", lw=1)
    ax.set_ylabel("WAPE / seasonal-naive WAPE")
    ax.set_title(f"{h}-hour-ahead error relative to seasonal naive (below 1 = better)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    _events(ax)
    _save(fig, fig_dir / f"monthly_ratio_h{h}.png")
    (df.drop(columns="y").div(df[C.REFERENCE], axis=0)).to_csv(fig_dir.parent / "tables" / f"monthly_ratio_h{h}.csv")


def fig_policies(wape24, store, fig_dir):
    info = store.info()
    gbm = [n for n in wape24.index if n.startswith("GBM normalized")]
    if len(gbm) < 2:
        return
    fits = {r["name"]: r.get("n_fits", np.nan) for _, r in info[info.h == 24].iterrows()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, per in zip(axes, [list(C.PERIODS)[1], list(C.PERIODS)[3]]):
        for n in gbm:
            ax.scatter(fits.get(n, np.nan), wape24.loc[n, per], s=60)
            lab = {"GBM normalized (static)": "static, team settings",
                   "GBM normalized tuned (static)": "static, tuned"}.get(n, n.replace("GBM normalized, ", ""))
            ax.annotate(lab,
                        (fits.get(n, np.nan), wape24.loc[n, per]), fontsize=8, xytext=(5, 3),
                        textcoords="offset points")
        ax.set_xlabel("number of model fits (cost)")
        ax.set_ylabel("WAPE")
        ax.set_title(per, fontsize=11)
    fig.suptitle("Retraining policies: accuracy vs cost (24 hours ahead)", fontweight="bold")
    _save(fig, fig_dir / "policies_accuracy_vs_cost.png")


def fig_drift(dw, alarm_dates, onset, fig_dir):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(dw.index, dw, lw=0.8, color="#555")
    for d in alarm_dates:
        ax.axvline(d, color="red", alpha=0.6, lw=1)
    ax.axvline(onset, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("daily WAPE")
    ax.set_title("Page-Hinkley alarms (red) on the daily error of the never-retrained GBM; dashed = shock onset")
    _save(fig, fig_dir / "drift_alarms.png")


def fig_importance(imp, fig_dir, name):
    fig, ax = plt.subplots(figsize=(7, 4))
    d = imp.iloc[::-1]
    ax.barh(d["feature"], d["share"], color="#1f5fa8")
    ax.set_xlabel("share of total gain")
    ax.set_title(f"Feature importance: {name}", fontsize=11)
    _save(fig, fig_dir / ("feature_importance_" + "".join(ch if ch.isalnum() else "_" for ch in name).strip("_") + ".png"))


def fig_noise(nf, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(nf))
    for ax, cols, title in [(axes[0], ["% rows pre-shock", "% rows new normal"], "Share of zone-hours by recent volume"),
                            (axes[1], ["WAPE pre-shock", "WAPE new normal"], "GBM error within each bucket")]:
        for i, c in enumerate(cols):
            ax.bar(x + (i - 0.5) * 0.38, nf[c], 0.38, label=c.split(" ", 1)[1] if "%" in c else c.replace("WAPE ", ""))
        if title.startswith("GBM"):
            ax.plot(x, nf["noise floor"], "k_", ms=18, mew=2, label="Poisson noise floor")
        ax.set_xticks(x)
        ax.set_xticklabels(nf["trailing avg pickups/hr"], rotation=30, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
    fig.suptitle("Is the lasting error drift, or just fewer trips?", fontweight="bold")
    _save(fig, fig_dir / "noise_floor.png")
