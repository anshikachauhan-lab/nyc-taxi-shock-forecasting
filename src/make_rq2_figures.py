"""Slide figures for RQ2 (foundation models), from results_full/preds."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from taxi.dataset import load_ctx
from taxi.store import Store
from taxi import config as C
from taxi.evaluate import Scorer, common_mask, point_models
out = sys.argv[1] if len(sys.argv) > 1 else "results_full"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
ctx = load_ctx("data/panel.parquet"); S = Store(C.paths(out)["preds"]); E = Scorer(ctx)
names = point_models(S, 24); m0 = common_mask(S, 24, names)
M = {"Seasonal naive": (C.REFERENCE, "#9aa0a6"), "GBM (team)": ("GBM normalized (static)", "#7fa7d9"),
     "GBM tuned": ("GBM normalized tuned (static)", "#1f5fa8"),
     "GBM retrained every 6 mo": ("GBM normalized, retrain every 6 months, last 12 months", "#6a3d9a"),
     "Chronos-Bolt zero-shot": ("chronos-bolt-small (zero-shot)", "#2ca02c"),
     "Blend 50/50 (Chronos + GBM tuned)": ("blend: 50% Chronos + 50% tuned GBM", "#d62728")}
P = {k: S.load(v[0], 24) for k, v in M.items()}
per = {k.split(" (")[0].replace("new normal", "new normal").capitalize(): v for k, v in C.PERIODS.items()}
w = pd.DataFrame({k: [E.wape(P[k], m0 & E.period(a, b)) for a, b in per.values()] for k in M}, index=list(per))
w.round(4).to_csv(f"{out}/tables/rq2_wape_key_models.csv")
fig, ax = plt.subplots(figsize=(13, 4.8)); x = np.arange(len(w)); bw = 0.8 / len(M)
for i, k in enumerate(M):
    b = ax.bar(x + (i - (len(M) - 1) / 2) * bw, w[k], bw, label=k, color=M[k][1]); ax.bar_label(b, fmt="%.2f", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(w.index); ax.set_ylabel("WAPE, 24 hours ahead (lower is better)")
ax.set_title("Zero-shot Chronos wins in the shock; tuned GBM wins in calm periods; the blend is never far from the best")
ax.legend(fontsize=9, ncol=3, loc="upper right", frameon=False); ax.set_ylim(0, w.values.max() * 1.25)
fig.tight_layout(); fig.savefig(f"{out}/figures/rq2_key_models_by_period.png", dpi=200); plt.close(fig)
mm = m0 & (E.hf >= np.datetime64("2019-11-01")) & (E.hf < np.datetime64("2021-07-01"))
df = pd.DataFrame({"m": pd.DatetimeIndex(E.hf[mm]).to_period("M"), "y": E.y[mm], **{k: np.abs(E.y[mm] - P[k][mm]) for k in M}}).groupby("m").sum()
r = df.drop(columns="y").div(df.y, axis=0)
fig, ax = plt.subplots(figsize=(13, 4.5)); t = r.index.to_timestamp()
for k in ["Seasonal naive", "GBM tuned", "GBM retrained every 6 mo", "Chronos-Bolt zero-shot", "Blend 50/50 (Chronos + GBM tuned)"]:
    ax.plot(t, r[k], marker="o", ms=4, lw=2.4 if "Chronos" in k or "Blend" in k else 1.5, color=M[k][1], label=k)
ax.axvline(pd.Timestamp("2020-03-13"), color="grey", ls="--", lw=1); ax.text(pd.Timestamp("2020-03-16"), r.values.max() * 0.97, "shock onset", color="grey", fontsize=9)
ax.set_ylabel("monthly WAPE"); ax.set_title("Month by month through the shock: Chronos adapts fastest (no retraining)")
ax.legend(fontsize=9, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/figures/rq2_monthly_through_shock.png", dpi=200); plt.close(fig)
r.round(3).to_csv(f"{out}/tables/rq2_monthly_through_shock.csv"); print(w.round(3).to_string())
