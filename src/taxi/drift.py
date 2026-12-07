"""
Step 7: drift detection (team notebook 8.5-8.6) plus (NEW) a sensitivity check on the detector.

The detector watches the daily 24-hour-ahead WAPE of the static raw GBM, the model that is never
retrained, and raises an alarm when the error rises persistently above its running mean.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config as C


def page_hinkley(x, delta=0.02, threshold=1.5, min_instances=14, cooldown=30):
    alarms, mean, n, cum, cum_min, last = [], 0.0, 0, 0.0, 0.0, -10**9
    for i, v in enumerate(x):
        n += 1
        mean += (v - mean) / n
        cum += v - mean - delta
        cum_min = min(cum_min, cum)
        if n >= min_instances and cum - cum_min > threshold and i - last >= cooldown:
            alarms.append(i)
            mean, n, cum, cum_min, last = 0.0, 0, 0.0, 0.0, i
    return alarms


def daily_wape(ctx, preds) -> pd.Series:
    y = ctx.Y.to_numpy().reshape(-1)
    ok = ~np.isnan(preds)
    day = np.repeat(ctx.hours.floor("D").to_numpy(), ctx.Z)[ok]
    d = pd.DataFrame({"day": day, "ae": np.abs(y[ok] - preds[ok]), "y": y[ok]}).groupby("day").sum()
    return d["ae"] / d["y"]


def shock_onset(ctx) -> tuple[pd.Timestamp, pd.Timestamp]:
    tot = ctx.Y.sum(axis=1).groupby(ctx.hours.floor("D")).sum()
    ma7 = tot.rolling(7).mean()
    after = ma7.index >= "2020-02-15"
    onset = ma7[(ma7 < 0.85 * ma7.shift(14)) & after].index[0]
    collapse = ma7[(ma7 < 0.60 * ma7.shift(28)) & after].index[0]
    return onset, collapse


def alarms(dw: pd.Series, **ph) -> list[pd.Timestamp]:
    p = dict(C.PH_DEFAULT, **ph)
    return list(dw.index[page_hinkley(dw.clip(upper=C.PH_CLIP).to_numpy(), **p)])


def describe(alarm_dates, onset) -> dict:
    early = [d for d in alarm_dates if d < onset - pd.Timedelta(days=7)]
    late = [d for d in alarm_dates if d >= onset - pd.Timedelta(days=7)]
    return dict(n_alarms=len(alarm_dates), false_before_shock=len(early),
                first_at_shock=late[0].date() if late else None,
                days_after_onset=(late[0] - onset).days if late else None,
                all_dates=", ".join(str(d.date()) for d in alarm_dates))


def sensitivity(dw: pd.Series, onset) -> pd.DataFrame:
    """Does the conclusion depend on the settings we chose? (They were picked on this same data.)"""
    rows = []
    for delta, thr in itertools.product(C.PH_GRID["delta"], C.PH_GRID["threshold"]):
        a = alarms(dw, delta=delta, threshold=thr)
        rows.append(dict(delta=delta, threshold=thr, **describe(a, onset)))
    return pd.DataFrame(rows)
