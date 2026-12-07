"""
Step 2-3: the forecasting dataset and the evaluation harness.

Same logic as the team notebook (Steps 3-4), wrapped in a `Ctx` object so every step module shares
one copy of the panel instead of relying on notebook globals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

FEATURES = ["lag_origin", "lag_origin_1", "lag_origin_2", "same_hour_day", "same_hour_week",
            "same_hour_2week", "roll24", "roll168",
            "hour_of_day", "dayofweek", "month", "is_holiday", "zone"]
I = {f: i for i, f in enumerate(FEATURES)}


@dataclass
class Ctx:
    panel: pd.DataFrame
    Y: pd.DataFrame          # hours x zones, float32
    hours: pd.DatetimeIndex
    T: int
    Z: int
    dst_hour: np.ndarray     # clock-change hours, never scored
    holiday_hour: np.ndarray
    month_of_hour: pd.PeriodIndex
    zinfo: pd.DataFrame      # Zone, Borough, zone_group per column of Y
    quick: bool = False


def load_ctx(panel_path, quick: bool = False) -> Ctx:
    panel = pd.read_parquet(panel_path)
    if quick:   # keep the busiest zones only, for a fast smoke test
        top = panel.groupby("PULocationID")["pickups"].sum().nlargest(C.QUICK_ZONES).index
        panel = panel[panel["PULocationID"].isin(top)].reset_index(drop=True)
    Y = panel.pivot(index="hour", columns="PULocationID", values="pickups").sort_index().astype("float32")
    assert not Y.isna().any().any(), "the panel has gaps"
    hours = Y.index
    flags = panel.drop_duplicates("hour").set_index("hour").sort_index().reindex(hours)
    zinfo = panel.drop_duplicates("PULocationID").set_index("PULocationID").loc[Y.columns,
                                                                                ["Zone", "Borough", "zone_group"]]
    return Ctx(panel=panel, Y=Y, hours=hours, T=len(hours), Z=Y.shape[1],
               dst_hour=flags["dst_transition_hour"].to_numpy().astype(bool),
               holiday_hour=flags["is_holiday"].to_numpy().astype("float32"),
               month_of_hour=hours.to_period("M"), zinfo=zinfo, quick=quick)


def build_dataset(ctx: Ctx, h: int, normalize: bool = False) -> dict:
    """One row per (target hour s, zone). Every feature uses only data up to the origin t = s - h.

    normalize=True divides lags by the recent level (168-hour mean at the origin + 1), trains on
    demand relative to that level, and replaces roll168 by log(level). The model then learns
    patterns, not volumes, so a collapse in volume does not push it outside its training range.
    """
    Y, hours, T, Z = ctx.Y, ctx.hours, ctx.T, ctx.Z
    day_lag = 24 * int(np.ceil(h / 24))
    cols = {
        "lag_origin": Y.shift(h), "lag_origin_1": Y.shift(h + 1), "lag_origin_2": Y.shift(h + 2),
        "same_hour_day": Y.shift(day_lag), "same_hour_week": Y.shift(168),
        "same_hour_2week": Y.shift(336),
        "roll24": Y.rolling(24).mean().shift(h), "roll168": Y.rolling(168).mean().shift(h),
    }
    scale = cols["roll168"] + 1.0
    target = Y / scale if normalize else Y
    if normalize:
        for k in FEATURES[:7]:
            cols[k] = cols[k] / scale
        cols["roll168"] = np.log(scale)

    def flat(df):
        return df.to_numpy(dtype="float32").reshape(-1)       # hour-major, then zone

    parts = [flat(cols[k]) for k in FEATURES[:8]]
    parts += [np.repeat(hours.hour.to_numpy(), Z).astype("float32"),
              np.repeat(hours.dayofweek.to_numpy(), Z).astype("float32"),
              np.repeat(hours.month.to_numpy(), Z).astype("float32"),
              np.repeat(ctx.holiday_hour, Z),
              np.tile(np.arange(Z), T).astype("float32")]
    X = np.column_stack(parts)
    return dict(X=X, y_true=flat(Y), y_fit=flat(target),
                scale=flat(scale) if normalize else np.ones(T * Z, dtype="float32"),
                hour_idx=np.repeat(np.arange(T), Z), zone_idx=np.tile(np.arange(Z), T),
                valid=~np.isnan(X).any(axis=1), h=h, normalize=normalize)


def check_no_lookahead(ctx: Ctx, ds: dict, n: int = 200, seed: int = 0) -> None:
    """Recompute random rows from the raw panel; fail loudly if any feature looks past the origin."""
    h = ds["h"]
    rng = np.random.default_rng(seed)
    Yv = ctx.Y.to_numpy()
    for r in rng.choice(np.flatnonzero(ds["valid"]), n, replace=False):
        s, z = ds["hour_idx"][r], ds["zone_idx"][r]
        t = s - h
        lags = [t, t - 1, t - 2, s - 24 * int(np.ceil(h / 24)), s - 168, s - 336]
        want = [Yv[i, z] for i in lags] + [Yv[t - 23:t + 1, z].mean(), Yv[t - 167:t + 1, z].mean()]
        got = ds["X"][r, :8].astype("float64").copy()
        if ds["normalize"]:                      # undo the scaling; roll168 is stored as log(level + 1)
            got[:7] *= ds["scale"][r]
            got[7] = np.exp(got[7]) - 1.0
        assert np.allclose(got, want, rtol=1e-3, atol=1e-2), (h, s, z, got, want)
        assert max(lags) <= t, "a feature uses information from after the forecast origin"


def make_splits(ctx: Ctx, test_start=C.TEST_START, test_end=C.TEST_END, retrain_every=None,
                train_window=None) -> list[dict]:
    """Rolling-origin blocks. retrain_every=None: one static model. train_window=None: expanding."""
    hours = ctx.hours
    lo, end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    blocks = []
    while lo < end:
        hi = min(lo + pd.DateOffset(months=retrain_every), end) if retrain_every else end
        tr_lo = 0 if train_window is None else hours.searchsorted(lo - pd.DateOffset(months=train_window))
        blocks.append({"train": (tr_lo, hours.searchsorted(lo)),
                       "test": (hours.searchsorted(lo), hours.searchsorted(hi))})
        lo = hi
    return blocks


def splits_from_dates(ctx: Ctx, trigger_dates, wait_days=C.DRIFT_WAIT_DAYS,
                      train_window=C.DRIFT_WINDOW_MONTHS) -> list[dict]:
    """First block = static model; each alarm adds a retrain `wait_days` later on the last months."""
    hours = ctx.hours
    starts = sorted({pd.Timestamp(C.TEST_START)} |
                    {pd.Timestamp(d).normalize() + pd.Timedelta(days=1 + wait_days) for d in trigger_dates})
    starts = [s for s in starts if s < pd.Timestamp(C.TEST_END)]
    blocks = []
    for j, lo in enumerate(starts):
        hi = starts[j + 1] if j + 1 < len(starts) else pd.Timestamp(C.TEST_END)
        tr_lo = 0 if j == 0 else hours.searchsorted(lo - pd.DateOffset(months=train_window))
        blocks.append({"train": (tr_lo, hours.searchsorted(lo)),
                       "test": (hours.searchsorted(lo), hours.searchsorted(hi))})
    return blocks


def backtest(ctx: Ctx, ds: dict, fit_predict, splits) -> np.ndarray:
    """Train on each block's rows, predict its test rows (DST hours skipped). Returns pickups."""
    preds = np.full(len(ds["y_true"]), np.nan, dtype="float32")
    h = ds["hour_idx"]
    for sp in splits:
        tr = ds["valid"] & (h >= sp["train"][0]) & (h < sp["train"][1])
        te = ds["valid"] & (h >= sp["test"][0]) & (h < sp["test"][1]) & ~ctx.dst_hour[h]
        p = fit_predict(ds["X"][tr], ds["y_fit"][tr], ds["X"][te])
        preds[te] = np.clip(p, 0, None) * ds["scale"][te]
    return preds
