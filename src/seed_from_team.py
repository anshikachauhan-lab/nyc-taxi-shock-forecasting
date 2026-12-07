#!/usr/bin/env python3
"""Copy the team notebook's saved 24-hour predictions into a results folder so run.py skips them.
They were verified identical to what run.py computes (max difference 0.0).

    python seed_from_team.py --team-dir /content/drive/MyDrive/nyc_taxi --out results
"""
import argparse
from pathlib import Path

import numpy as np

from taxi import config as C
from taxi.store import Store

FILES = {C.REFERENCE: "pred_h24_seasonal_naive.npy",
         "GBM raw (static)": "pred_h24_GBM_raw.npy",
         "GBM normalized (static)": "pred_h24_GBM_normalized.npy"}

ap = argparse.ArgumentParser()
ap.add_argument("--team-dir", required=True)
ap.add_argument("--out", default="results")
a = ap.parse_args()
S = Store(C.paths(Path(a.out))["preds"])
for name, f in FILES.items():
    p = Path(a.team_dir) / f
    if p.exists():
        S.save(name, 24, np.load(p), n_fits=1, fit_seconds=float("nan"), source="team notebook")
        print("seeded", name)
    else:
        print("not found:", p)
