"""
Project-wide settings. These values match the team notebook (ML_Project_-_attempt.ipynb) exactly,
so this package reproduces its numbers. Change them here only, never inside the step modules.
"""
from pathlib import Path

# ---- data ---------------------------------------------------------------------------
START, END = "2018-01", "2024-12"          # months downloaded from the TLC
TOP_ZONES = 100                            # busiest zones kept in the panel
AIRPORT_IDS = {1, 132, 138}                # EWR, JFK, LaGuardia

# ---- forecasting task -------------------------------------------------------------------
HORIZONS = [1, 24, 168]                    # hours ahead
TEST_START = "2019-07-01"                  # everything before this is training data
TEST_END = "2025-01-01"                    # exclusive
PERIODS = {
    "pre-shock (Jul 2019 - Feb 2020)": ("2019-07", "2020-02"),
    "shock (Mar - Dec 2020)": ("2020-03", "2020-12"),
    "recovery (2021 - 2022)": ("2021-01", "2022-12"),
    "new normal (2023 - 2024)": ("2023-01", "2024-12"),
}
REFERENCE = "seasonal naive (same hour last week)"   # every table is also shown relative to this

# ---- model tuning (NEW vs the team notebook) ------------------------------------------------
# Validation window lies entirely before TEST_START, so tuning never sees a test month.
TUNE_TRAIN_END = "2019-04-01"              # fit on Jan 2018 - Mar 2019
TUNE_VAL_END = TEST_START                  # validate on Apr - Jun 2019
TUNE_GRID = [                              # small on purpose: each fit takes about a minute
    dict(num_leaves=31, min_child_samples=100),
    dict(num_leaves=63, min_child_samples=100),     # the team's original setting
    dict(num_leaves=127, min_child_samples=100),
    dict(num_leaves=63, min_child_samples=500),
    dict(num_leaves=255, min_child_samples=500),
]
MAX_TREES = 1000                           # upper bound; early stopping picks the real number
EARLY_STOP = 50
TEAM_GBM = dict(objective="poisson", n_estimators=300, learning_rate=0.05, num_leaves=63,
                min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                n_jobs=-1, verbose=-1)

# ---- retraining policies (research question 3) -------------------------------------------------
POLICY_HORIZON = 24
POLICIES = {
    "retrain every 6 months, last 12 months": dict(retrain_every=6, train_window=12),
    "retrain every 3 months, last 6 months": dict(retrain_every=3, train_window=6),
}
OPTIONAL_POLICIES = {   # expensive (66 fits); run with --monthly
    "retrain every month, last 6 months": dict(retrain_every=1, train_window=6),
}

# ---- drift detection --------------------------------------------------------------------
PH_DEFAULT = dict(delta=0.02, threshold=1.5, min_instances=14, cooldown=30)
PH_CLIP = 0.5                              # one bad day can count for at most this much
PH_GRID = dict(delta=[0.01, 0.02, 0.05], threshold=[1.0, 1.5, 2.0])
DRIFT_WAIT_DAYS, DRIFT_WINDOW_MONTHS = 28, 6

# ---- foundation models --------------------------------------------------------------------
FM_MODELS = ["chronos-bolt-small"]         # add "timesfm-3", "chronos-2" if time allows

# ---- quick mode (smoke test on a laptop / CPU) ----------------------------------------------
QUICK_ZONES = 15
QUICK_TREES = 60


def paths(out: Path) -> dict:
    out = Path(out)
    p = dict(out=out, preds=out / "preds", tables=out / "tables", figures=out / "figures",
             models=out / "models", fm=out / "fm")
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p
