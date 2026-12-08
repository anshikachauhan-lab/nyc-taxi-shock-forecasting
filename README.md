# When the City Stopped: Forecasting NYC Taxi Demand Through the COVID Shock

**STA 382N Advanced Machine Learning · McCombs School of Business, UT Austin · Fall 2026**
Anshika Chauhan · Andrew Chan · Joshuah Pribell · Tito Uchebenu

📝 **Blog post:** [`The New York City Stopped, Our Forecasts Didn’t Notice.`](https://medium.com/@anshikachauhan02/the-new-york-city-stopped-our-forecasts-didnt-notice-eb398a8bd85b?postPublishedType=initial) · 🎞️ **Slides:** [`Slides`](https://docs.google.com/presentation/d/10WFnPX62tDjXCvUcUmAOpG9hRs8HeXS_OXiEi2xBCGw/edit?slide=id.h31b0383bb7884b99_1_0#slide=id.h31b0383bb7884b99_1_0)

In March 2020, New York yellow-taxi pickups fell about 95% in two weeks. We froze forecasting models in June 2019 and asked them to predict hourly pickups in the 100 busiest taxi zones, 24 hours ahead, every day through December 2024.

We compared four kinds of model:
- a seasonal-naive baseline,
- LightGBM, on raw and on normalised features,
- three retraining policies (calendar-based and drift-triggered),
- **Chronos-Bolt**, a pretrained time-series foundation model used zero-shot.

![Every hour of NYC yellow-taxi pickups, 2018–2024](results/blog_figures/00_header_v2.png)

## Results at a glance

WAPE, 24 hours ahead, with every model scored on the same 4,825,300 zone-hours. Lower is better; **bold** is the best in each period.

| Model | Pre-shock<br>Jul 19–Feb 20 | Shock<br>Mar–Dec 20 | Recovery<br>2021–22 | New normal<br>2023–24 |
|---|---|---|---|---|
| Seasonal naive (same hour last week) | 0.203 | 0.360 | 0.213 | 0.238 |
| LightGBM, raw counts | 0.146 | 0.331 | 0.173 | 0.188 |
| LightGBM, normalised (team settings) | 0.146 | 0.289 | 0.168 | 0.183 |
| LightGBM, normalised, tuned | **0.135** | 0.285 | 0.163 | 0.175 |
| Retrain every 6 months on last 12 | 0.145 | 0.276 | 0.169 | 0.177 |
| Retrain every 3 months on last 6 | 0.157 | 0.270 | 0.171 | 0.188 |
| Drift-triggered retraining | 0.147 | 0.283 | 0.176 | 0.188 |
| Chronos-Bolt small, zero-shot | 0.158 | **0.242** | 0.170 | 0.186 |
| Blend: 50% Chronos + 50% tuned LightGBM | 0.137 | 0.251 | **0.157** | **0.171** |

1. **Error roughly doubled at the shock** (tuned LightGBM went from 0.135 to 0.285) and stayed about 30% higher. Most of that lasting gap comes from a quieter city, not a broken model: the share of zone-hours averaging under 2 pickups an hour rose from 12% to 27%.
2. **Zero-shot Chronos beat tuned LightGBM in the shock** (Diebold-Mariano p = 0.049) and lost in stable periods.
3. **Retraining bought little.** No schedule improved shock error significantly, and retraining every 3 months on 6 months of data was worse in calm periods.
4. **A 50/50 blend, with the weight fixed before testing,** was best or statistically tied for best in every period.

The full write-up is in the blog. **[RESULTS.md](RESULTS.md)** has the extra analyses that didn't fit there: 1-hour and 1-week horizons, zone groups, bias, hour-of-day, holidays, blend-weight sensitivity, every zone, feature importance and the full significance tests.

---

## Repository layout

```text
.
├── notebooks/
│   └── ML_Project_Final.ipynb    # the team notebook (Google Colab), run end to end with outputs
├── src/                          # the same pipeline as a command-line package
│   ├── run.py                    # one command runs every stage
│   ├── taxi/                     # config, data, features, models, drift, foundation models, evaluation
│   ├── seed_from_team.py         # copy existing notebook predictions in, so they aren't recomputed
│   └── make_rq2_figures.py
├── scripts/
│   ├── extra_analyses.py         # the analyses in RESULTS.md
│   └── blog_figures/             # recreate every figure and table image in the blog
├── data/
│   ├── panel.parquet             # 100 zones x 61,368 hours of pickups (22 MB): skip the 2-hour download
│   └── cleaning_report.csv       # rows dropped per month and per rule
├── results/
│   ├── summary.md                # every main table in one file
│   ├── tables/                   # WAPE, Diebold-Mariano, tuning, drift, noise floor, cost, Chronos ranges
│   ├── figures/                  # pipeline figures
│   ├── extra/                    # extra analyses (CSV + PNG)
│   └── blog_figures/             # figures used in the blog
├── RESULTS.md                    # extra results not in the blog
├── requirements.txt
└── LICENSE
```

The notebook and `src/` implement the same method. `src/` reproduces the notebook's predictions exactly: the maximum difference on every shared prediction file is 0.0. Use the notebook to read the work step by step with its outputs, and `src/` to rerun it.

---

## How to run it yourself

### Option A: read or rerun the notebook (easiest)

1. Open `notebooks/ML_Project_Final.ipynb` on GitHub to read it with all outputs, or open it in [Google Colab](https://colab.research.google.com/) (File → Open notebook → GitHub).
2. To rerun it:
   - Upload `data/panel.parquet` to your Google Drive at `MyDrive/nyc_taxi/panel.parquet`.
   - Start from **Step 2** ("START HERE"). Step 1 downloads and rebuilds the panel from the raw TLC files, which takes 1–2 hours, and you don't need it.
3. **Before running Step 9 (Chronos), switch to a GPU runtime** (Runtime → Change runtime type). On a CPU it takes about 80 minutes; on a GPU, minutes.

### Option B: command line

```bash
git clone https://github.com/<OWNER>/<REPO>.git && cd <REPO>
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt

# 1. Smoke test, 1–2 minutes: 15 zones, small models, a stand-in for Chronos
python src/run.py --stage all --quick --fm-models seasonal-naive-check

# 2. Full run on the 100 zones (uses data/panel.parquet; writes to results_full/)
python src/run.py --stage all --out results_full
```

**Stages.** Run any subset, e.g. `python src/run.py --stage policies drift evaluate`. Predictions already saved are skipped; add `--force` to recompute them.

| Stage | What it does | Time on 2 CPU cores |
|---|---|---|
| `data` | Download TLC trips 2018–2024 and build the panel (skipped if `data/panel.parquet` exists) | 1–2 h, network-bound |
| `check` | Leakage check: rebuilds random rows by hand and confirms no input uses the future | ~1 min |
| `baselines` | Seasonal naive and historical average, at 1, 24 and 168 hours ahead | ~1 min |
| `gbm` | LightGBM, raw and normalised, at 3 horizons | ~1 min per fit |
| `tune` | Choose LightGBM settings on Apr–Jun 2019 with early stopping | ~30 min |
| `policies` | Retrain every 6 and every 3 months (`--monthly` adds monthly retraining) | ~35 min |
| `drift` | Page-Hinkley alarms, a 9-setting sensitivity grid, drift-triggered retraining | ~5 min |
| `fm` | Chronos-Bolt zero-shot (add `--device cuda` on a GPU) | ~80 min on CPU, minutes on GPU |
| `evaluate` | Tables, Diebold-Mariano tests, noise floor, cost, figures, `summary.md` | ~1 min |

**Foundation models only:** `python src/run.py --stage fm evaluate --fm-models chronos-bolt-small --device cuda`

**Extra analyses and blog figures** need the prediction files from a full run:

```bash
python scripts/extra_analyses.py --panel data/panel.parquet --preds results_full/preds --out results/extra
python scripts/blog_figures/figs.py --panel data/panel.parquet --preds results_full/preds --out results/blog_figures
python scripts/blog_figures/tables.py --out results/blog_figures
python scripts/blog_figures/header2.py --panel data/panel.parquet --out results/blog_figures
```

The prediction files (about 260 MB) aren't in the repository because of GitHub's size limits. Everything computed from them is in `results/`.

### Rebuilding the data from scratch

```bash
python src/run.py --stage data          # downloads 84 monthly files from the NYC TLC, about 4–5 GB of raw trip files
```

Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), yellow taxis, January 2018 to December 2024.

**Cleaning:**
- 1.63% of trips are removed: unknown zones, out-of-month timestamps and impossible trips. `data/cleaning_report.csv` lists the counts per month and rule.
- The 100 busiest zones, which hold 99.25% of valid trips, are kept.
- Every zone-hour with no trips is filled with 0.

---

## Method in brief

- **Task:** forecast pickups for each zone-hour, 24 hours ahead. Every input uses only data known at the forecast origin, and an automated check enforces this.
- **Splits:**
  - training: Jan 2018 – Mar 2019
  - validation: Apr – Jun 2019, where all tuning is done
  - final fit: up to Jun 2019
  - test: Jul 2019 – Dec 2024 (66 months), reported in four periods
- **Metric:** WAPE, the total absolute error divided by total pickups. It works with zero counts, which MAPE doesn't.
- **Significance:** a Diebold-Mariano test on daily citywide WAPE differences, with a Newey-West variance over 7 lags (`src/taxi/evaluate.py`).
- **LightGBM:** one global model with a Poisson objective. The normalised version divides features and target by each zone's mean over the last 168 hours. Tuned setting: 255 leaves, at least 500 rows per leaf, 696 trees.
- **Chronos-Bolt small:**
  - At each midnight it reads each zone's last 512 hours and forecasts 48; we keep hours 25–48, the next calendar day.
  - It gives the 10th, 50th and 90th percentiles.
  - A self-test pushes a seasonal-naive "model" through the same pipeline and reproduces the team's predictions exactly.
- **Drift detector:** Page-Hinkley on the model's daily error (δ = 0.02, threshold 1.5, daily error capped at 0.5). A retrain starts 28 days after each alarm, using the last 6 months.

All settings live in `src/taxi/config.py`.

## Limitations

- **One shock.** The results may not hold for other kinds of change.
- **Some choices overlap the test years.** The detector settings and the list of the 100 busiest zones used data from them. The detector's sensitivity grid is in `results/tables/drift_detector_sensitivity.csv`.
- **Uneven retraining comparison.** The retraining policies use the team's original LightGBM settings, not the tuned ones.
- **Possible pretraining exposure.** Chronos's published pretraining collection appears to include NYC taxi counts from 2015 (not our test years).
- **Many tests.** The Diebold-Mariano tests have no multiple-comparison correction.

## Acknowledgements

- **Data:** NYC TLC.
- **Pretrained model:** `amazon/chronos-bolt-small`, Apache-2.0, used unchanged.
- **Libraries:** LightGBM, pandas, NumPy, SciPy, scikit-learn, matplotlib.

## License

Code: MIT (see `LICENSE`). Data comes from the NYC TLC under its own terms. Chronos-Bolt is Apache-2.0.
