# Extended results

These are the results that didn't fit in the blog. Unless a section says otherwise, everything is **24 hours ahead** and scored on the same **4,825,300 zone-hours**.
- **WAPE** = total absolute error ÷ total actual pickups. Lower is better.
- **Periods:**
  - Pre-shock: Jul 2019 – Feb 2020
  - Shock: Mar – Dec 2020
  - Recovery: 2021–22
  - New normal: 2023–24

Where to find the files:
- Section 1 comes from the notebook's printed outputs.
- Sections 2–7 come from `scripts/extra_analyses.py` (CSV files in `results/extra/`).
- Sections 8–10 come from `src/run.py` (`results/tables/`).

---

## 1. Other horizons: 1 hour and 1 week ahead

The blog reports 24 hours ahead. The notebook also ran the baselines and the static LightGBM models at 1 hour and 168 hours (1 week) ahead.

| WAPE | Pre-shock | Shock | Recovery | New normal |
|---|---|---|---|---|
| **1 hour ahead** | | | | |
| Seasonal naive (same hour last week) | 0.203 | 0.360 | 0.213 | 0.238 |
| Seasonal naive (same hour, nearest day) | 0.254 | 0.338 | 0.266 | 0.290 |
| Historical average (static) | 0.293 | 6.079 | 1.822 | 1.517 |
| LightGBM raw | 0.122 | 0.241 | 0.151 | 0.160 |
| LightGBM normalised | 0.123 | 0.220 | 0.146 | 0.156 |
| **1 week ahead** | | | | |
| Seasonal naive | 0.203 | 0.360 | 0.213 | 0.238 |
| LightGBM raw | 0.171 | **0.541** | 0.283 | 0.291 |
| LightGBM normalised | 0.171 | 0.400 | 0.190 | 0.212 |

**What it shows:**
- **The shorter the horizon, the less the shock hurts.** One hour ahead, LightGBM's error only rises from 0.12 to 0.22. The last hour's pickups already carry the news.
- **One week ahead, both LightGBM versions are worse than "same hour last week" during the shock.** Normalising narrows the gap (raw 1.50×, normalised 1.11× the baseline's error) but doesn't close it. In 2021–24 only the normalised model beats the baseline; the raw one stays worse (1.22–1.33×).
- **The historical average** (a fixed zone × weekday × hour mean from 2018–19) has **six times the city's total demand** as its error in 2020. It's the clearest picture of what a model that never updates does in a shock.

## 2. By zone group: where each model wins

| WAPE | Pre-shock | Shock | Recovery | New normal |
|---|---|---|---|---|
| **Airports (JFK, LaGuardia)** | | | | |
| Seasonal naive | 0.217 | 0.465 | 0.222 | 0.231 |
| LightGBM tuned | **0.162** | 0.394 | 0.174 | 0.175 |
| Chronos | 0.173 | **0.313** | 0.179 | 0.183 |
| Blend 50/50 | **0.162** | 0.344 | **0.171** | **0.172** |
| **Manhattan (60 zones)** | | | | |
| Seasonal naive | 0.195 | 0.341 | 0.202 | 0.228 |
| LightGBM tuned | **0.127** | 0.263 | 0.152 | 0.166 |
| Chronos | 0.151 | **0.226** | 0.162 | 0.179 |
| Blend 50/50 | 0.130 | 0.233 | **0.148** | **0.163** |
| **Other boroughs (38 zones)** | | | | |
| Seasonal naive | 0.554 | 0.892 | 0.753 | 0.745 |
| LightGBM tuned | 0.414 | 0.895 | 0.678 | 0.647 |
| Chronos | 0.417 | **0.675** | **0.582** | **0.574** |
| Blend 50/50 | **0.405** | 0.754 | 0.607 | 0.589 |

**What it shows:**
- **Chronos's shock advantage is biggest at the airports** (0.313 vs 0.394). Airport demand collapsed hardest when air travel stopped.
- **In the outer boroughs, Chronos stays ahead of LightGBM in every period after the shock.** These zones changed the most, and in the shock the tuned LightGBM there was no better than seasonal naive.
- **Manhattan behaves like the city as a whole.** It dominates citywide WAPE because it has the most trips.
- See `results/extra/wape_by_zone_group_all_models.csv` for every model, retraining policies included.

## 3. Bias: did models over- or under-forecast?

Bias = total (forecast − actual) ÷ total actual pickups. A positive value means the model expected more pickups than happened.

| Bias | Pre-shock | Shock | Recovery | New normal |
|---|---|---|---|---|
| Seasonal naive | +0.1% | **+11.4%** | −0.4% | 0.0% |
| LightGBM raw | +0.6% | **+15.0%** | +1.8% | +1.9% |
| LightGBM tuned | −0.1% | +7.8% | −0.4% | −0.6% |
| Retrain every 3 months | +0.3% | +9.2% | +1.0% | +0.6% |
| Drift-triggered | −0.4% | +4.6% | −4.4% | −2.1% |
| Chronos | −1.9% | **+0.9%** | −3.2% | −2.9% |
| Blend 50/50 | −1.0% | +4.4% | −1.8% | −1.8% |

**What it shows:**
- **During the shock, every LightGBM version systematically over-forecast.** The raw model expected 15% more rides than happened, and even the tuned, normalised one 7.8% more. That's the "stale rules" failure in numbers: the models kept expecting a busier city.
- **Chronos was almost unbiased in 2020 (+0.9%).** Since it rebuilds each forecast from the last three weeks, it had no memory of the busier city to pull it up.
- **In calm periods Chronos under-forecasts by about 2–3%.** This may be because it forecasts the median, which for skewed count data sits below the mean [interpretation].
- `results/extra/fig_bias.png` charts this table.

## 4. Error by hour of day

| WAPE | 3 am | 5 am | 8 am | noon | 5 pm | 8 pm | 11 pm |
|---|---|---|---|---|---|---|---|
| LightGBM tuned, pre-shock | 0.242 | 0.224 | 0.133 | 0.110 | 0.115 | 0.138 | 0.180 |
| Chronos, pre-shock | 0.273 | 0.257 | 0.170 | 0.129 | 0.136 | 0.163 | 0.199 |
| LightGBM tuned, shock | 0.826 | 0.589 | 0.266 | 0.235 | 0.240 | 0.308 | 0.480 |
| Chronos, shock | **0.566** | **0.470** | 0.235 | 0.202 | 0.210 | 0.279 | **0.381** |
| LightGBM tuned, new normal | 0.366 | 0.409 | 0.177 | 0.136 | 0.149 | 0.175 | 0.240 |
| Chronos, new normal | **0.343** | **0.361** | 0.196 | 0.148 | 0.162 | 0.197 | 0.245 |

**What it shows:**
- **The shock broke the night first.** LightGBM's 3 am error went from 0.24 to 0.83, while its midday error only doubled.
- **Even in 2023–24, Chronos beats LightGBM between about midnight and 5 am,** but loses in the daytime. Night-time demand changed shape for good (less nightlife and late travel), and LightGBM's frozen hour-of-day pattern never fully adjusted. This is direct evidence for the "change in shape, not just level" explanation in the blog.
- `results/extra/fig_wape_by_hour.png` shows all 24 hours.

## 5. Holidays: does LightGBM's calendar knowledge matter?

| WAPE on US federal holidays | Pre-shock | Shock | Recovery | New normal |
|---|---|---|---|---|
| Seasonal naive | 0.634 | 0.720 | 0.443 | 0.556 |
| LightGBM tuned | **0.230** | **0.433** | **0.262** | **0.277** |
| Chronos | 0.532 | 0.631 | 0.355 | 0.449 |
| Blend 50/50 | 0.351 | 0.497 | 0.264 | 0.330 |
| *Same models, non-holidays* | | | | |
| LightGBM tuned | 0.132 | 0.282 | 0.160 | 0.173 |
| Chronos | 0.148 | 0.235 | 0.166 | 0.181 |

**What it shows:**
- **On holidays LightGBM is far better than Chronos,** often less than half its error. Chronos has no calendar input; on a holiday it extends an ordinary weekday pattern.
- This supports the blog's explanation of why the specialist wins in stable periods. It also points to a cheap improvement: give the blend a higher LightGBM weight on known holidays.
- Holidays are a small share of hours, so they move period-level WAPE only a little (see `zone_hours` in `results/extra/wape_holidays.csv`).

## 6. How sensitive is the blend to its 50/50 weight?

The weight was fixed at 50/50 in the project proposal. This table is an **after-the-fact check, not how the weight was chosen**: picking a weight from it would be fitting to the test data.

| Weight on Chronos | Pre-shock | Shock | Recovery | New normal |
|---|---|---|---|---|
| 0.0 (LightGBM only) | 0.135 | 0.285 | 0.163 | 0.175 |
| 0.2 | **0.133** | 0.269 | 0.158 | 0.171 |
| 0.3 | 0.134 | 0.262 | 0.157 | **0.171** |
| 0.4 | 0.135 | 0.256 | **0.157** | **0.171** |
| **0.5 (used)** | 0.137 | 0.251 | 0.157 | 0.171 |
| 0.7 | 0.144 | 0.244 | 0.160 | 0.175 |
| 0.9 | 0.152 | **0.241** | 0.166 | 0.182 |
| 1.0 (Chronos only) | 0.158 | 0.242 | 0.170 | 0.186 |

**What it shows:**
- **In calm periods, a 50/50 blend is within 0.004 WAPE of the best possible weight.** In the shock it's 0.010 behind the best.
- **The best weight depends on the regime:** about 0.2–0.4 on Chronos in calm periods and about 0.9 in the shock. A blend that shifted weight toward Chronos when the drift detector fires is a natural next experiment.
- `results/extra/fig_blend_weight.png` charts this table.

## 7. Every zone

`results/extra/wape_by_zone.csv` lists all 100 zones, sorted by how much tuned LightGBM's error rose from pre-shock to the new normal. For each zone it gives the zone group, mean pickups per hour in each period, and WAPE for LightGBM and Chronos.

The 8 zones whose error rose most are all outer-borough zones that lost 60–80% of their volume:

| Zone | Pickups/hour, pre-shock → new normal | LightGBM WAPE, pre-shock → new normal |
|---|---|---|
| Carroll Gardens | 3.65 → 0.72 | 0.44 → 1.07 |
| Old Astoria | 4.30 → 0.96 | 0.41 → 0.97 |
| Elmhurst | 3.03 → 0.85 | 0.50 → 1.04 |
| Steinway | 4.57 → 1.05 | 0.40 → 0.92 |
| Woodside | 4.39 → 1.17 | 0.41 → 0.89 |
| Prospect Heights | 1.51 → 0.69 | 0.70 → 1.14 |
| Cobble Hill | 4.42 → 0.95 | 0.40 → 0.83 |
| Flushing Meadows–Corona Park | 3.80 → 1.55 | 0.50 → 0.90 |

**The opposite case is East Elmhurst,** next to LaGuardia. Its volume rose about 15× (1.2 → 18.6 pickups an hour) and its error *fell*. It's a structural break that a citywide drift detector can't see.

## 8. Feature importance (tuned LightGBM, share of total gain)

| Feature | Share |
|---|---|
| Same hour, 1 week before the target | 48.1% |
| Same hour, 2 weeks before | 26.2% |
| Pickups at the forecast origin | 8.3% |
| Zone | 6.1% |
| Hour of day | 4.1% |
| Day of week | 1.9% |
| Pickups 1 hour before the origin | 1.4% |
| Recent level (log of the 168-hour mean) | 0.8% |
| Same hour on the latest known day | 0.8% |
| Month | 0.6% |
| Holiday flag | 0.6% |
| Pickups 2 hours before the origin | 0.5% |
| Mean of the last 24 hours | 0.5% |

**What it shows:**
- **Three quarters of the model's gain comes from the two weekly lags.** LightGBM is essentially a much smarter seasonal-naive forecast.
- **The holiday flag has only 0.6% of the gain, but Section 5 shows it matters a lot on the few days it's on.** Importance by gain understates rare but decisive features.
- Source: `results/tables/feature_importance_gbm_normalized_tuned_h24.csv`.

## 9. The full significance tests

- **`results/tables/diebold_mariano_36_tests_notebook.csv`:** the 36 tests in the notebook and blog (9 model pairs × 4 periods), with the mean daily WAPE difference, p-value and verdict.
- **`results/tables/diebold_mariano_h24.csv`:** every model against seasonal naive and against the team's LightGBM (60 tests).
- **`results/tables/dm_chronos_vs_all.csv`:** Chronos against every other model.

**One result worth knowing.** Against the *team's untuned* LightGBM, Chronos's shock advantage is **not** significant (p = 0.078). That's despite a larger WAPE gap (0.242 vs 0.289) than against the tuned model, where p = 0.049. Daily error is very volatile in 2020, so the test is close to the 0.05 line either way. We treat Chronos's shock win as evidence, not proof.

## 10. Drift detector: every alarm, every setting

`results/tables/drift_detector_sensitivity.csv` lists every alarm date for 9 settings of the Page-Hinkley detector: δ ∈ {0.01, 0.02, 0.05} × threshold ∈ {1.0, 1.5, 2.0}.
- **Every setting fires 2–6 days after the shock onset** (13 March 2020).
- **Several of the looser settings also fire around New Year and early July,** which looks like holiday effects rather than drift.
- **Most settings fire around 22 Sep – 1 Oct 2023.** Daily pickups show a sharp one-day drop then, which coincides with the New York flash flood of 29 September 2023 [interpretation].

## 11. Cost

| Approach | Model fits | Fit time on 2 CPU cores |
|---|---|---|
| Static LightGBM (tuned) | 1 | 55 s |
| Retrain every 6 months, last 12 | 11 | 151 s |
| Retrain every 3 months, last 6 | 22 | 163 s |
| Drift-triggered | 5 | 48 s |
| Chronos-Bolt small, zero-shot | 0 | ~82 min of inference on CPU (~75 s per month for 100 zones) |

Source: `results/tables/cost_retrains_and_seconds.csv`. The Colab notebook reports longer times for the same steps (e.g. 642 s for the 6-month policy), because Colab's CPUs are slower and the notebook also builds the feature table.
