# Data

- **`panel.parquet`** (22 MB): pickups for the 100 busiest NYC yellow-taxi zones in every hour from 1 Jan 2018 to 31 Dec 2024. That's 6,136,800 rows (100 zones × 61,368 hours) with no missing values.
  - Columns: `hour`, `PULocationID`, `pickups`, `year`, `month`, `dayofweek`, `hour_of_day`, `is_weekend`, `is_holiday`, `dst_transition_hour`, `Borough`, `Zone`, `zone_group`.
  - `dst_transition_hour` marks the 14 clock-change hours, which are never scored.
- **`cleaning_report.csv`**: for each of the 84 monthly files, the rows in, the rows dropped by each rule, and the rows kept.

To rebuild both from the raw TLC files: `python src/run.py --stage data` (downloads about 4–5 GB; 1–2 hours).

Source: NYC Taxi and Limousine Commission, TLC Trip Record Data (public).
