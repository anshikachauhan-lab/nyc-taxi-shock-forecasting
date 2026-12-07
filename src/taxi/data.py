"""Step 1 (team code, unchanged from ML_Project_-_attempt.ipynb cell 1.2): download the TLC files,
clean each month, count pickups per (hour, zone), and build the complete zone-by-hour panel.
Run through run.py --stage data, or directly with the commands in the docstring below."""

"""
NYC yellow taxi trips -> hourly pickups per taxi zone (a zone-by-hour panel).

Three steps, run in order:

  1) python nyc_taxi_pipeline.py download  --start 2018-01 --end 2024-12 --dir data/raw
  2) python nyc_taxi_pipeline.py aggregate --start 2018-01 --end 2024-12 --dir data/raw --out data/hourly_pickups.parquet
  3) python nyc_taxi_pipeline.py panel     --hourly data/hourly_pickups.parquet --lookup data/raw/taxi_zone_lookup.csv --out data/panel.parquet --top-zones 100

Why this design: each monthly file has millions of rows, so we read only the
columns we need, clean and count one month at a time, and keep just the
hourly counts. The result is small enough to fit in memory.

"""

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://d37ci6vzurychx.cloudfront.net"
TRIP_URL = BASE + "/trip-data/yellow_tripdata_{y}-{m:02d}.parquet"
ZONE_URL = BASE + "/misc/taxi+_zone_lookup.csv"

NEEDED = ["tpep_pickup_datetime", "PULocationID"]
OPTIONAL = ["tpep_dropoff_datetime", "trip_distance", "total_amount"]
VALID_ZONES = list(range(1, 264))   # IDs 264 and 265 are "unknown" in the TLC lookup
AIRPORT_IDS = {1, 132, 138}         # EWR, JFK, LaGuardia


def month_range(start, end):
    """'2018-01', '2018-03' -> [(2018, 1), (2018, 2), (2018, 3)]"""
    periods = pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")
    return [(p.year, p.month) for p in periods]


# --------------------------------------------------------------------------
# Step 1: download
# --------------------------------------------------------------------------
def fetch(url, dest, retries=3):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            return "downloaded"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):      # CloudFront answers 403 for files that don't exist
                return f"not found ({e.code})"
            time.sleep(2 * attempt)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * attempt)
    return "failed"


def download(start, end, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("zone lookup:", fetch(ZONE_URL, out_dir / "taxi_zone_lookup.csv"))
    for y, m in month_range(start, end):
        name = f"yellow_tripdata_{y}-{m:02d}.parquet"
        print(name, "->", fetch(TRIP_URL.format(y=y, m=m), out_dir / name))


# --------------------------------------------------------------------------
# Step 2: clean one month and count pickups per (hour, zone)
# --------------------------------------------------------------------------
def clean_and_count(df, year, month, trip_filters=True):
    """Return (hourly counts, cleaning stats) for one monthly file.

    Rules, applied in order (each row is counted under the first rule it breaks):
      1. missing pickup time or pickup zone
      2. pickup time outside the file's own month (the files contain stray dates)
      3. pickup zone not in 1..263 (264 and 265 are 'unknown')
      4. impossible trips (optional): drop-off before pickup, negative distance,
         negative total fare (the negative fares are refunds and disputes)
    Zero-fare and zero-distance trips are kept: they are still real pickups.
    """
    stats = {"year": year, "month": month, "rows_in": len(df)}

    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    zone = pd.to_numeric(df["PULocationID"], errors="coerce")

    keep = pickup.notna() & zone.notna()
    stats["drop_null"] = int((~keep).sum())

    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    in_month = (pickup >= start) & (pickup < end)
    stats["drop_out_of_month"] = int((keep & ~in_month).sum())
    keep &= in_month

    good_zone = zone.isin(VALID_ZONES)
    stats["drop_bad_zone"] = int((keep & ~good_zone).sum())
    keep &= good_zone

    bad_trip = pd.Series(False, index=df.index)
    if trip_filters:
        if "tpep_dropoff_datetime" in df:
            bad_trip |= pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce") < pickup
        if "trip_distance" in df:
            bad_trip |= df["trip_distance"] < 0
        if "total_amount" in df:
            bad_trip |= df["total_amount"] < 0
    stats["drop_bad_trip"] = int((keep & bad_trip).sum())
    keep &= ~bad_trip

    stats["rows_kept"] = int(keep.sum())
    counts = (
        pd.DataFrame({"hour": pickup[keep].dt.floor("h"),
                      "PULocationID": zone[keep].astype("int16")})
        .groupby(["hour", "PULocationID"]).size().rename("pickups").reset_index()
    )
    return counts, stats


def aggregate(raw_dir, out_path, start, end, trip_filters=True):
    import pyarrow.parquet as pq   # imported here so the module loads without pyarrow

    raw_dir, out_path = Path(raw_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames, reports = [], []

    for y, m in month_range(start, end):
        f = raw_dir / f"yellow_tripdata_{y}-{m:02d}.parquet"
        if not f.exists():
            print(f"  skipping {f.name} (not downloaded)")
            continue
        names = pq.ParquetFile(f).schema.names
        missing = [c for c in NEEDED if c not in names]
        if missing:
            raise SystemExit(f"{f.name} lacks columns {missing}; columns found: {names}")
        cols = NEEDED + ([c for c in OPTIONAL if c in names] if trip_filters else [])
        counts, stats = clean_and_count(pd.read_parquet(f, columns=cols), y, m, trip_filters)
        frames.append(counts)
        reports.append(stats)
        print(f"  {y}-{m:02d}: {stats['rows_in']:>9,} rows in, "
              f"{stats['rows_kept']:>9,} kept ({stats['rows_kept'] / max(stats['rows_in'], 1):.1%})")

    if not frames:
        raise SystemExit("No monthly files found. Run the download step first.")

    hourly = pd.concat(frames, ignore_index=True)
    hourly.to_parquet(out_path, index=False)
    report = pd.DataFrame(reports)
    report.to_csv(out_path.with_name("cleaning_report.csv"), index=False)
    print(f"\nSaved {len(hourly):,} (hour, zone) rows -> {out_path}")
    print(f"Saved cleaning log -> {out_path.with_name('cleaning_report.csv')}")
    print("\nSanity check, kept pickups per month (should dip sharply in spring 2020):")
    print(report.set_index(["year", "month"])["rows_kept"].to_string())


# --------------------------------------------------------------------------
# Step 3: complete zone-by-hour panel with calendar features
# --------------------------------------------------------------------------
def build_panel(hourly, lookup=None, top_zones=None):
    """Turn sparse (hour, zone, pickups) rows into a complete panel.

    Hours with no pickups in a zone become 0 (that is real zero demand), but only
    for months that actually have data, so a missing file is never filled with zeros.
    """
    hourly = hourly.copy()
    hourly["hour"] = pd.to_datetime(hourly["hour"])

    if top_zones:
        keep_ids = hourly.groupby("PULocationID")["pickups"].sum().nlargest(top_zones).index
        hourly = hourly[hourly["PULocationID"].isin(keep_ids)]
    zones = sorted(hourly["PULocationID"].unique())

    months = hourly["hour"].dt.to_period("M").unique()
    pieces = [pd.date_range(p.start_time, p.end_time.ceil("h"), freq="h", inclusive="left")
              for p in sorted(months)]
    hours = pieces[0].append(pieces[1:]) if len(pieces) > 1 else pieces[0]

    index = pd.MultiIndex.from_product([hours, zones], names=["hour", "PULocationID"])
    panel = (hourly.set_index(["hour", "PULocationID"])
             .reindex(index, fill_value=0).reset_index())
    panel["pickups"] = panel["pickups"].astype("int32")

    h = panel["hour"]
    panel["year"] = h.dt.year
    panel["month"] = h.dt.month
    panel["dayofweek"] = h.dt.dayofweek
    panel["hour_of_day"] = h.dt.hour
    panel["is_weekend"] = panel["dayofweek"] >= 5

    from pandas.tseries.holiday import USFederalHolidayCalendar
    holidays = USFederalHolidayCalendar().holidays(start=h.min(), end=h.max())
    panel["is_holiday"] = h.dt.normalize().isin(holidays)

    # TLC timestamps are local New York time with no timezone. Twice a year the clock
    # change creates one hour that never happens and one that happens twice, so those
    # hours have wrong counts. Flag them so you can exclude them from evaluation.
    local = hours.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    odd_hours = hours[np.asarray(local.isna())]
    panel["dst_transition_hour"] = h.isin(odd_hours)

    if lookup is not None:
        lk = lookup.rename(columns={"LocationID": "PULocationID"})[["PULocationID", "Borough", "Zone"]]
        panel = panel.merge(lk, on="PULocationID", how="left")
        panel["zone_group"] = np.where(
            panel["PULocationID"].isin(AIRPORT_IDS), "airport",
            np.where(panel["Borough"] == "Manhattan", "manhattan", "other_boroughs"))

    return panel.sort_values(["PULocationID", "hour"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download monthly yellow-taxi files and the zone lookup")
    d.add_argument("--start", required=True, help="first month, e.g. 2018-01")
    d.add_argument("--end", required=True, help="last month, e.g. 2024-12")
    d.add_argument("--dir", default="data/raw")

    a = sub.add_parser("aggregate", help="clean each month and count pickups per hour and zone")
    a.add_argument("--start", required=True)
    a.add_argument("--end", required=True)
    a.add_argument("--dir", default="data/raw")
    a.add_argument("--out", default="data/hourly_pickups.parquet")
    a.add_argument("--no-trip-filters", action="store_true",
                   help="only drop rows with bad pickup time/zone; keep every other trip")

    p = sub.add_parser("panel", help="build the complete zone-by-hour panel with features")
    p.add_argument("--hourly", default="data/hourly_pickups.parquet")
    p.add_argument("--lookup", default="data/raw/taxi_zone_lookup.csv")
    p.add_argument("--out", default="data/panel.parquet")
    p.add_argument("--top-zones", type=int, default=None, help="keep only the N busiest zones")

    args = ap.parse_args()
    if args.cmd == "download":
        download(args.start, args.end, args.dir)
    elif args.cmd == "aggregate":
        aggregate(args.dir, args.out, args.start, args.end, trip_filters=not args.no_trip_filters)
    else:
        lookup = pd.read_csv(args.lookup) if Path(args.lookup).exists() else None
        panel = build_panel(pd.read_parquet(args.hourly), lookup, args.top_zones)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(args.out, index=False)
        print(f"Saved panel: {len(panel):,} rows, {panel['PULocationID'].nunique()} zones, "
              f"{panel['hour'].min()} to {panel['hour'].max()} -> {args.out}")


if __name__ == "__main__":
    main()