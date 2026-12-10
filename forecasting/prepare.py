"""Build and save the selected features before training."""
import gzip
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from forecasting.build_features import (CALENDAR, HOUR_FEATURES, MONTH, RECENT, WEEK, build_features,
                                        last_complete_day_load)
from forecasting.build_targets import read_targets
from forecasting.common import BASELINE, ROOT, SPLITS, TARGET, digest
from forecasting.weather import history_features, read_temperatures

CITIES = ["Toronto", "Ottawa", "London", "Sudbury", "Windsor"]
LOAD = {"latest": RECENT, "week": WEEK[1:], "month": MONTH, "weekly-lag": [BASELINE]}
SAME_HOUR = "Same hour 2 days ago"
WEATHER = ["heating", "cooling", "overnight", "preceding", "raw"]


def feature_table(args):
    """Build history on the full hourly grid before selecting dates and features."""
    targets = read_targets()
    targets[TARGET] = targets[TARGET].to_numpy(dtype=float, na_value=float("nan"))
    data = build_features(targets)
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    data["market_date"] = data.market_date.astype(str)
    for split, (first, last) in SPLITS.items():
        data.loc[data.market_date.between(first, last), "split"] = split
    load = data[TARGET]
    data = data.loc[data.split.notna()].copy()
    issue = pd.to_datetime(data.issue_time_utc, utc=True)

    # Select the requested demand and calendar inputs.
    cols = HOUR_FEATURES.copy() if args.calendar else []
    for group in LOAD:
        if group in args.load:
            cols.extend(LOAD[group])
    if args.calendar:
        cols.extend(CALENDAR)

    # Add weather inputs for the selected cities.
    weather_cols = {}
    if args.cities and args.weather:
        temps, _ = read_temperatures(args.cities)
        history = history_features(temps, issue)
        features = {}
        for city in args.cities:
            t = temps[city]
            features[city+" heating"] = (18-t).clip(lower=0)
            features[city+" cooling"] = (t-18).clip(lower=0)
            features[city+" raw"] = t
            weather_cols[city] = {"heating": city+" heating", "cooling": city+" cooling",
                                  "overnight": city+" overnight minimum", "preceding": city+" preceding cooling",
                                  "raw": city+" raw"}
        data = data.join(pd.DataFrame(features).join(history), validate="one_to_one")

    # Keep the original feature order so seeded training reproduces the saved model.
    original = [city for city in CITIES[:3] if city in weather_cols]
    for city in original:
        cols.extend(weather_cols[city][g] for g in ["heating","cooling","raw"] if g in args.weather)
    for g in ["overnight","preceding"]:
        if g in args.weather:
            cols.extend(weather_cols[city][g] for city in original)
    if "same-hour" in args.load:
        data[SAME_HOUR] = last_complete_day_load(load, issue)
        cols.append(SAME_HOUR)
    for city in CITIES[3:]:
        if city in weather_cols:
            cols.extend(weather_cols[city][g] for g in ["overnight","preceding","heating","cooling","raw"]
                        if g in args.weather)
    if not cols:
        raise ValueError("Select at least one predictor")
    return data, cols


# Save the selected inputs and a record of the run settings.
def prepare(args):
    data, cols = feature_table(args)
    out = ROOT / "data/processed" / args.run
    out.mkdir(parents=True, exist_ok=True)
    meta = ["split","market_date","issue_time_utc","target_start_utc","hour_ending",TARGET,BASELINE]
    table = data[list(dict.fromkeys(meta+cols))]

    # Count how many scheduled hours have complete inputs.
    coverage = table.groupby("split").size().to_frame("scheduled")
    coverage["eligible"] = table.dropna(subset=cols+[TARGET]).groupby("split").size()
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "hours.csv.gz"
        # A fixed gzip timestamp keeps the checksum stable between identical runs.
        with gzip.GzipFile(str(path), "wb", mtime=0) as stream:
            stream.write(table.to_csv(index=False).encode())
        spec = dict(columns=cols, cities=args.cities, weather=args.weather, load=args.load,
                    calendar=args.calendar, splits=SPLITS, sha256=digest(path), coverage=coverage.to_dict("index"))
        manifest = Path(tmp) / "features.json"
        manifest.write_text(json.dumps(spec, indent=2)+"\n")
        os.replace(path, out/path.name)
        os.replace(manifest, out/manifest.name)
    print(f"{len(cols)} predictors in {out}")
    print(coverage)
