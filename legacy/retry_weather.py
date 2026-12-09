"""Retry the two archive gaps and rerun the matched study if eligible temperatures return."""
from experiments.train_weather import read_weather, train_weather
from experiments.train import ROOT
from legacy.download_weather import ENDPOINT, fetch, VARIABLE
from forecasting.build_features import CURRENT_LOAD_CALENDAR

from datetime import date, datetime, timezone
import json
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd


def fill_missing(original, fresh):
    # Request one observed day beside each gap as a control for coordinates and alignment.
    previous = original.loc[fresh.index]
    overlap = previous.notna() & fresh.notna()
    if not overlap.any():
        raise ValueError("No populated overlap to validate retry against original")
    if not previous[overlap].equals(fresh[overlap]):
        raise ValueError("Overlapping values changed; inspect the revised source before merging")
    return fresh.loc[previous.isna() & fresh.notna()]


def probe_leads(first, last, folder, missing_index):
    """Measure other lead offsets on the same missing hours, for diagnosis only."""
    variables = [f"temperature_2m_previous_day{i}" for i in (1, 2, 3)]
    url = ENDPOINT + "?" + urlencode(dict(latitude=43.65, longitude=-79.38, models="gfs_seamless",
        hourly=",".join(variables), timezone="GMT", start_date=str(first), end_date=str(last)))
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    (folder / "lead_probe.json").write_bytes(raw)
    data = json.loads(raw)
    index = pd.to_datetime(data["hourly"]["time"], utc=True)
    counts = {}
    for variable in variables:
        series = pd.Series(data["hourly"][variable], index=index, dtype=float)
        counts[variable] = int(series.loc[missing_index].notna().sum())
    return dict(source_url=url, remaining_missing_hours=len(missing_index), populated_per_lead=counts)


def compare(run_name):
    def predictions(name):
        return pd.read_csv(ROOT / "data/processed" / f"{name}_predictions.csv.gz",
                           float_precision="round_trip").set_index("target_start_utc", verify_integrity=True)
    old, new = predictions("weather"), predictions(run_name)
    if not old.index.isin(new.index).all():
        raise ValueError("Recovery lost previously scored hours")
    rows = []
    for split in ("Validation", "Test"):
        common = old.index[old.split.eq(split)]
        all_hours = new.index[new.split.eq(split)]
        for key in old.filter(like=" | prediction MW").columns:
            def mae(frame, index):
                return (frame.loc[index,key] - frame.loc[index,"ontario_demand_mw"]).abs().mean()
            before, after = mae(old, common), mae(new, common)
            added = all_hours.difference(common)
            rows.append(dict(split=split, prediction=key, original_hours=len(common), recovered_hours=len(added),
                             original_mae_mw=before, rerun_common_mae_mw=after, common_delta_mw=after-before,
                             recovered_only_mae_mw=mae(new, added), rerun_all_mae_mw=mae(new, all_hours)))
    pd.DataFrame(rows).to_csv(ROOT / "results" / run_name / "comparison.csv", index=False)


def main():
    weather, sources = read_weather()
    run_name = "weather_retry_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = ROOT / "data/raw/weather" / run_name
    output = ROOT / "results" / run_name
    output.mkdir(parents=True)
    audit = []
    recovered = []
    for first, last in [(date(2021,3,1), date(2021,3,25)), (date(2023,12,29), date(2024,1,21))]:
        record = dict(first=str(first), last=str(last))
        audit.append(record)
        try:
            fetch(first, last, root)
            folder = root / f"{first}_{last}"
            raw = json.loads((folder / "response.json").read_text())
            fresh = pd.Series(raw["hourly"][VARIABLE], index=pd.to_datetime(raw["hourly"]["time"], utc=True),
                              dtype=float)
            additions = fill_missing(weather, fresh)
            record.update(recovered=len(additions), nulls=int(fresh.isna().sum()))
            recovered.append(additions)
            sources.append(json.loads((folder / "source.json").read_text()))
            missing = fresh.index[fresh.isna() & weather.loc[fresh.index].isna()]
            if len(missing):
                try:
                    record["lead_probe"] = probe_leads(first, last, folder, missing)
                except (ValueError, KeyError, OSError) as exc:
                    record["lead_probe_error"] = str(exc)
        except (ValueError, KeyError, OSError) as exc:
            record["error"] = str(exc)
        print(record, flush=True)
    (output / "retry.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(f"Retry diagnostics: {output}")
    if not recovered:
        sys.exit("Incomplete retry. Inspect retry.json and repeat from a working connection.")
    added = pd.concat(recovered)
    weather.loc[added.index] = added
    features = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz")
    usable = features.dropna(subset=CURRENT_LOAD_CALENDAR + ["ontario_demand_mw"])
    usable_times = pd.to_datetime(usable.loc[usable.market_date.ge("2021-03-01"), "target_start_utc"], utc=True)
    if not added.index.isin(usable_times).any():
        if any("error" in record for record in audit):
            sys.exit("No eligible recovery on completed requests. Another gap could not be checked.")
        print("Zero additional eligible hours. Original model comparison still applies.")
        return
    train_weather(weather, sources, run_name)
    compare(run_name)
    print(f"Comparison: {output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
