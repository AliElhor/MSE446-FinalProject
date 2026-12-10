"""Compare ordered demand lags with the existing window summaries."""
import argparse

from experiments.demand import MODELS
from experiments.weather import CITIES, regional_inputs
from forecasting.build_features import CURRENT_LOAD_CALENDAR, last_complete_day_load
from forecasting.common import EST, ROOT
from forecasting.weather import history_features, read_temperatures
import pandas as pd
from sklearn.base import clone


# Collect individual past readings for the load-window comparison.
def ordered_windows(load, issue):
    recent = last_complete_day_load(load, issue)
    windows = {"Same hour 2 days ago": recent}
    for days in range(3, 9):
        when = issue.index - pd.Timedelta(days=days)
        windows[f"Same hour {days} days ago"] = load.reindex(when).to_numpy()
    end = pd.DatetimeIndex(issue.dt.tz_convert(EST).dt.normalize())
    for hour in range(24):
        when = end - pd.Timedelta(hours=24-hour)
        windows[f"Last complete day HE{hour+1}"] = load.reindex(when).to_numpy()
    return pd.DataFrame(windows, index=issue.index)


# Combine demand, weather and load windows into one table.
def load_window_data():
    folder = ROOT / "data/processed"
    target = "ontario_demand_mw"
    data = pd.read_csv(folder / "demand_calendar_features.csv.gz", float_precision="round_trip")
    data = data[data.market_date.ge("2021-03-01")].copy()
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    issue = pd.to_datetime(data.issue_time_utc, utc=True)
    targets = pd.read_csv(folder / "targets.csv", usecols=["target_start_utc", target])
    targets.index = pd.to_datetime(targets.target_start_utc, utc=True)
    windows = ordered_windows(targets[target], issue)
    temps = read_temperatures(CITIES)[0]
    weather, sets = regional_inputs(temps)
    history = history_features(temps, issue)
    base = CURRENT_LOAD_CALENDAR + sets["Three city degrees"] + list(history)
    recent = base + ["Same hour 2 days ago"]
    data = data.join(weather).join(history).join(windows)
    return data, base, recent, windows


# Compare recent demand readings with the existing summaries.
def compare_load_windows():
    folder = ROOT / "data/processed"
    target = "ontario_demand_mw"
    data, base, recent, windows = load_window_data()
    output = ROOT / "results/load_windows"
    output.mkdir(exist_ok=True)
    rows = []

    # Compare load windows on validation and the selected inputs on 2025.
    for split in ["Test", "Validation"]:
        configs = {"Weather and heat history": base, "Add latest same hour": recent}
        required = recent.copy()
        if split == "Test":
            configs["Load and calendar only"] = CURRENT_LOAD_CALENDAR
            required.append("same_hour_7d_ago_mw")
        else:
            configs["Seven ordered same hours"] = base + list(windows.filter(like="Same hour"))
            # HE24 is already present as last_completed_day_he24_mw.
            configs["Latest same hour and full day"] = recent + list(windows.filter(like="Last complete day"))[:-1]
            required += list(windows)

        # Keep the hours the same across all options in this split.
        matched = data.dropna(subset=required+[target])
        train = matched[matched.split.eq("Training")]
        valid = matched[matched.split.eq(split)]
        preds = pd.DataFrame(index=valid.index)
        for name, cols in configs.items():
            model = clone(MODELS["Histogram gradient boosting"]).fit(train[cols], train[target])
            preds[name] = model.predict(valid[cols])

        # Include the weekly baseline in the 2025 comparison.
        if split == "Test":
            preds["Previous-week persistence"] = valid.same_hour_7d_ago_mw
            saved = pd.read_csv(folder / "demand_calendar_predictions.csv.gz")
            benchmark = saved[saved.split.eq("Test")].set_index(pd.to_datetime(saved.loc[saved.split.eq("Test"), "target_start_utc"], utc=True))
            pd.testing.assert_series_equal(preds["Previous-week persistence"].sort_index(),
                benchmark.filter(like="Previous-week persistence").iloc[:, 0].sort_index(), check_names=False)
        preds.assign(actual_mw=valid[target]).to_csv(output / f"{split.lower()}_predictions.csv.gz")

        # Summarize hourly error and daily peak error.
        for group, mask in {"All hours": valid.split.eq(split), "Summer": valid.index.tz_convert(EST).month.isin([6,7,8])}.items():
            obs = valid.loc[mask, target]
            dates = valid.loc[mask, "market_date"]
            full_days = dates.value_counts().loc[lambda n: n.eq(24)].index
            for name, values in preds.loc[mask].items():
                err = values - obs
                peaks = (values.groupby(dates).max() - obs.groupby(dates).max()).loc[full_days]
                rows.append(dict(split=split, group=group, model=name, training_hours=0 if name=="Previous-week persistence" else len(train),
                                 hours=len(obs), mae=err.abs().mean(), rmse=(err.pow(2).mean())**.5,
                                 mape_pct=100*(err.abs()/obs).mean(), complete_days=len(peaks), peak_mae=peaks.abs().mean()))
    scores = pd.DataFrame(rows)
    scores.to_csv(output / "metrics.csv", index=False)
    print(scores.round(1).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    compare_load_windows()


if __name__ == "__main__":
    main()
