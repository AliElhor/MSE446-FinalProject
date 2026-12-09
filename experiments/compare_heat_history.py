"""Refit the regional reference on hours with complete weather history. This keeps the
extra missing hours near archive gaps from changing the comparison.
"""
import argparse

from sklearn.base import clone
import pandas as pd

from experiments.audit_peaks import EST, OUT, temperatures
from forecasting.build_features import CURRENT_LOAD_CALENDAR
from experiments.compare_cities import regional_inputs
from experiments.train import MODELS, ROOT


from forecasting.weather import history_features
from forecasting.build_features import last_complete_day_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recent-demand", action="store_true",
                        help="Test adding the same hour from the last complete market day")
    args = parser.parse_args()
    temps = temperatures()
    weather, arms = regional_inputs(temps)
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    data = data[data.split.isin(["Training", "Validation"]) & data.market_date.ge("2021-03-01")].copy()
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    history = history_features(temps, pd.to_datetime(data.issue_time_utc, utc=True))
    base = CURRENT_LOAD_CALENDAR + arms["Three city degrees"]
    target = "ontario_demand_mw"
    matched = data.join(weather).join(history).dropna(subset=base + list(history) + [target])
    recent = "Last complete day same hour MW"
    if args.recent_demand:
        targets = pd.read_csv(ROOT / "data/processed/targets.csv", usecols=["target_start_utc", target])
        targets.index = pd.to_datetime(targets.target_start_utc, utc=True)
        issue = pd.to_datetime(matched.issue_time_utc, utc=True)
        matched[recent] = last_complete_day_load(targets[target], issue)
        matched = matched.dropna(subset=[recent])
    train = matched[matched.split.eq("Training")]
    valid = matched[matched.split.eq("Validation")]
    daily = pd.read_csv(OUT / "daily.csv").query("model == 'Three city degrees'")
    groups = {"All validation": valid.split.eq("Validation"),
              "Summer": valid.market_date.isin(daily.date),
              "Hottest": valid.market_date.isin(daily.loc[daily.hot, "date"]),
              "Sustained heat": valid.market_date.isin(daily.loc[daily.sustained, "date"])}
    rows = []
    configurations = {
        "Regional reference": base,
        "Add overnight minimum only": base + [city + " overnight minimum" for city in temps],
        "Add preceding cooling only": base + [city + " preceding cooling" for city in temps],
        "Add heat history": base + list(history),
    }
    if args.recent_demand:
        selected = base + list(history)
        configurations = {"Selected weather model": selected, "Add last complete day same hour": selected + [recent]}
    for arm, cols in configurations.items():
        model = clone(MODELS["Histogram gradient boosting"]).fit(train[cols], train[target])
        pred = pd.Series(model.predict(valid[cols]), index=valid.index)
        for label, mask in groups.items():
            err = (pred - valid[target])[mask]
            curves = pd.DataFrame({"prediction": pred[mask], "actual": valid.loc[mask, target]})
            days = curves.groupby(valid.loc[mask, "market_date"])
            maxima = days.max().loc[days.size().eq(24)]
            peak_error = maxima.prediction - maxima.actual
            rows.append(dict(complete_days=len(maxima), peak_bias=peak_error.mean(),
                             peak_mae=peak_error.abs().mean(), model=arm, group=label, training_hours=len(train), hours=len(err),
                             mae=err.abs().mean(), bias=err.mean()))
    results = pd.DataFrame(rows)
    results.to_csv(OUT / ("recent_demand.csv" if args.recent_demand else "heat_history.csv"), index=False)
    print(results.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
