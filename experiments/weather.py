"""Compare Toronto weather, regional weather and residual correction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from experiments.demand import MODELS, model_filename, score
from forecasting.build_features import CURRENT_LOAD_CALENDAR
from forecasting.common import ROOT
from forecasting.weather import read_temperatures
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone


CITIES = {"Toronto": (43.65, -79.38), "Ottawa": (45.42, -75.70), "London": (42.98, -81.25)}


def read_weather(city="Toronto"):
    temperatures, sources = read_temperatures([city])
    return temperatures[city].rename("forecast_temp_c"), sources[city]


def train_weather(weather, sources, run_name="weather"):
    """Fit three models with three weather feature sets and save them under run_name."""
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    data = data.loc[data.market_date >= "2021-03-01"].copy()
    data["valid_utc"] = pd.to_datetime(data.target_start_utc, utc=True)
    data = data.join(weather, on="valid_utc", validate="one_to_one")
    nominal_time = data.valid_utc - pd.Timedelta(hours=48)
    margin = (pd.to_datetime(data.issue_time_utc, utc=True) - nominal_time).dt.total_seconds() / 3600
    if not margin.between(13, 36).all():
        raise ValueError("Unexpected weather lead relative to forecast issuance")

    # Compare raw temperature with heating and cooling inputs.
    data["heating_deg_c"] = (18 - data.forecast_temp_c).clip(lower=0)
    data["cooling_deg_c"] = (data.forecast_temp_c - 18).clip(lower=0)
    sets = {"No weather": CURRENT_LOAD_CALENDAR,
            "Raw temperature": CURRENT_LOAD_CALENDAR + ["forecast_temp_c"],
            "Heating and cooling": CURRENT_LOAD_CALENDAR + ["heating_deg_c", "cooling_deg_c"]}

    # Use matching hours for all weather options.
    eligible = data[CURRENT_LOAD_CALENDAR + ["forecast_temp_c", "ontario_demand_mw"]].notna().all(axis=1)
    coverage = {}
    for split, group in data.groupby("split"):
        coverage[split] = dict(scheduled=len(group), missing_weather=int(group.forecast_temp_c.isna().sum()),
                               eligible=int(eligible.loc[group.index].sum()))
    train = data.loc[eligible & data.split.eq("Training")]
    evaluation = data.loc[eligible & data.split.ne("Training")]
    peak = float(train.ontario_demand_mw.quantile(.9))
    model_dir = ROOT / "models" / run_name
    model_dir.mkdir(exist_ok=True, parents=True)

    def fit(task):
        name, features = task
        estimator = clone(MODELS[name]).fit(train[sets[features]], train.ontario_demand_mw)
        joblib.dump(estimator, model_dir / model_filename(name, features), compress=3)
        return task, estimator.predict(evaluation[sets[features]])

    with ThreadPoolExecutor(max_workers=3) as pool:
        preds = dict(pool.map(fit, [(m, s) for m in MODELS for s in sets]))
    metrics = score(evaluation, preds, peak)

    # Also check the high-demand summer hours.
    summer = pd.to_datetime(evaluation.market_date).dt.month.isin([6, 7, 8])
    peak_rows = []
    for split in ("Validation", "Test"):
        mask = evaluation.split.eq(split) & summer & evaluation.ontario_demand_mw.ge(peak)
        for (name, features), pred in preds.items():
            err = pred[mask] - evaluation.loc[mask, "ontario_demand_mw"]
            peak_rows.append(dict(split=split, model=name, feature_set=features, hours=len(err),
                                  mae_mw=err.abs().mean(), bias_mw=err.mean()))
    output = ROOT / "results" / run_name
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(peak_rows).to_csv(output / "summer_high_demand.csv", index=False)
    hourly = evaluation[["split","issue_time_utc","target_start_utc","forecast_temp_c","ontario_demand_mw"]].copy()
    for (name, features), pred in preds.items():
        hourly[f"{name} | {features} | prediction MW"] = pred
    hourly.to_csv(ROOT / "data/processed" / f"{run_name}_predictions.csv.gz", index=False)

    # Record the missing weather periods alongside the results.
    missing = weather.isna()
    gaps = []
    for _, block in weather[missing].groupby((missing != missing.shift()).cumsum()[missing]):
        gaps.append([str(block.index[0]), str(block.index[-1]), len(block)])
    manifest = dict(utc_gaps_first_last_inclusive=gaps, coverage=coverage, peak_threshold_mw=peak,
                    nominal_margin_hours=[float(margin.min()),float(margin.max())], feature_sets=sets,
                    sources=sources, temperature_range_c=[weather.min(),weather.max()])
    (output / "experiment.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(coverage, gaps)
    print(metrics[metrics.subset.eq("All hours")].pivot_table(index=["model","feature_set"],columns="split",values="mae_mw"))


# Build the temperature inputs for each city comparison.
def regional_inputs(temps):
    data = temps.copy()
    arms = {"Toronto raw": ["Toronto"], "Three raw": list(CITIES)}
    for city in CITIES:
        data[city+" heating"] = (18 - temps[city]).clip(lower=0)
        data[city+" cooling"] = (temps[city] - 18).clip(lower=0)
    arms["Toronto degrees"] = ["Toronto heating","Toronto cooling"]
    arms["Three city degrees"] = [c+" "+term for c in CITIES for term in ("heating","cooling")]
    data["Equal mean"] = temps.mean(axis=1, skipna=False)
    arms["Equal mean"] = ["Equal mean"]
    return data, arms


# Count usable hours and missing weather for each split.
def coverage_by_split(data):
    rows = []
    for split, scheduled in data.groupby("split"):
        eligible = scheduled.dropna(subset=CURRENT_LOAD_CALENDAR + ["ontario_demand_mw"])
        present = eligible[list(CITIES)].notna()
        complete = present.all(axis=1)
        partial = present.any(axis=1) & ~complete
        rows.append(dict(split=split, scheduled=len(scheduled), demand_eligible=len(eligible),
                         **present.sum().to_dict(), all_three=int(complete.sum()),
                         some_missing=int(partial.sum()), all_missing=int((~present.any(axis=1)).sum()),
                         lost_vs_toronto=int((present.Toronto & ~complete).sum())))
    return pd.DataFrame(rows)


def ensemble_predictions(train, valid, preds):
    """Choose nonnegative weights summing to one using 2022 and 2023 predictions."""
    name = "Histogram gradient boosting"

    # Use earlier years to choose the city weights.
    folds = []
    for year in (2022, 2023):
        earlier = train[train.market_date <= f"{year-1}-12-30"]
        later = train[train.market_date.str.startswith(str(year))]
        fold = later[["market_date", "ontario_demand_mw"]].copy()
        for city in CITIES:
            cols = CURRENT_LOAD_CALENDAR + [city]
            model = clone(MODELS[name]).fit(earlier[cols], earlier.ontario_demand_mw)
            fold[city] = model.predict(later[cols])
        folds.append(fold)
    oof = pd.concat(folds)
    grid = np.array([(i, j, 20-i-j) for i in range(21) for j in range(21-i)]) / 20
    def learn(rows):
        errors = rows[list(CITIES)].to_numpy() @ grid.T - rows.ontario_demand_mw.to_numpy()[:, None]
        return grid[np.abs(errors).mean(axis=0).argmin()]
    outputs = np.column_stack([preds[name, city+" raw"] for city in CITIES])
    preds[name, "Mean city predictions"] = outputs.mean(axis=1)
    # These predictions come from models trained only on earlier dates.
    global_weights = learn(oof)
    preds[name, "Learned city prediction weights"] = outputs @ global_weights

    # Repeat the weight selection for each season.
    seasonal = np.empty(len(valid))
    weights = {"Global":global_weights.tolist()}
    for start_month in (12,3,6,9):
        months = [(start_month+i-1)%12+1 for i in range(3)]
        group = pd.to_datetime(oof.market_date).dt.month.isin(months)
        use = pd.to_datetime(valid.market_date).dt.month.isin(months)
        w = learn(oof[group])
        seasonal[use] = outputs[use] @ w
        weights[f"Months {months}"] = w.tolist()
    preds[name, "Seasonal city prediction weights"] = seasonal
    return weights


# Compare individual cities, combined inputs and averaged forecasts.
def compare_cities(audit_only=False):
    frame, metadata = read_temperatures(CITIES)
    temps = {city: frame[city] for city in CITIES}
    sources = [block for city in CITIES for block in metadata[city]]
    features, arms = regional_inputs(pd.DataFrame(temps))
    data = pd.read_csv(ROOT/"data/processed/demand_calendar_features.csv.gz",float_precision="round_trip")
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    data = data.loc[data.market_date.ge("2021-03-01")].join(features,validate="one_to_one")
    output = ROOT / "results/regional_weather"
    output.mkdir(parents=True, exist_ok=True)

    # Check which cities have weather for the same hours.
    presence = pd.DataFrame(temps).notna()
    mismatches = presence.loc[presence.any(axis=1) & ~presence.all(axis=1)]
    mismatches.to_csv(output / "city_hour_mismatches.csv", index_label="valid_utc")
    coverage = coverage_by_split(data)
    coverage.to_csv(output / "coverage.csv", index=False)
    print(f"Archive hours with differing availability: {len(mismatches)} of {len(presence)}")
    print(coverage.to_string(index=False))
    if audit_only:
        return
    margin = pd.to_datetime(data.issue_time_utc,utc=True) - (data.index - pd.Timedelta(hours=48))
    if not margin.between(pd.Timedelta(hours=13),pd.Timedelta(hours=36)).all():
        raise ValueError("Unexpected weather cutoff")

    # Fit the city comparisons using one shared set of hours.
    available = data.dropna(subset=list(CITIES)+CURRENT_LOAD_CALENDAR+["ontario_demand_mw"])
    train = available[available.split.eq("Training")]
    valid = available[available.split.isin(["Validation","Test"])]
    def fit(task):
        name, arm = task
        cols = CURRENT_LOAD_CALENDAR + arms[arm]
        model = clone(MODELS[name]).fit(train[cols],train.ontario_demand_mw)
        return task,model.predict(valid[cols])
    tasks = [(m,a) for m in MODELS for a in arms]

    # Add separate city forecasts for the weighted-average comparison.
    for city in ("Ottawa","London"):
        arms[city+" raw"] = [city]
        tasks.append(("Histogram gradient boosting",city+" raw"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        preds = dict(pool.map(fit,tasks))
    weights = ensemble_predictions(train, valid, preds)
    peak = train.ontario_demand_mw.quantile(.9)
    results = score(valid,preds,peak)
    out = ROOT/"results/regional_weather"
    out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/"metrics.csv",index=False)
    valid[["split","target_start_utc","ontario_demand_mw"]].assign(**{
        f"{m} | {a}":v for (m,a),v in preds.items()}).to_csv(ROOT/"data/processed/regional_predictions.csv.gz",index=False)
    (out/"experiment.json").write_text(json.dumps(dict(cities=CITIES,
        weather_inputs=arms, ensemble_weights=weights, sources=sources, coverage=available.split.value_counts().to_dict(),
        missing_by_city=data[list(CITIES)].isna().sum().to_dict()),indent=2)+"\n")
    print(results.query("subset=='All hours'").pivot(index=["model","feature_set"],columns="split",values="mae_mw").round(1))


# Compare a new demand model with correcting an older model.
def compare_correction():
    model = MODELS["Histogram gradient boosting"]
    folder = ROOT / "data/processed"
    data = pd.read_csv(folder / "demand_calendar_features.csv.gz", float_precision="round_trip")
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    early = data[data.market_date.between("2018-01-01", "2020-12-31")].dropna(subset=CURRENT_LOAD_CALENDAR + ["ontario_demand_mw"])
    base = clone(model).fit(early[CURRENT_LOAD_CALENDAR], early.ontario_demand_mw)
    weather, _ = read_weather()
    data = data.join(weather, validate="one_to_one").dropna(subset=CURRENT_LOAD_CALENDAR + ["forecast_temp_c","ontario_demand_mw"])
    train = data[data.split.eq("Training") & data.market_date.ge("2021-03-01")]
    valid = data[data.split.isin(["Validation","Test"])]
    assert early.index.max() + pd.Timedelta(hours=1) < pd.to_datetime(train.issue_time_utc, utc=True).min()

    # Load the direct model results for comparison.
    direct = pd.read_csv(folder / "weather_predictions.csv.gz", float_precision="round_trip")
    direct.index = pd.to_datetime(direct.target_start_utc, utc=True)
    assert direct.index.equals(valid.index)
    np.testing.assert_array_equal(direct.ontario_demand_mw, valid.ontario_demand_mw)
    np.testing.assert_array_equal(direct.forecast_temp_c, valid.forecast_temp_c)
    # Positive residuals raise forecasts that were too low.
    residual = train.ontario_demand_mw - base.predict(train[CURRENT_LOAD_CALENDAR])
    pred = {"Frozen base": base.predict(valid[CURRENT_LOAD_CALENDAR])}
    for label, cols in [("No weather", CURRENT_LOAD_CALENDAR), ("Raw temperature", CURRENT_LOAD_CALENDAR + ["forecast_temp_c"])]:
        pred[f"Direct | {label}"] = direct[f"Histogram gradient boosting | {label} | prediction MW"]
        correction = clone(model).fit(train[cols], residual)
        pred[f"Frozen + correction | {label}"] = pred["Frozen base"] + correction.predict(valid[cols])

    # Compare demand errors and the timing of daily peaks.
    rows, timing = [], []
    summer = pd.to_datetime(valid.market_date).dt.month.isin([6,7,8])
    peak = train.ontario_demand_mw.quantile(.9)
    for name, forecast in pred.items():
        error = forecast - valid.ontario_demand_mw
        daily = valid.assign(forecast=forecast).groupby("market_date")
        # For tied peaks, idxmax picks the first hour.
        actual_hour = daily.ontario_demand_mw.idxmax()
        forecast_hour = daily.forecast.idxmax()
        hour_error = (forecast_hour-actual_hour).dt.total_seconds().abs()/3600
        daily_temp = daily.forecast_temp_c.max()
        for split in ("Validation","Test"):
            use = valid.split.eq(split)
            for label, mask in [("All",use), ("Summer", use & summer),
                                ("High-demand summer",use & summer & valid.ontario_demand_mw.ge(peak))]:
                e = error[mask]
                rows.append(dict(model=name,split=split,subset=label,hours=len(e),mae_mw=e.abs().mean(),
                                 bias_mw=e.mean(),rmse_mw=np.sqrt((e**2).mean())))
            for label, band in [("Hot (max >= 25 C)", daily_temp >= 25),
                                ("Mild (max 10 to <25 C)", daily_temp.between(10,25,inclusive="left"))]:
                e = hour_error[(daily.size()==24) & daily.split.first().eq(split) & band]
                timing.append(dict(model=name,split=split,band=label,complete_days=len(e),
                                   mean_absolute_peak_hour_error=e.mean()))
    output = ROOT / "results/correction"
    output.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(output/"metrics.csv",index=False)
    pd.DataFrame(timing).to_csv(output/"peak_timing.csv",index=False)
    predictions = valid[["split","issue_time_utc","target_start_utc","ontario_demand_mw"]].assign(**pred)
    predictions.to_csv(folder/"correction_predictions.csv.gz",index=False)
    print(len(early), len(train), peak)
    print(pd.DataFrame(rows).pivot(index="model",columns=["split","subset"],values="mae_mw").round().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["toronto", "regional", "coverage", "correction"])
    args = parser.parse_args()
    if args.study == "toronto":
        train_weather(*read_weather())
    elif args.study == "correction":
        compare_correction()
    else:
        compare_cities(audit_only=args.study == "coverage")


if __name__ == "__main__":
    main()
