"""Compare Toronto forecast-temperature representations on matching hours. Write
predictions in MW so later residual and peak analyses can reuse the same fits.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json

from experiments.train import MODELS, ROOT, model_filename, score
from forecasting.build_features import CURRENT_LOAD_CALENDAR
from forecasting.weather import read_temperatures
from sklearn.base import clone
import joblib
import pandas as pd


def read_weather(city="Toronto"):
    temperatures, sources = read_temperatures([city])
    return temperatures[city].rename("forecast_temp_c"), sources[city]


def train_weather(weather, sources, run_name="weather"):
    """Fit the fixed nine-arm weather experiment in its own output namespace."""
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    data = data.loc[data.market_date >= "2021-03-01"].copy()
    data["valid_utc"] = pd.to_datetime(data.target_start_utc, utc=True)
    data = data.join(weather, on="valid_utc", validate="one_to_one")
    nominal_time = data.valid_utc - pd.Timedelta(hours=48)
    margin = (pd.to_datetime(data.issue_time_utc, utc=True) - nominal_time).dt.total_seconds() / 3600
    if not margin.between(13, 36).all():
        raise ValueError("Unexpected weather lead relative to forecast issuance")
    data["heating_deg_c"] = (18 - data.forecast_temp_c).clip(lower=0)
    data["cooling_deg_c"] = (data.forecast_temp_c - 18).clip(lower=0)
    sets = {"No weather": CURRENT_LOAD_CALENDAR,
            "Raw temperature": CURRENT_LOAD_CALENDAR + ["forecast_temp_c"],
            "Heating and cooling": CURRENT_LOAD_CALENDAR + ["heating_deg_c", "cooling_deg_c"]}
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


if __name__ == "__main__":
    train_weather(*read_weather())
