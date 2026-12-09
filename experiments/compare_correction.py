"""Fit an early load/calendar model, freeze it, then train a second model on its later
residuals. Compare the sum against directly trained boosting on matched weather hours.
"""
from experiments.train import MODELS, ROOT
from experiments.train_weather import read_weather
from forecasting.build_features import CURRENT_LOAD_CALENDAR as inputs
from sklearn.base import clone
import numpy as np
import pandas as pd


def main():
    model = MODELS["Histogram gradient boosting"]
    folder = ROOT / "data/processed"
    data = pd.read_csv(folder / "demand_calendar_features.csv.gz", float_precision="round_trip")
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    early = data[data.market_date.between("2018-01-01", "2020-12-31")].dropna(subset=inputs + ["ontario_demand_mw"])
    base = clone(model).fit(early[inputs], early.ontario_demand_mw)
    weather, _ = read_weather()
    data = data.join(weather, validate="one_to_one").dropna(subset=inputs + ["forecast_temp_c","ontario_demand_mw"])
    train = data[data.split.eq("Training") & data.market_date.ge("2021-03-01")]
    valid = data[data.split.isin(["Validation","Test"])]
    assert early.index.max() + pd.Timedelta(hours=1) < pd.to_datetime(train.issue_time_utc, utc=True).min()
    direct = pd.read_csv(folder / "weather_predictions.csv.gz", float_precision="round_trip")
    direct.index = pd.to_datetime(direct.target_start_utc, utc=True)
    assert direct.index.equals(valid.index)
    np.testing.assert_array_equal(direct.ontario_demand_mw, valid.ontario_demand_mw)
    np.testing.assert_array_equal(direct.forecast_temp_c, valid.forecast_temp_c)
    # A positive residual is the amount to add back to a base forecast that was too low.
    residual = train.ontario_demand_mw - base.predict(train[inputs])
    pred = {"Frozen base": base.predict(valid[inputs])}
    for label, cols in [("No weather", inputs), ("Raw temperature", inputs + ["forecast_temp_c"])]:
        pred[f"Direct | {label}"] = direct[f"Histogram gradient boosting | {label} | prediction MW"]
        correction = clone(model).fit(train[cols], residual)
        pred[f"Frozen + correction | {label}"] = pred["Frozen base"] + correction.predict(valid[cols])
    rows, timing = [], []
    summer = pd.to_datetime(valid.market_date).dt.month.isin([6,7,8])
    peak = train.ontario_demand_mw.quantile(.9)
    for name, forecast in pred.items():
        error = forecast - valid.ontario_demand_mw
        daily = valid.assign(forecast=forecast).groupby("market_date")
        # idxmax breaks ties at the first chronological maximum for both series.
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


if __name__ == "__main__":
    main()
