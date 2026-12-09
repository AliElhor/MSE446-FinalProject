"""Compare the timing and magnitude of daily peaks on complete summer days. The hottest-
day subset uses forecast temperatures, and ties in peak demand take the first hour.
"""
from datetime import timedelta, timezone

from experiments.compare_cities import CITIES
from experiments.train import ROOT
from forecasting.weather import read_temperatures
import pandas as pd

EST = timezone(timedelta(hours=-5))
OUT = ROOT / "results/summer_peaks"
MODELS = ["Toronto raw", "Three city degrees"]


def temperatures():
    return read_temperatures(CITIES)[0]


def main():
    temps = temperatures().mean(axis=1, skipna=False).tz_convert(EST)
    days = temps.resample("D")
    means = days.mean().where(days.count().eq(24))
    summer = means.loc["2024-06-01":"2024-08-31"]
    threshold = summer.quantile(.9)
    data = pd.read_csv(ROOT / "data/processed/regional_predictions.csv.gz")
    data = data[data.split.eq("Validation")].copy()
    data.index = pd.to_datetime(data.target_start_utc, utc=True).dt.tz_convert(EST)
    data = data.loc["2024-06-01":"2024-08-31"].sort_index()
    data = data.rename(columns={f"Histogram gradient boosting | {m}": m for m in MODELS})
    observed = "ontario_demand_mw"
    rows = []
    for date, g in data.groupby(data.index.normalize()):
        if not g.index.equals(pd.date_range(date, periods=24, freq="h")) or g[[observed]+MODELS].isna().any().any():
            continue
        for model in MODELS:
            error = g[model] - g[observed]
            timing = g[model].idxmax().hour - g[observed].idxmax().hour
            hot = summer[date] >= threshold
            rows.append(dict(date=date.date(), model=model, hot=hot,
                             sustained=hot and means.shift()[date] >= threshold,
                             forecast_mean_c=summer[date], prior_day_mean_c=means.shift()[date],
                             mae=error.abs().mean(), bias=error.mean(),
                             peak_bias=g[model].max()-g[observed].max(),
                             peak_timing_hours=timing, hours_under=(error < 0).sum()))
    daily = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    summary = []
    for label, group in [("All summer", daily), ("Hottest", daily[daily.hot]),
                         ("Sustained heat", daily[daily.sustained])]:
        for model, g in group.groupby("model"):
            summary.append(dict(group=label, model=model, days=len(g), hourly_mae=g.mae.mean(),
                                mean_bias=g.bias.mean(), mean_peak_bias=g.peak_bias.mean(),
                                mean_abs_peak_error=g.peak_bias.abs().mean(),
                                mean_timing=g.peak_timing_hours.mean(),
                                mean_abs_timing=g.peak_timing_hours.abs().mean(),
                                mean_hours_under=g.hours_under.mean()))
    report = pd.DataFrame(summary)
    report.to_csv(OUT / "summary.csv", index=False)
    print(report.round(2).to_string(index=False), "\nHot threshold °C", threshold)
    regional = daily[daily.model.eq(MODELS[1])]
    examples = []
    for q in (.5, .9):
        distance = (regional.mae - regional.mae.quantile(q)).abs()
        # Select earlier date when distances tie to floating-point precision.
        row = regional.loc[distance.round(8).idxmin()]
        day = data.loc[str(row.date), [observed]+MODELS].copy()
        day["market_hour_ending"] = day.index.hour + 1
        examples.append(day.assign(percentile=q, date=row.date, daily_mae=row.mae))
    pd.concat(examples).to_csv(OUT / "example_curves.csv", index=False)


if __name__ == "__main__":
    main()
