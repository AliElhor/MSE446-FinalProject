"""Analyze summer peaks and compare weather-history features."""
import argparse

from experiments.demand import MODELS
from experiments.weather import CITIES, regional_inputs
from forecasting.build_features import CURRENT_LOAD_CALENDAR, last_complete_day_load
from forecasting.common import EST, ROOT
from forecasting.weather import history_features, read_temperatures
import pandas as pd
from sklearn.base import clone

OUT = ROOT / "results/summer_peaks"
PEAK_MODELS = ["Toronto raw", "Three city degrees"]


def temperatures():
    return read_temperatures(CITIES)[0]


# Check summer peak errors and pick example days to plot.
def audit_peaks():
    temps = temperatures().mean(axis=1, skipna=False).tz_convert(EST)
    days = temps.resample("D")
    means = days.mean().where(days.count().eq(24))
    summer = means.loc["2024-06-01":"2024-08-31"]

    # Use average forecast temperature to identify the hottest days.
    threshold = summer.quantile(.9)
    data = pd.read_csv(ROOT / "data/processed/regional_predictions.csv.gz")
    data = data[data.split.eq("Validation")].copy()
    data.index = pd.to_datetime(data.target_start_utc, utc=True).dt.tz_convert(EST)
    data = data.loc["2024-06-01":"2024-08-31"].sort_index()
    data = data.rename(columns={f"Histogram gradient boosting | {m}": m for m in PEAK_MODELS})
    observed = "ontario_demand_mw"
    rows = []
    for date, g in data.groupby(data.index.normalize()):
        if not g.index.equals(pd.date_range(date, periods=24, freq="h")) or g[[observed]+PEAK_MODELS].isna().any().any():
            continue
        for model in PEAK_MODELS:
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

    # Summarize all summer days, hot days and consecutive hot days.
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

    # Pick a typical-error day and a higher-error day for the plots.
    regional = daily[daily.model.eq(PEAK_MODELS[1])]
    examples = []
    for q in (.5, .9):
        distance = (regional.mae - regional.mae.quantile(q)).abs()
        # Pick the earlier date if the rounded distances tie.
        row = regional.loc[distance.round(8).idxmin()]
        day = data.loc[str(row.date), [observed]+PEAK_MODELS].copy()
        day["market_hour_ending"] = day.index.hour + 1
        examples.append(day.assign(percentile=q, date=row.date, daily_mae=row.mae))
    pd.concat(examples).to_csv(OUT / "example_curves.csv", index=False)


# Test heat-history inputs and the latest same-hour demand.
def compare_heat_history(recent_demand=False):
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
    if recent_demand:
        targets = pd.read_csv(ROOT / "data/processed/targets.csv", usecols=["target_start_utc", target])
        targets.index = pd.to_datetime(targets.target_start_utc, utc=True)
        issue = pd.to_datetime(matched.issue_time_utc, utc=True)
        matched[recent] = last_complete_day_load(targets[target], issue)
        matched = matched.dropna(subset=[recent])
    train = matched[matched.split.eq("Training")]
    valid = matched[matched.split.eq("Validation")]

    # Reuse the day groups from the summer peak comparison.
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
    if recent_demand:
        selected = base + list(history)
        configurations = {"Selected weather model": selected, "Add last complete day same hour": selected + [recent]}

    # Fit each option and compare hourly and daily peak errors.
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
    results.to_csv(OUT / ("recent_demand.csv" if recent_demand else "heat_history.csv"), index=False)
    print(results.round(1).to_string(index=False))


# Plot observed and predicted demand for the two example days.
def plot_peaks():
    import csv
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    folder = Path(__file__).resolve().parents[1] / "results/summer_peaks"
    with (folder / "example_curves.csv").open() as stream:
        records = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, percentile in zip(axes, ("0.5", "0.9")):
        day = [r for r in records if r["percentile"] == percentile]
        for col, label, color, style in [
            ("ontario_demand_mw", "Observed demand", "#222222", "-"),
            ("Toronto raw", "Toronto only", "#aa641b", "--"),
            ("Three city degrees", "Three cities", "#16778a", "-"),
        ]:
            ax.plot([int(r["market_hour_ending"]) for r in day], [float(r[col]) for r in day],
                    style, color=color, label=label, linewidth=2)
        ax.set_title(f"{day[0]['date']}   ·   P{int(float(percentile)*100)} day\n"
                     f"Three-city hourly MAE {float(day[0]['daily_mae']):,.0f} MW", fontsize=11)
        ax.set_xlabel("Market hour ending (fixed EST)")
        ax.set_xticks([1, 6, 12, 18, 24])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Ontario demand (MW)")
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(folder / "example_curves.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["peaks", "features", "recent", "plot"])
    args = parser.parse_args()
    if args.study == "peaks":
        audit_peaks()
    elif args.study == "plot":
        plot_peaks()
    else:
        compare_heat_history(recent_demand=args.study == "recent")


if __name__ == "__main__":
    main()
