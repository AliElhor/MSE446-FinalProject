"""Compare daily forecasts and summarize hourly forecast accuracy."""
import argparse

from experiments.load import load_window_data
from experiments.weather import CITIES
from forecasting.build_features import HOUR_FEATURES
from forecasting.common import EST, ROOT
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Compare daily forecasts with averages of hourly predictions.
def compare_daily():
    data, _, selected, _ = load_window_data()
    target = "ontario_demand_mw"
    features = [c for c in selected if c not in HOUR_FEATURES]
    rows = data.dropna(subset=features + [target] + list(CITIES))
    if not rows.index.is_unique:
        raise ValueError("Repeated target hour")

    # Build the daily dataset from complete days.
    grouped = rows.groupby("market_date")
    complete = grouped.size().loc[lambda counts: counts.eq(24)].index
    if grouped.issue_time_utc.nunique().ne(1).any():
        raise ValueError("Mixed issue times within a market day")
    daily = grouped[features].mean().loc[complete]
    for city in CITIES:
        daily[city+" minimum C"] = grouped[city].min()
        daily[city+" maximum C"] = grouped[city].max()
    cols = list(daily)
    daily["mean_mw"] = grouped[target].mean()
    daily["energy_mwh"] = grouped[target].sum()
    # Fixed EST gives every market day 24 hours, including clock-change days.
    np.testing.assert_allclose(daily.energy_mwh, 24*daily.mean_mw)
    daily["split"] = grouped.split.first()
    train = daily[daily.split.eq("Training")]
    evaluation = daily[daily.split.isin(["Validation", "Test"])].copy()

    # Fit separate daily forecasts for average demand and total energy.
    for label in ("mean_mw", "energy_mwh"):
        fit = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[cols], train[label])
        evaluation["direct_"+label] = fit.predict(evaluation[cols])
    np.testing.assert_allclose(evaluation.direct_energy_mwh, 24*evaluation.direct_mean_mw)
    path = ROOT / "results/daily"
    path.mkdir(exist_ok=True)
    scores = []

    # Compare daily forecasts with the hourly MLP and weekly baseline.
    for split, sample in evaluation.groupby("split"):
        hourly = pd.read_csv(ROOT / f"results/mlp/{split.lower()}_predictions.csv.gz")
        hourly.index = pd.to_datetime(hourly.target_start_utc, utc=True)
        expected = rows.loc[rows.market_date.isin(sample.index)]
        hourly = hourly.loc[expected.index]
        pd.testing.assert_series_equal(hourly.actual_mw, expected[target], check_names=False)
        agg = hourly.MLP.groupby(expected.market_date).mean()
        evaluation.loc[sample.index,"hourly_mean_mw"] = agg
        baseline = expected.same_hour_7d_ago_mw.groupby(expected.market_date)
        assert baseline.count().eq(24).all()
        for method, forecast in [("Weekly persistence",baseline.mean()),("Aggregate hourly MLP",agg),
                                 ("Direct daily ridge",sample.direct_mean_mw)]:
            err = forecast - sample.mean_mw
            scores.append(dict(split=split, method=method, training_days=len(train) if method=="Direct daily ridge" else None,
                               days=len(err), mean_mae_mw=err.abs().mean(), energy_mae_mwh=(24*err).abs().mean(),
                               daily_mape=(100*err.abs()/sample.mean_mw).mean(),
                               hourly_mae_matched=(hourly.MLP-hourly.actual_mw).abs().mean() if method=="Aggregate hourly MLP" else None,
                               hourly_mape_matched=(100*(hourly.MLP-hourly.actual_mw).abs()/hourly.actual_mw).mean() if method=="Aggregate hourly MLP" else None))
    evaluation["hourly_energy_mwh"] = 24*evaluation.hourly_mean_mw
    evaluation.drop(columns=cols).to_csv(path/"daily_predictions.csv")
    results = pd.DataFrame(scores)
    results.to_csv(path/"metrics.csv",index=False)
    print(results.round(2).to_string(index=False))


# Summarize typical errors and compare against the weekly baseline.
def summarize_accuracy():
    out = ROOT / "results/mlp"
    benchmark = pd.read_csv(ROOT / "data/processed/demand_calendar_predictions.csv.gz",
                            index_col="target_start_utc")
    persistence = "Previous-week persistence | Same hour seven days earlier | prediction MW"
    rows = []
    for split in ("validation", "test"):
        table = pd.read_csv(out / f"{split}_predictions.csv.gz", index_col="target_start_utc")
        baseline = benchmark.loc[table.index]
        pd.testing.assert_series_equal(table.actual_mw, baseline.ontario_demand_mw, check_names=False)
        table["Previous-week persistence"] = baseline[persistence]
        dates = pd.to_datetime(table.index, utc=True).tz_convert(EST)
        for group, sample in [("All hours", table), ("Summer", table[dates.month.isin([6,7,8])])]:
            actual = sample.actual_mw
            for model in ("MLP", "Boosting", "Previous-week persistence"):
                err = sample[model] - actual
                pct = 100 * err.abs() / actual
                rows.append(dict(split=split, group=group, model=model, hours=len(err),
                                 mean_demand_mw=actual.mean(), mae_mw=err.abs().mean(),
                                 median_abs_error_mw=err.abs().median(), p90_abs_error_mw=err.abs().quantile(.9),
                                 mape_pct=pct.mean(), within_5_pct=100*pct.le(5).mean(),
                                 mean_signed_error_mw=err.mean(), under_pct=100*err.lt(0).mean()))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "accuracy_context.csv", index=False)
    print(scores.round(1).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["daily", "accuracy"])
    args = parser.parse_args()
    if args.study == "daily":
        compare_daily()
    else:
        summarize_accuracy()


if __name__ == "__main__":
    main()
