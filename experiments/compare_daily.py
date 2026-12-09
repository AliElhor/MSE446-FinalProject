"""Reduce complete fixed-EST market days to one training row each. Compare direct daily
regression with aggregation of the saved three-city hourly predictions.
"""
from experiments.train import ROOT
from experiments.compare_load_windows import load_window_data
from experiments.compare_cities import CITIES
from forecasting.build_features import HOUR_FEATURES
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np


def main():
    data, _, selected, _ = load_window_data()
    target = "ontario_demand_mw"
    features = [c for c in selected if c not in HOUR_FEATURES]
    rows = data.dropna(subset=features + [target] + list(CITIES))
    if not rows.index.is_unique:
        raise ValueError("Repeated target hour")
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
    # One market day always contains 24 one-hour intervals, even across civil DST.
    np.testing.assert_allclose(daily.energy_mwh, 24*daily.mean_mw)
    daily["split"] = grouped.split.first()
    train = daily[daily.split.eq("Training")]
    evaluation = daily[daily.split.isin(["Validation", "Test"])].copy()
    for label in ("mean_mw", "energy_mwh"):
        fit = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[cols], train[label])
        evaluation["direct_"+label] = fit.predict(evaluation[cols])
    np.testing.assert_allclose(evaluation.direct_energy_mwh, 24*evaluation.direct_mean_mw)
    path = ROOT / "results/daily"
    path.mkdir(exist_ok=True)
    scores = []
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


if __name__ == "__main__":
    main()
