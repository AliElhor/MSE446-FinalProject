"""Compare regional forecast inputs on the same hours. The equal-temperature arm averages
weather before fitting; the ensemble arms combine demand predictions after fitting.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json

from experiments.train import MODELS, ROOT, score
from forecasting.build_features import CURRENT_LOAD_CALENDAR
from forecasting.weather import read_temperatures
from sklearn.base import clone
import pandas as pd
import numpy as np

CITIES = {"Toronto": (43.65, -79.38), "Ottawa": (45.42, -75.70), "London": (42.98, -81.25)}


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
    """Learn convex output weights on forward 2022 and 2023 predictions only."""
    name = "Histogram gradient boosting"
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
    # Each training prediction used for weighting came from a fit on earlier dates.
    global_weights = learn(oof)
    preds[name, "Learned city prediction weights"] = outputs @ global_weights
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Compare hourly coverage, then exit")
    args = parser.parse_args()
    frame, metadata = read_temperatures(CITIES)
    temps = {city: frame[city] for city in CITIES}
    sources = [block for city in CITIES for block in metadata[city]]
    features, arms = regional_inputs(pd.DataFrame(temps))
    data = pd.read_csv(ROOT/"data/processed/demand_calendar_features.csv.gz",float_precision="round_trip")
    data.index = pd.to_datetime(data.target_start_utc, utc=True)
    data = data.loc[data.market_date.ge("2021-03-01")].join(features,validate="one_to_one")
    output = ROOT / "results/regional_weather"
    output.mkdir(parents=True, exist_ok=True)
    presence = pd.DataFrame(temps).notna()
    mismatches = presence.loc[presence.any(axis=1) & ~presence.all(axis=1)]
    mismatches.to_csv(output / "city_hour_mismatches.csv", index_label="valid_utc")
    coverage = coverage_by_split(data)
    coverage.to_csv(output / "coverage.csv", index=False)
    print(f"Archive hours with differing availability: {len(mismatches)} of {len(presence)}")
    print(coverage.to_string(index=False))
    if args.audit_only:
        return
    margin = pd.to_datetime(data.issue_time_utc,utc=True) - (data.index - pd.Timedelta(hours=48))
    if not margin.between(pd.Timedelta(hours=13),pd.Timedelta(hours=36)).all():
        raise ValueError("Unexpected weather cutoff")
    available = data.dropna(subset=list(CITIES)+CURRENT_LOAD_CALENDAR+["ontario_demand_mw"])
    train = available[available.split.eq("Training")]
    valid = available[available.split.isin(["Validation","Test"])]
    def fit(task):
        name, arm = task
        cols = CURRENT_LOAD_CALENDAR + arms[arm]
        model = clone(MODELS[name]).fit(train[cols],train.ontario_demand_mw)
        return task,model.predict(valid[cols])
    tasks = [(m,a) for m in MODELS for a in arms]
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


if __name__ == "__main__":
    main()
