"""Compare demand/calendar models, feature groups and training losses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os

# Run independent fits in parallel, with one numerical thread per fit.
for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[setting] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from forecasting.build_features import (CALENDAR, CURRENT_LOAD_CALENDAR, FEATURE_SETS,
                                        HOUR_FEATURES, MONTH, RECENT, WEEK, build_features)
from forecasting.build_targets import main as write_targets
from forecasting.common import ROOT, SPLITS

HISTORICAL_SPLITS = dict(SPLITS, Training=("2018-01-01", "2023-12-30"))


MODELS = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=48, max_depth=14, min_samples_leaf=12,
                                           max_features=0.8, n_jobs=1, random_state=446),
    "Histogram gradient boosting": HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=31,
                                                                learning_rate=0.08, early_stopping=False,
                                                                random_state=446),
}


GROUPS = {
    "Target hour": HOUR_FEATURES,
    "Weekday and weekend": CALENDAR[:2] + ["is_weekend"],
    "Annual cycle": ["year_sin", "year_cos"],
    "Ontario holiday": ["is_ontario_holiday"],
    "Latest completed day HE24": RECENT,
    "Exact weekly lag": WEEK[:1],
    "7-day same-hour summaries": WEEK[1:],
    "28-day same-hour summaries": MONTH,
}


# Prepare the demand and calendar inputs for the comparisons.
def prepare_history():
    write_targets()
    folder = ROOT / "data/processed"
    table = build_features(pd.read_csv(folder / "targets.csv"))
    for name, (start, end) in HISTORICAL_SPLITS.items():
        table.loc[table.market_date.between(start, end), "split"] = name
    table.loc[table.split.notna()].to_csv(folder/"demand_calendar_features.csv.gz", index=False)


def model_filename(model, features):
    return (model + "__" + features).lower().replace(" + ", "_plus_").replace(" ", "_") + ".joblib"


# Fit one model, save it and return its predictions.
def fit_run(task):
    from sklearn.base import clone
    model_name, feature_set, train, evaluation = task
    columns = FEATURE_SETS[feature_set]
    model = clone(MODELS[model_name])
    model.fit(train[columns], train.ontario_demand_mw)
    path = ROOT / "models/demand_calendar" / model_filename(model_name, feature_set)
    joblib.dump(model, path, compress=3)
    return model_name, feature_set, model.predict(evaluation[columns])


# Score each model by season and demand level.
def score(evaluation, predictions, peak):
    actual = evaluation.ontario_demand_mw
    season = ((pd.to_datetime(evaluation.market_date).dt.month % 12) // 3)
    rows = []
    for split in ("Validation", "Test"):
        slices = {"All hours": evaluation.split.eq(split), "High demand": evaluation.split.eq(split) & (actual >= peak)}
        for i, name in enumerate(("Winter", "Spring", "Summer", "Autumn")):
            slices[name] = evaluation.split.eq(split) & (season == i)
        for subset, mask in slices.items():
            obs = actual[mask].to_numpy()
            for (model, features), pred in predictions.items():
                err = pred[mask] - obs
                rows.append(dict(split=split, subset=subset, model=model, feature_set=features, hours=len(obs),
                                 mae_mw=np.abs(err).mean(), rmse_mw=np.sqrt(np.mean(err**2)),
                                 mape_pct=np.mean(np.abs(err)/obs)*100))
    return pd.DataFrame(rows)


# Run the initial model comparison and save the results.
def train_models(workers=3):
    target_path = ROOT / "data/processed/targets.csv"
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")

    # Use the same complete rows for every model and feature set.
    columns = sorted(set().union(*FEATURE_SETS.values()))
    eligible = data[columns + ["ontario_demand_mw"]].notna().all(axis=1)
    coverage = {}
    for name, (first, last) in HISTORICAL_SPLITS.items():
        selected = data.market_date.between(first, last)
        coverage[name] = dict(first=first, last=last, scheduled=int(selected.sum()),
                              missing_actual=int(data.loc[selected, "ontario_demand_mw"].isna().sum()),
                              missing_input=int((selected & data[columns].isna().any(axis=1)).sum()),
                              eligible=int((selected & eligible).sum()))
    train = data.loc[eligible & data.split.eq("Training")]
    evaluation = data.loc[eligible & data.split.isin(["Validation", "Test"])]
    tasks = [(m, f, train, evaluation) for m in MODELS for f in FEATURE_SETS]
    predictions = {("Previous-week persistence", "Same hour seven days earlier"):
                   evaluation.same_hour_7d_ago_mw.to_numpy()}
    (ROOT / "models/demand_calendar").mkdir(parents=True, exist_ok=True)

    # Fit each combination and collect its predictions.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for model, features, pred in pool.map(fit_run, tasks):
            predictions[model, features] = pred
            print(f"Completed {model} | {features}", flush=True)
    peak = float(train.ontario_demand_mw.quantile(0.9))
    metrics = score(evaluation, predictions, peak)
    output = ROOT / "results/demand_calendar"
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)

    # Pick the best model using validation MAE.
    selected = metrics[metrics.subset.eq("All hours") & metrics.split.eq("Validation") &
                       metrics.model.isin(MODELS)].nsmallest(1, "mae_mw").iloc[0]
    manifest = dict(target_sha256=sha256(target_path.read_bytes()).hexdigest(), splits=coverage,
                    availability="Retrospective annual load values, history through midnight before noon issuance",
                    feature_sets=FEATURE_SETS, models={k:v.get_params() for k,v in MODELS.items()},
                    selection_metric="Validation MAE", selected_model=selected.model,
                    selected_features=selected.feature_set, peak_threshold_mw=peak, workers=workers)
    (output / "experiment.json").write_text(json.dumps(manifest, indent=2)+"\n")

    # Keep hourly predictions for the later comparisons.
    processed = ROOT / "data/processed"
    predictions_table = evaluation[["split", "issue_time_utc", "market_date", "hour_ending",
                                    "target_start_utc", "ontario_demand_mw"]].copy()
    for (model, features), values in predictions.items():
        predictions_table[f"{model} | {features} | prediction MW"] = values
    predictions_table.to_csv(processed / "demand_calendar_predictions.csv.gz", index=False)


def feature_comparisons(full):
    """Yield the full set, each group alone, and each group removed."""
    yield "Full", "All groups", full
    for group, inputs in GROUPS.items():
        yield "Only", group, inputs
        yield "Omit", group, [column for column in full if column not in inputs]


# Check how each feature group affects validation error.
def compare_groups():
    path = ROOT / "data/processed/demand_calendar_features.csv.gz"
    data = pd.read_csv(path, float_precision="round_trip")
    # Column order affects seeded forests, so keep the original order.
    full = FEATURE_SETS["Load history + calendar"]
    assert sorted(sum(GROUPS.values(), [])) == sorted(full)
    data = data.loc[data.split.isin(["Training", "Validation"])].dropna(subset=full + ["ontario_demand_mw"])
    train = data.loc[data.split.eq("Training")]
    valid = data.loc[data.split.eq("Validation")]
    configs = list(feature_comparisons(full))

    def fit(task):
        model_name, (design, group, columns) = task
        model = clone(MODELS[model_name])
        model.fit(train[columns], train.ontario_demand_mw)
        error = model.predict(valid[columns]) - valid.ontario_demand_mw
        return dict(model=model_name, design=design, group=group, inputs="|".join(columns),
                    training_hours=len(train), validation_hours=len(valid), validation_mae_mw=error.abs().mean(),
                    validation_rmse_mw=np.sqrt(np.mean(error**2)))

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pd.DataFrame(pool.map(fit, ((m, c) for m in MODELS for c in configs)))

    # Compare each result with the model using all feature groups.
    full_mae = results.loc[results.design.eq("Full")].set_index("model").validation_mae_mw
    results["mae_minus_full_mw"] = results.validation_mae_mw - results.model.map(full_mae)
    results.to_csv(ROOT / "results/demand_calendar/validation_ablation.csv", index=False)


# Compare different ways of representing weekdays.
def compare_weekdays():
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    data = data.loc[data.split.isin(["Training", "Validation"])].dropna(
        subset=CURRENT_LOAD_CALENDAR + ["ontario_demand_mw"]).copy()
    weekday = pd.to_datetime(data.market_date).dt.weekday
    indicators = []
    # Monday is the reference category for a linear model with an intercept.
    for number, day in enumerate(("Tue", "Wed", "Thu", "Fri", "Sat", "Sun"), start=1):
        column = "weekday_" + day
        data[column] = weekday.eq(number)
        indicators.append(column)
    neutral = [c for c in CURRENT_LOAD_CALENDAR if c not in ("weekday_sin", "weekday_cos", "is_weekend")]

    # Keep the other inputs fixed while changing the weekday encoding.
    configurations = {
        "Cyclic with weekend": CURRENT_LOAD_CALENDAR,
        "Cyclic alone": [c for c in CURRENT_LOAD_CALENDAR if c != "is_weekend"],
        "One-hot": neutral + indicators,
        "One-hot with weekend": neutral + indicators + ["is_weekend"],
    }
    train = data[data.split.eq("Training")]
    valid = data[data.split.eq("Validation")]

    def evaluate(task):
        model, encoding = task
        cols = configurations[encoding]
        fit = clone(MODELS[model]).fit(train[cols], train.ontario_demand_mw)
        err = fit.predict(valid[cols]) - valid.ontario_demand_mw
        return dict(model=model, weekday_encoding=encoding, validation_mae_mw=err.abs().mean(),
                    training_hours=len(train), validation_hours=len(valid), inputs="|".join(cols))

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(evaluate, [(m, e) for m in MODELS for e in configurations]))
    pd.DataFrame(rows).to_csv(ROOT / "results/demand_calendar/validation_weekdays.csv", index=False)


# Compare training losses, including their effect on peak demand.
def compare_losses():
    df = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    cols = FEATURE_SETS["Load history + calendar"]
    train = df[df.split.eq("Training")].dropna(subset=cols + ["ontario_demand_mw"])
    valid = df[df.split.eq("Validation")].dropna(subset=cols + ["ontario_demand_mw"])
    # Define a peak from training demand, then use the same MW threshold in validation.
    threshold = train.ontario_demand_mw.quantile(0.90)
    peak_weight = np.where(train.ontario_demand_mw >= threshold, 3., 1.)
    rows = []
    for name in ["Linear regression", "Histogram gradient boosting"]:
        options = [("Squared error", {}, None), ("Squared error, high demand weighted 3x", {}, peak_weight)]
        if name == "Histogram gradient boosting":
            options.append(("Quantile 0.80", dict(loss="quantile", quantile=0.8), None))
        for label, params, weights in options:
            model = clone(MODELS[name]).set_params(**params)
            model.fit(train[cols], train.ontario_demand_mw, sample_weight=weights)
            error = model.predict(valid[cols]) - valid.ontario_demand_mw
            high = valid.ontario_demand_mw >= threshold
            summer = pd.to_datetime(valid.market_date).dt.month.isin([6, 7, 8])
            for subset, errors in [("All hours", error), ("High demand", error[high]),
                                   ("Summer", error[summer]), ("High-demand summer", error[high & summer])]:
                rows.append(dict(model=name, objective=label, validation_subset=subset, hours=len(errors),
                                 mae_mw=errors.abs().mean(), rmse_mw=np.sqrt(np.mean(errors**2)),
                                 bias_mw=errors.mean(), fraction_underforecast=(errors < 0).mean()))
    pd.DataFrame(rows).to_csv(ROOT / "results/demand_calendar/validation_losses.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["prepare", "train", "ablation", "weekdays", "losses", "all"])
    parser.add_argument("--workers", type=int, default=3, help="Parallel fits in the initial model comparison")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    studies = {"prepare": prepare_history, "train": lambda: train_models(args.workers),
               "ablation": compare_groups, "weekdays": compare_weekdays, "losses": compare_losses}
    if args.study == "all":
        for run in studies.values():
            run()
    else:
        studies[args.study]()


if __name__ == "__main__":
    main()
