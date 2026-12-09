"""Fit the original demand/calendar estimator grid. All feature sets use a common set of
eligible rows so dropping an input cannot change the evaluation population.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

# Parallelize independent fits, with one numerical worker per fit.
for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[setting] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from forecasting.build_features import FEATURE_SETS
from experiments.prepare_history import HISTORICAL_SPLITS as SPLITS

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=48, max_depth=14, min_samples_leaf=12,
                                           max_features=0.8, n_jobs=1, random_state=446),
    "Histogram gradient boosting": HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=31,
                                                                learning_rate=0.08, early_stopping=False,
                                                                random_state=446),
}


def model_filename(model, features):
    return (model + "__" + features).lower().replace(" + ", "_plus_").replace(" ", "_") + ".joblib"


def fit_run(task):
    from sklearn.base import clone
    model_name, feature_set, train, evaluation = task
    columns = FEATURE_SETS[feature_set]
    model = clone(MODELS[model_name])
    model.fit(train[columns], train.ontario_demand_mw)
    path = ROOT / "models/demand_calendar" / model_filename(model_name, feature_set)
    joblib.dump(model, path, compress=3)
    return model_name, feature_set, model.predict(evaluation[columns])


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    target_path = ROOT / "data/processed/targets.csv"
    data = pd.read_csv(ROOT / "data/processed/demand_calendar_features.csv.gz", float_precision="round_trip")
    columns = sorted(set().union(*FEATURE_SETS.values()))
    eligible = data[columns + ["ontario_demand_mw"]].notna().all(axis=1)
    coverage = {}
    for name, (first, last) in SPLITS.items():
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
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for model, features, pred in pool.map(fit_run, tasks):
            predictions[model, features] = pred
            print(f"Completed {model} | {features}", flush=True)
    peak = float(train.ontario_demand_mw.quantile(0.9))
    metrics = score(evaluation, predictions, peak)
    output = ROOT / "results/demand_calendar"
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    selected = metrics[metrics.subset.eq("All hours") & metrics.split.eq("Validation") &
                       metrics.model.isin(MODELS)].nsmallest(1, "mae_mw").iloc[0]
    manifest = dict(target_sha256=sha256(target_path.read_bytes()).hexdigest(), splits=coverage,
                    availability="Retrospective annual load values, history through midnight before noon issuance",
                    feature_sets=FEATURE_SETS, models={k:v.get_params() for k,v in MODELS.items()},
                    selection_metric="Validation MAE", selected_model=selected.model,
                    selected_features=selected.feature_set, peak_threshold_mw=peak, workers=args.workers)
    (output / "experiment.json").write_text(json.dumps(manifest, indent=2)+"\n")
    processed = ROOT / "data/processed"
    predictions_table = evaluation[["split", "issue_time_utc", "market_date", "hour_ending",
                                    "target_start_utc", "ontario_demand_mw"]].copy()
    for (model, features), values in predictions.items():
        predictions_table[f"{model} | {features} | prediction MW"] = values
    predictions_table.to_csv(processed / "demand_calendar_predictions.csv.gz", index=False)


if __name__ == "__main__":
    main()
