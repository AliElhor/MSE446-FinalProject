"""Compare neural-network size, training duration and forecast cities."""
import argparse
import json
from types import SimpleNamespace

from experiments.load import load_window_data
from forecasting.common import ROOT, TARGET
from forecasting.prepare import CITIES, WEATHER, feature_table
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


# Train the network and optionally track error after each epoch.
def fit_epochs(train, evaluation, columns, epochs, select=False, layers=(64, 32), trace=None, seed=446):
    inputs = StandardScaler().fit(train[columns])
    outcome = StandardScaler().fit(train[[TARGET]])
    x = inputs.transform(train[columns])
    y = outcome.transform(train[[TARGET]]).ravel()
    eval_x = inputs.transform(evaluation[columns])
    model = MLPRegressor(hidden_layer_sizes=layers, batch_size=128,
                         random_state=np.random.RandomState(seed))
    # Reuse the training scalers when scoring each epoch on the holdout.
    losses = []
    for epoch in range(1, epochs + 1):
        model.partial_fit(x, y)
        if select:
            prediction = outcome.inverse_transform(model.predict(eval_x)[:, None]).ravel()
            losses.append(np.abs(prediction - evaluation[TARGET]).mean())
            if trace is not None:
                fitted = outcome.inverse_transform(model.predict(x)[:, None]).ravel()
                trace.append(dict(epoch=epoch, training_mae=np.abs(fitted - train[TARGET]).mean(),
                                  holdout_mae=losses[-1]))
            elif epoch - (np.argmin(losses) + 1) >= 12:
                break
    prediction = outcome.inverse_transform(model.predict(eval_x)[:, None]).ravel()
    return prediction, losses


# Choose the training duration and compare the MLP with boosting.
def compare_mlp(architecture="64x32", follow_up=False, epoch_audit=False):
    layers = tuple(map(int, architecture.split("x")))
    out = ROOT / "results/mlp"
    if architecture != "64x32":
        out = out / architecture
    data, _, columns, _ = load_window_data()
    matched = data.dropna(subset=columns + [TARGET])
    train = matched[matched.split.eq("Training")]
    valid = matched[matched.split.eq("Validation")]
    split = "Validation"

    # Reuse the selected settings when checking the follow-up year.
    if follow_up:
        record = json.loads((out / "training.json").read_text())
        if columns != record["features"] or len(train) != record["final_training_hours"]:
            raise ValueError("Features or training row count changed since validation")
        epochs = record["selected_epochs"]
        evaluation = matched[matched.split.isin(["Validation", "Test"])]
        values, _ = fit_epochs(train, evaluation, columns, epochs, layers=layers)
        fitted = pd.Series(values, index=evaluation.index)
        saved = pd.read_csv(out / "validation_predictions.csv.gz")
        saved.index = pd.to_datetime(saved.target_start_utc, utc=True)
        pd.testing.assert_index_equal(saved.index, valid.index)
        np.testing.assert_allclose(fitted.loc[valid.index], saved.MLP, rtol=0, atol=1e-6)
        split = "Test"
        valid = evaluation[evaluation.split.eq(split)]
        mlp = fitted.loc[valid.index]
    else:
        # Use part of 2023 to choose the number of training epochs.
        inner = train[train.market_date.lt("2023-06-30")]
        stopping = train[train.market_date.ge("2023-07-01")]
        if epoch_audit:
            trace = []
            fit_epochs(inner, stopping, columns, 50, select=True, layers=layers, trace=trace)
            curve = pd.DataFrame(trace)
            out.mkdir(exist_ok=True, parents=True)
            curve.to_csv(out / "epoch_audit.csv", index=False)
            print(curve.loc[[curve.holdout_mae.idxmin(), len(curve)-1]])
            return
        _, losses = fit_epochs(inner, stopping, columns, 150, select=True, layers=layers)
        epochs = int(np.argmin(losses)) + 1
        mlp, _ = fit_epochs(train, valid, columns, epochs, layers=layers)

    # Compare both models on the same saved target hours.
    reference = pd.read_csv(ROOT / f"results/load_windows/{split.lower()}_predictions.csv.gz")
    reference.index = pd.to_datetime(reference.target_start_utc, utc=True)
    pd.testing.assert_series_equal(reference.actual_mw, valid[TARGET], check_names=False)
    predictions = pd.DataFrame({"Boosting": reference["Add latest same hour"], "MLP": mlp}, index=valid.index)
    out.mkdir(exist_ok=True, parents=True)
    predictions.assign(actual_mw=valid[TARGET]).to_csv(out / f"{split.lower()}_predictions.csv.gz")
    rows = []

    # Score hourly errors and daily peaks for all hours and summer.
    for group, mask in {"All hours": valid.split.eq(split),
                        "Summer": valid.market_date.str.slice(5, 7).isin(["06","07","08"])}.items():
        actual = valid.loc[mask, TARGET]
        dates = valid.loc[mask, "market_date"]
        complete = dates.value_counts().loc[lambda n: n.eq(24)].index
        for name, pred in predictions.loc[mask].items():
            error = pred - actual
            peak = (pred.groupby(dates).max() - actual.groupby(dates).max()).loc[complete]
            rows.append(dict(group=group, model=name, hours=len(error), mae_mw=error.abs().mean(),
                             rmse_mw=np.sqrt(error.pow(2).mean()), mape_pct=100*(error.abs()/actual).mean(),
                             complete_days=len(peak), peak_mae_mw=peak.abs().mean(), peak_bias_mw=peak.mean()))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / ("follow_up_metrics.csv" if follow_up else "metrics.csv"), index=False)
    if not follow_up:
        (out / "training.json").write_text(json.dumps(dict(hidden_layers=layers, selected_epochs=epochs,
            internal_mae_by_epoch=losses, features=columns, inner_fit_hours=len(inner),
            stopping_hours=len(stopping), final_training_hours=len(train)), indent=2)+"\n")
    print("Selected epochs:", epochs)
    print(scores.round(1).to_string(index=False))


# Check whether adding another weather city improves the MLP.
def compare_geography(city):
    cities = CITIES[:CITIES.index(city)+1]
    data, five_or_four = feature_table(SimpleNamespace(cities=cities, weather=WEATHER[:4],
        calendar=True, load=["latest","week","month","same-hour"]))
    previous = [c for c in five_or_four if not c.startswith(city+" ")]
    # Use the same complete rows for both city configurations.
    matched = data.dropna(subset=five_or_four + [TARGET])
    train = matched[matched.split.eq("Training")]
    splits = ["Validation","Test"] if city == "Sudbury" else ["Validation"]
    seeds = [446] if city == "Sudbury" else [446,447,448]
    rows = []
    for split in splits:
        valid = matched[matched.split.eq(split)]
        summer = valid.market_date.str.slice(5, 7).isin(["06","07","08"])
        for seed in seeds:
            for name, cols in [("Existing cities", previous), ("Add "+city, five_or_four)]:
                pred, _ = fit_epochs(train, valid, cols, 9, seed=seed)
                err = pred - valid[TARGET]
                rows.append(dict(split=split, seed=seed, model=name, training_hours=len(train),
                                 hours=len(valid), mae_mw=err.abs().mean(), summer_mae_mw=err[summer].abs().mean()))
    scores = pd.DataFrame(rows)
    folder = ROOT / "results/geography"
    folder.mkdir(exist_ok=True, parents=True)
    scores.to_csv(folder/(city.lower()+".csv"), index=False)
    print(scores.round(2).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["validation", "follow-up", "epochs", "Sudbury", "Windsor"])
    parser.add_argument("--architecture", choices=["64x32", "128x64", "128x64x32"], default="64x32")
    args = parser.parse_args()
    if args.study in ("Sudbury", "Windsor"):
        if args.architecture != "64x32":
            parser.error("City comparisons use the fixed 64x32 architecture")
        compare_geography(args.study)
    else:
        compare_mlp(args.architecture, follow_up=args.study == "follow-up", epoch_audit=args.study == "epochs")


if __name__ == "__main__":
    main()
