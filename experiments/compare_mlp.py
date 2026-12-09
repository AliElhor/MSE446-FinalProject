"""Select the epoch count on a chronological slice of 2023, then initialize a fresh
network for the full training period. The follow-up mode replays the chosen fit and
checks its saved 2024 predictions.
"""
import argparse
import json

from experiments.train import ROOT
from experiments.compare_load_windows import load_window_data
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

TARGET = "ontario_demand_mw"


def fit_epochs(train, evaluation, columns, epochs, select=False, layers=(64, 32), trace=None, seed=446):
    inputs = StandardScaler().fit(train[columns])
    outcome = StandardScaler().fit(train[[TARGET]])
    x = inputs.transform(train[columns])
    y = outcome.transform(train[[TARGET]]).ravel()
    eval_x = inputs.transform(evaluation[columns])
    model = MLPRegressor(hidden_layer_sizes=layers, batch_size=128,
                         random_state=np.random.RandomState(seed))
    # Keep the scalers fixed while scoring successive epochs on the later holdout.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow-up", action="store_true", help="Evaluate the frozen fit on 2025")
    parser.add_argument("--architecture", choices=["64x32", "128x64", "128x64x32"], default="64x32")
    parser.add_argument("--epoch-audit", action="store_true", help="Check 50 epochs on the internal split")
    args = parser.parse_args()
    if args.epoch_audit and args.follow_up:
        parser.error("Choose either the internal epoch audit or the 2025 follow-up")
    layers = tuple(map(int, args.architecture.split("x")))
    out = ROOT / "results/mlp"
    if args.architecture != "64x32":
        out = out / args.architecture
    data, _, columns, _ = load_window_data()
    matched = data.dropna(subset=columns + [TARGET])
    train = matched[matched.split.eq("Training")]
    valid = matched[matched.split.eq("Validation")]
    split = "Validation"
    if args.follow_up:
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
        inner = train[train.market_date.lt("2023-06-30")]
        stopping = train[train.market_date.ge("2023-07-01")]
        if args.epoch_audit:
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
    reference = pd.read_csv(ROOT / f"results/load_windows/{split.lower()}_predictions.csv.gz")
    reference.index = pd.to_datetime(reference.target_start_utc, utc=True)
    pd.testing.assert_series_equal(reference.actual_mw, valid[TARGET], check_names=False)
    predictions = pd.DataFrame({"Boosting": reference["Add latest same hour"], "MLP": mlp}, index=valid.index)
    out.mkdir(exist_ok=True, parents=True)
    predictions.assign(actual_mw=valid[TARGET]).to_csv(out / f"{split.lower()}_predictions.csv.gz")
    rows = []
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
    scores.to_csv(out / ("follow_up_metrics.csv" if args.follow_up else "metrics.csv"), index=False)
    if not args.follow_up:
        (out / "training.json").write_text(json.dumps(dict(hidden_layers=layers, selected_epochs=epochs,
            internal_mae_by_epoch=losses, features=columns, inner_fit_hours=len(inner),
            stopping_hours=len(stopping), final_training_hours=len(train)), indent=2)+"\n")
    print("Selected epochs:", epochs)
    print(scores.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
