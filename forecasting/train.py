"""Fit the hourly MLP and both scalers using eligible training hours only."""
import os
from tempfile import NamedTemporaryFile
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from forecasting.common import ROOT, TARGET, dataset


def train(args):
    table, spec = dataset(args.run)
    cols = spec["columns"]
    rows = table.loc[table.split.eq("Training")].dropna(subset=cols+[TARGET])
    inputs = StandardScaler().fit(rows[cols])
    target = StandardScaler().fit(rows[[TARGET]])
    x, y = inputs.transform(rows[cols]), target.transform(rows[[TARGET]]).ravel()
    model = MLPRegressor(hidden_layer_sizes=(64,32), batch_size=128, random_state=np.random.RandomState(446))
    # One partial_fit call makes one pass and keeps Adam’s optimizer state.
    # Nine passes was the minimum-error duration on the internal 2023 holdout.
    for _ in range(9):
        model.partial_fit(x, y)
    folder = ROOT / "models" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        joblib.dump(dict(model=model, inputs=inputs, target=target, columns=cols, sha256=spec["sha256"],
                         training_hours=len(rows)), tmp)
    os.replace(tmp.name, folder/"mlp.joblib")
    print(f"Fitted 9 epochs on {len(rows)} training hours")
