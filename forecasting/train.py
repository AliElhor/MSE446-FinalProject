"""Train the hourly MLP and fit its scalers on training data only."""
import os
from tempfile import NamedTemporaryFile
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from forecasting.common import ROOT, TARGET, dataset


# Train the final model and save it with its scalers.
def train(args):
    table, spec = dataset(args.run)
    cols = spec["columns"]
    rows = table.loc[table.split.eq("Training")].dropna(subset=cols+[TARGET])

    # Fit both scalers using the training rows.
    inputs = StandardScaler().fit(rows[cols])
    target = StandardScaler().fit(rows[[TARGET]])
    x, y = inputs.transform(rows[cols]), target.transform(rows[[TARGET]]).ravel()
    model = MLPRegressor(hidden_layer_sizes=(64,32), batch_size=128, random_state=np.random.RandomState(446))
    # Nine epochs gave the lowest error on the internal 2023 holdout.
    # partial_fit keeps Adam's optimizer state between epochs.
    for _ in range(9):
        model.partial_fit(x, y)

    # Save everything needed to make predictions later.
    folder = ROOT / "models" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        joblib.dump(dict(model=model, inputs=inputs, target=target, columns=cols, sha256=spec["sha256"],
                         training_hours=len(rows)), tmp)
    os.replace(tmp.name, folder/"mlp.joblib")
    print(f"Fitted 9 epochs on {len(rows)} training hours")
