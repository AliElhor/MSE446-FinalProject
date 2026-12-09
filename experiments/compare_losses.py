"""Keep the load and calendar inputs fixed while changing the training objective. Score
every fit in MW so a weighted loss or quantile objective can be compared on the
original demand scale.
"""
from experiments.train import MODELS, ROOT
from forecasting.build_features import FEATURE_SETS

import numpy as np
import pandas as pd
from sklearn.base import clone


def main():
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


if __name__ == "__main__":
    main()
