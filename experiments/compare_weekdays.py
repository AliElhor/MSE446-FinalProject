"""Vary the weekday encoding while holding the remaining predictors fixed. Compare
validation MAE to see whether explicit weekday categories add information beyond the
weekly cycle.
"""
from concurrent.futures import ThreadPoolExecutor

from experiments.train import MODELS, ROOT
from forecasting.build_features import CURRENT_LOAD_CALENDAR
import pandas as pd
from sklearn.base import clone


def main():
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


if __name__ == "__main__":
    main()
