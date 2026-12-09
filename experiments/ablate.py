"""Fit each demand/calendar feature group alone, then omit it from the full set. Compare
both with the full fit on matching validation hours.
"""
from concurrent.futures import ThreadPoolExecutor

from experiments.train import MODELS, ROOT
from forecasting.build_features import CALENDAR, FEATURE_SETS, HOUR_FEATURES, MONTH, RECENT, WEEK
import numpy as np
import pandas as pd
from sklearn.base import clone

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


def feature_comparisons(full):
    """Generate both questions: is this group useful alone, and what do we lose without it?"""
    yield "Full", "All groups", full
    for group, inputs in GROUPS.items():
        yield "Only", group, inputs
        yield "Omit", group, [column for column in full if column not in inputs]


def main():
    path = ROOT / "data/processed/demand_calendar_features.csv.gz"
    data = pd.read_csv(path, float_precision="round_trip")
    # Preserve column order for comparability with the original seeded forests.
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
    full_mae = results.loc[results.design.eq("Full")].set_index("model").validation_mae_mw
    results["mae_minus_full_mw"] = results.validation_mae_mw - results.model.map(full_mae)
    results.to_csv(ROOT / "results/demand_calendar/validation_ablation.csv", index=False)


if __name__ == "__main__":
    main()
