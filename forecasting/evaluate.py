"""Compare the saved model with the week-ago benchmark on the same hours."""
import joblib
import pandas as pd
import numpy as np

from forecasting.common import BASELINE, ROOT, TARGET, dataset


def score_group(sample, split, group):
    """Calculate errors; positive bias means overprediction."""
    actual = sample[TARGET]
    for name in ("MLP", "Weekly persistence"):
        error = sample[name] - actual
        yield {
            "split": split,
            "group": group,
            "model": name,
            "hours": len(sample),
            "mae_mw": error.abs().mean(),
            "rmse_mw": np.sqrt(error.pow(2).mean()),
            "mape_pct": (100 * error.abs() / actual).mean(),
            "bias_mw": error.mean(),
        }


# Compare the trained model with the previous-week forecast.
def evaluate(args):
    data, spec = dataset(args.run)
    fit = joblib.load(ROOT / "models" / args.run / "mlp.joblib")
    cols = spec["columns"]
    if spec["sha256"] != fit["sha256"] or cols != fit["columns"]:
        raise ValueError("Prepared data differs from the model's training dataset. Run train again.")
    out = ROOT / "results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    for split in ("Validation","Test"):
        # Score both models only where the week-ago benchmark is available.
        rows = data[data.split.eq(split)].dropna(subset=cols + [TARGET, BASELINE])

        # Make predictions and convert them back to MW.
        scaled = fit["model"].predict(fit["inputs"].transform(rows[cols]))
        pred = rows[["market_date","issue_time_utc","target_start_utc",TARGET]].copy()
        pred["MLP"] = fit["target"].inverse_transform(scaled[:,None]).ravel()
        pred["Weekly persistence"] = rows[BASELINE]
        pred.to_csv(out / f"{split.lower()}_predictions.csv.gz", index=False)

        # Report summer errors as well as the full-year results.
        summer = pred.market_date.str[5:7].isin(["06", "07", "08"])
        for group, sample in (("All hours", pred), ("Summer", pred.loc[summer])):
            scores.extend(score_group(sample, split, group))
    metrics = pd.DataFrame(scores)
    metrics.to_csv(out/"metrics.csv",index=False)
    print(metrics.round(2).to_string(index=False))
