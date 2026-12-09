"""Score the saved fit and weekly persistence on the same evaluation timestamps."""
import joblib
import pandas as pd
import numpy as np

from forecasting.common import BASELINE, ROOT, TARGET, dataset


def score_group(sample, split, group):
    """Use prediction minus observation so positive bias means demand was overestimated."""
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
        # A missing week-ago reading disqualifies the hour for both forecasts.
        rows = data[data.split.eq(split)].dropna(subset=cols + [TARGET, BASELINE])
        scaled = fit["model"].predict(fit["inputs"].transform(rows[cols]))
        pred = rows[["market_date","issue_time_utc","target_start_utc",TARGET]].copy()
        pred["MLP"] = fit["target"].inverse_transform(scaled[:,None]).ravel()
        pred["Weekly persistence"] = rows[BASELINE]
        pred.to_csv(out / f"{split.lower()}_predictions.csv.gz", index=False)
        summer = pred.market_date.str[5:7].isin(["06", "07", "08"])
        for group, sample in (("All hours", pred), ("Summer", pred.loc[summer])):
            scores.extend(score_group(sample, split, group))
    metrics = pd.DataFrame(scores)
    metrics.to_csv(out/"metrics.csv",index=False)
    print(metrics.round(2).to_string(index=False))
