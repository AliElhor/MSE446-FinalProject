"""Align the saved three-city predictions and weekly benchmark by target timestamp. Report
error relative to demand, including the fraction of hours within five percent.
"""
from experiments.train import ROOT
from experiments.audit_peaks import EST
import pandas as pd


def main():
    out = ROOT / "results/mlp"
    benchmark = pd.read_csv(ROOT / "data/processed/demand_calendar_predictions.csv.gz",
                            index_col="target_start_utc")
    persistence = "Previous-week persistence | Same hour seven days earlier | prediction MW"
    rows = []
    for split in ("validation", "test"):
        table = pd.read_csv(out / f"{split}_predictions.csv.gz", index_col="target_start_utc")
        baseline = benchmark.loc[table.index]
        pd.testing.assert_series_equal(table.actual_mw, baseline.ontario_demand_mw, check_names=False)
        table["Previous-week persistence"] = baseline[persistence]
        dates = pd.to_datetime(table.index, utc=True).tz_convert(EST)
        for group, sample in [("All hours", table), ("Summer", table[dates.month.isin([6,7,8])])]:
            actual = sample.actual_mw
            for model in ("MLP", "Boosting", "Previous-week persistence"):
                err = sample[model] - actual
                pct = 100 * err.abs() / actual
                rows.append(dict(split=split, group=group, model=model, hours=len(err),
                                 mean_demand_mw=actual.mean(), mae_mw=err.abs().mean(),
                                 median_abs_error_mw=err.abs().median(), p90_abs_error_mw=err.abs().quantile(.9),
                                 mape_pct=pct.mean(), within_5_pct=100*pct.le(5).mean(),
                                 mean_signed_error_mw=err.mean(), under_pct=100*err.lt(0).mean()))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "accuracy_context.csv", index=False)
    print(scores.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
