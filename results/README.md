# Reading the results

Start with [final/metrics.csv](final/metrics.csv) for the selected four-city MLP. `Validation` means 2024; `Test` means the repeatedly inspected 2025 follow-up. Compare models on the same split, group and eligible hours.

| Metric | Meaning |
|---|---|
| MAE | Mean absolute error in MW |
| RMSE | Root mean squared error in MW |
| MAPE | Mean absolute percentage error |
| Bias | Mean prediction minus observation; positive means overprediction |

Prediction tables are compressed CSVs and can be read directly with pandas.

| Folder | What it records |
|---|---|
| `final/` | Selected four-city MLP and weekly benchmark; hourly predictions and scores |
| `demand_calendar/` | Initial models, feature ablations, weekday encodings and loss comparisons; [report](demand_calendar/report.md) |
| `weather/` | Toronto temperature representations compared on the same hours |
| `regional_weather/` | Multiple cities, forecast combinations and coverage |
| `correction/` | Direct fitting versus correcting an older model's errors |
| `summer_peaks/` | Peak errors, example curves, heat-history and recent-demand comparisons |
| `load_windows/` | Alternative load histories and the boosted-tree reference predictions |
| `mlp/` | Three-city MLP, architecture comparisons, epoch records and follow-up scores |
| `daily/` | Daily regression versus averages of hourly predictions |
| `sudbury/`, `windsor/` | Original scores and coverage for adding a fourth or fifth city |

New city comparison runs write to `results/geography/`. The independent four-city prediction references used by the final checker are in [tests/fixtures](../tests/fixtures/README.md).

The [experiment guide](../experiments/README.md) lists commands and prerequisites. Most experiments replace files in their result folders. Use `--run` with the final pipeline to keep custom forecasts in separate folders.

The included result files retain the original study outputs. See the [experiment guide](../experiments/README.md) for the measured differences when replaying the older boosted-tree studies on Windows. The final MLP passes the saved-prediction check.
