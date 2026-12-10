# Reading the results

Start with [final/metrics.csv](final/metrics.csv) for the selected four-city model. Compare rows with the same split and group. `Validation` means 2024; `Test` means the repeatedly inspected 2025 follow-up year.

| Column | Meaning |
|---|---|
| `hours` | Number of hours scored |
| `mae_mw` | Mean absolute error in MW |
| `rmse_mw` | Root mean squared error in MW |
| `mape_pct` | Mean absolute percentage error |
| `bias_mw` | Mean prediction minus observation; positive means overprediction |

The compressed prediction tables include timestamps, actual demand, MLP predictions and the same-hour previous-week benchmark. Both methods are scored on the same rows.

Earlier experiment folders use different features, training dates or eligible hours. [mlp](mlp/README.md) contains the three-city network; [sudbury](sudbury/README.md) contains the four-city reference checked by `tests/verify_final.py`. Use [the experiment guide](../experiments/README.md) to find each command and its prerequisites.

Running an experiment usually replaces files in its result folder. The final pipeline supports separate names through `--run`; see [the run guide](../docs/RUNNING.md#try-different-inputs).
