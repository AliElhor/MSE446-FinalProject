# Final four-city forecast

The MLP uses Toronto, Ottawa, London and Sudbury. [metrics.csv](metrics.csv) compares it with the same-hour previous-week benchmark on identical hours.

- `validation_predictions.csv.gz`: 2024 observations and predictions.
- `test_predictions.csv.gz`: the previously inspected 2025 follow-up.

Reproduce with `python -m forecasting`, then check with `python tests/verify_final.py`. See [the run guide](../../docs/RUNNING.md) for setup and output details.
