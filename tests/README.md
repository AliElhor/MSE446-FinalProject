# Checking the submission

Run from the extracted project folder in the [project environment](../docs/RUNNING.md). On Windows without activation, replace `python` with `.\.venv\Scripts\python.exe`.

## Unit tests

```sh
python -m unittest discover -s tests -v
```

These use local files and temporary fixtures. They need no trained model or network connection.

| Tests | What they check |
|---|---|
| `test_snapshots.py` | Exact checksums of the nine demand snapshots and weather CSV |
| `test_targets.py` | Target grid, issue times, invalid hour labels and clock changes |
| `test_features.py` | Demand windows, holidays and exclusion of future observations |
| `test_load_windows.py`, `test_heat_history.py` | Window order, missing values and history cutoffs |
| `test_weather.py` | Bundled weather-table reading, city order, missing values and integrity checks |

## Final prediction check

```sh
python -m forecasting
python tests/verify_final.py
```

The checker expects the default four-city run in `data/processed/final/` and `results/final/`. It compares against independent saved predictions in `tests/fixtures/final/`.

It checks 34 features, 24,216 eligible training hours, 8,297 validation predictions and 8,731 follow-up predictions. Timestamps and observations must match exactly. MLP predictions must agree within an absolute tolerance of `1e-6` MW.

A successful check prints:

```text
validation: 8297 hourly targets and predictions match
test: 8731 hourly targets and predictions match
```

This verifies the default configuration. Custom feature runs are not expected to match the reference predictions.
