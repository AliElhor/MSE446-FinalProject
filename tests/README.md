# Checking the forecast

Run commands from the repository root using the [project environment](../docs/RUNNING.md#set-up). On Windows without activation, replace `python` with `.\.venv\Scripts\python.exe`.

## Offline tests

```sh
python -m unittest discover -s tests -v
```

No trained model or network connection is needed.

| Tests | What they check |
|---|---|
| `test_audit.py` | CSV validation, duplicate and missing hours, clock changes and download-cache checks |
| `test_snapshots.py` | Exact checksums of the 24 demand snapshots and weather CSV, including line endings |
| `test_targets.py` | The complete target grid, issue times and year boundaries |
| `test_features.py` | Demand windows, holidays and exclusion of future observations |
| `test_load_windows.py`, `test_heat_history.py` | Window order, missing values and history cutoffs |
| `test_weather.py` | Weather units, missing values, timestamps and gap recovery using an offline fixture |

## Final prediction check

```sh
python -m forecasting
python tests/verify_final.py
```

The checker expects the default four-city configuration in `data/processed/final/` and `results/final/`. It compares that run with the saved `Add Sudbury` predictions in `results/sudbury/`.

It checks 34 features, 24,216 eligible training hours, 8,297 validation predictions and 8,731 follow-up predictions. Timestamps and observed demand must match exactly. MLP predictions must agree within an absolute tolerance of `1e-6` MW, with no relative tolerance.

A successful check prints:

```text
validation: 8297 hourly targets and predictions match
test: 8731 hourly targets and predictions match
```

This checks reproduction of the saved run, not future forecasting accuracy. Keep the pinned dependencies and investigate any platform-related numerical differences before changing the tolerance. Custom runs with other feature sets are not covered by this checker.
