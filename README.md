# Day-ahead electricity demand in Ontario

At noon fixed EST, predict Ontario demand in MW for each of the next market day's 24 hours. The selected four-city neural network averaged **575 MW absolute error (3.37% MAPE)** on 8,731 eligible hours in 2025. Copying demand at the same hour one week earlier averaged **1,200 MW** on those hours. We used 2024 for model selection and 2025 as a repeatedly inspected follow-up year. [Matched metrics](results/final/metrics.csv)

## Reproduce the final forecast

From the repository root, using the tested CPython 3.8.10 environment:

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m forecasting
```

After installing dependencies, the run works offline from the included CSVs. It prepares inputs, trains a fresh model and evaluates it. Each stage can also be run independently:

| Command | Reads | Writes |
|---|---|---|
| `python -m forecasting prepare` | IESO and Open-Meteo CSV snapshots | Scheduled hours and ordered feature manifest in `data/processed/final/` |
| `python -m forecasting train` | Prepared table and manifest | MLP and training-fitted input/target scalers in `models/final/mlp.joblib` |
| `python -m forecasting evaluate` | Prepared table and saved model | Matched weekly benchmark, predictions and metrics in `results/final/` |

The default MLP uses 64 and 32 hidden units, ReLU, Adam, a batch size of 128, nine epochs and seed 446. It trains on eligible market dates from March 1, 2021 through December 30, 2023 (24,216 hours). Validation covers 2024 (8,297 hours); follow-up covers 2025 (8,731 hours). The gap before January 1 ensures the last training outcome precedes the first validation issuance. Missing inputs and outcomes remain visible in the prepared table. Metrics use common eligible timestamps for the MLP and benchmark.

## Choose a feature set

Set feature flags **once**, during preparation. The manifest fixes the ordered columns downstream and ties the saved model to that dataset. Use a separate run name to retain variants alongside the final run:

```sh
python -m forecasting prepare --run toronto --cities Toronto --weather raw --load latest same-hour week
python -m forecasting train --run toronto
python -m forecasting evaluate --run toronto
```

| Flag | Choices and meaning |
|---|---|
| `--cities` | Toronto Ottawa London Sudbury by default. Windsor is also available. An empty list omits weather. |
| `--weather` | Defaults to heating and cooling degrees about 18°C, overnight minimum (00:00–06:00 inclusive), and the preceding 24-hour mean cooling degrees. Select with `heating cooling overnight preceding`; `raw` adds the target-hour forecast temperature. |
| `--load` | Defaults to `latest` (last complete day's final hour), `week` and `month` (same-hour mean/min/max over 7 and 28 days), and `same-hour` (target hour on the last complete day). Optional `weekly-lag` adds the exact week-ago reading as a predictor. |
| `--no-calendar` | Omit the target-hour harmonics, weekday and annual cycles, weekend and Ontario holiday flags. |

Load history ends at midnight at the start of the issuance day. The annual IESO archives contain final values; historical release and revision times per row remain unverified. Each city's weather comes from archived 48-hour-lead forecasts. These are retrospective estimates using the nominal forecast lead.

## Data, evidence and code

- [Input data and provenance](data/README.md). All forecast timestamps are aligned in UTC. Market dates use fixed EST.
- [Forecasting package](forecasting/). Preparation, training and evaluation have separate entry points.
- [Experiment index](experiments/README.md). Reproduce individual comparisons or read their saved results.
- [Data audit](docs/data_audit.md) and [decisions](docs/DECISIONS.md).
- [Legacy acquisition utilities](legacy/). Used to retrieve and verify source snapshots.
- Run `python -m unittest discover -s tests -v` for offline unit tests. After a default run, `python tests/verify_final.py` checks the original hourly predictions and eligible counts.

For a guided code walkthrough, start with the [forecasting module map](forecasting/README.md). The [results guide](results/README.md) distinguishes the final four-city predictions from earlier experiments, and the [tests guide](tests/README.md) explains how to verify a replay.
