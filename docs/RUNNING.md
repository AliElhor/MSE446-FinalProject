# Running the forecast

## Set up

Follow the [README setup commands](../README.md#run-the-project) to clone the repository and install `requirements.txt` in a virtual environment. Use Python 3.11 for the setup shown there. The original results used CPython 3.8.10. Keep the pinned package versions when comparing predictions with the saved results; newer Python releases may not support these older packages.

The default pipeline, unit tests and final prediction check also pass on Windows with CPython 3.11.3 and the pinned requirements.

All commands below run from the repository root, the folder containing `requirements.txt` and `forecasting/`.

On Windows you can activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` wherever this guide says `python`. This does not require changing your execution policy. On macOS or Linux, activate with `source .venv/bin/activate`.

## Run all three stages

```sh
python -m forecasting
```

This is the same as `python -m forecasting run`. It reads the bundled data and runs preparation, training and evaluation in order. The first messages should report **34 predictors** and the following coverage:

| Split | Scheduled hours | Eligible hours |
|---|---:|---:|
| Training | 24,840 | 24,216 |
| Validation | 8,784 | 8,297 |
| Test | 8,760 | 8,731 |

The program then reports nine training epochs and prints MAE, RMSE, MAPE and bias for the MLP and weekly benchmark, for all hours and summer hours. `Test` is the code's label for the previously inspected 2025 follow-up period.

| Output | What it contains |
|---|---|
| `data/processed/final/hours.csv.gz` | Scheduled target hours, features and missing values |
| `data/processed/final/features.json` | Feature order, options, split dates, coverage and data checksum |
| `models/final/mlp.joblib` | Trained MLP, input scaler and target scaler |
| `results/final/metrics.csv` | Evaluation scores and hour counts |
| `results/final/validation_predictions.csv.gz` | 2024 observations, model forecasts and weekly benchmark |
| `results/final/test_predictions.csv.gz` | Corresponding 2025 values |

The `.csv.gz` files are compressed CSVs; pandas reads them directly with `pd.read_csv(path)`. Values in the prediction columns are MW. Positive bias means the forecast was too high. See [the results guide](../results/README.md).

## Run one stage at a time

```sh
python -m forecasting prepare
python -m forecasting train
python -m forecasting evaluate
```

Preparation must come first. Training reads the prepared table and saves a model; evaluation needs both. If you change the features, rerun all three stages. A checksum check prevents evaluating a model against a different prepared dataset.

## Try different inputs

Give each variation a separate `--run` name to keep its outputs:

```sh
python -m forecasting prepare --run toronto --cities Toronto --weather raw --load latest same-hour week
python -m forecasting train --run toronto
python -m forecasting evaluate --run toronto
```

This creates `data/processed/toronto/`, `models/toronto/` and `results/toronto/`. You can also run all stages with the same options:

```sh
python -m forecasting --run toronto --cities Toronto --weather raw --load latest same-hour week
```

Set feature options on `prepare` or `run`. The `train` and `evaluate` commands read the saved feature list and reject feature flags. Run names must start with a letter or number and contain only letters, numbers, underscores or hyphens.

To run with demand and calendar inputs only:

```sh
python -m forecasting --run demand-only --cities
```

The empty `--cities` list removes weather inputs. Use `python -m forecasting --help` or [the feature reference](../forecasting/README.md#feature-options) for all choices. Reusing a run name replaces that run's generated files. Use a new name to keep the bundled results available for comparison.

## Verify the default model

```sh
python -m unittest discover -s tests -v
python tests/verify_final.py
```

The tests use local data and do not need a trained model. Run the second command after the default pipeline has finished. It checks feature and row counts, target timestamps, observations and every MLP prediction against `results/sudbury/`. It should print:

```text
validation: 8297 hourly targets and predictions match
test: 8731 hourly targets and predictions match
```

It only checks the default configuration, not named feature experiments. See [the test guide](../tests/README.md) for the numerical tolerance.

## Common problems

| Problem | What to check |
|---|---|
| `No module named forecasting` | Run from the repository root with `python -m forecasting`. |
| Missing `numpy`, `pandas` or `sklearn` | Use the virtual environment's Python and install `requirements.txt` with that same interpreter. |
| Package installation fails on a newer Python | Create the environment with Python 3.11 and reinstall the pinned requirements. |
| Missing `features.json` or `hours.csv.gz` | Run `prepare` with the same `--run` name. |
| Missing `mlp.joblib` | Run `train` with the same `--run` name. |
| Prepared data differs from the model | Rerun `prepare`, `train` and `evaluate` for that run, in order. |
| Source CSV checksum mismatch | Check for edited files or changed line endings. `.gitattributes` preserves the original endings: CRLF for IESO 2002–2017, LF for IESO 2018–2025 and weather. Use a fresh clone of this revision to rule out local changes. |
| Final prediction check fails | Confirm the default options, pinned packages and unchanged source data. Numerical libraries can differ across platforms; inspect the mismatch before changing any tolerance. |
| Earlier experiment reports a missing input file | Follow the prerequisites in the [experiment guide](../experiments/README.md). |

The final pipeline needs no network access after installation. The optional download tools in `legacy/` do contact external services and can retrieve revised data.
