# Day-ahead electricity demand in Ontario

This project predicts Ontario's electricity demand in MW for each hour of the next market day. Forecasts are issued at noon fixed EST, using past demand, calendar features and archived weather forecasts for Toronto, Ottawa, London and Sudbury.

The selected neural network had **575 MW mean absolute error (3.37% MAPE)** across 8,731 eligible hours in 2025. Copying demand from the same hour one week earlier gave **1,200 MW MAE** on those hours. We selected models using 2024 and repeatedly inspected 2025 during development, so 2025 is a follow-up year rather than an untouched test set. [Full results](results/final/metrics.csv)

## Run the project

Extract the ZIP, then open a terminal in the extracted `MSE446-FinalProject` folder. This folder contains `requirements.txt` and `forecasting/`. Install Python 3.11 before starting, then run the commands for your operating system below. Package installation needs an internet connection.

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m forecasting
```

**macOS or Linux:**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m forecasting
```

The command prepares the data, trains the model and prints the evaluation metrics. Once the packages are installed, it runs offline using the included CSVs. No API key, GPU or separate data download is needed. Repeating the command replaces the generated model and results for the default `final` run.

Start with `results/final/metrics.csv`. The hourly forecasts are in `validation_predictions.csv.gz` and `test_predictions.csv.gz` in the same folder. See [the run guide](docs/RUNNING.md) for separate stages, expected output, custom runs and troubleshooting.

## Check the run

After the forecasting command finishes, check the run from the same terminal.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/verify_final.py
```

**macOS or Linux, with the environment still activated:**

```sh
python -m unittest discover -s tests -v
python tests/verify_final.py
```

The first command runs the offline tests. The second checks the completed run against the saved four-city predictions. It should report that 8,297 validation and 8,731 test predictions match. [Test details](tests/README.md)

## Model and data

The MLP has hidden layers of 64 and 32 units, uses ReLU and Adam, and trains for nine epochs with batch size 128 and seed 446. Both input and target scalers are fitted on training rows only.

| Period | Purpose | Eligible hours |
|---|---|---:|
| March 1, 2021 – December 30, 2023 | Training | 24,216 |
| 2024 | Model selection | 8,297 |
| 2025 | Follow-up evaluation | 8,731 |

All market days use fixed EST (UTC−05:00), including during daylight saving time. Load history stops at midnight at the start of the issue day. Weather inputs come from archived forecasts with a nominal 48-hour lead. Missing inputs stay missing and are excluded when fitting or scoring; models are compared on the same hours.

This is a historical replay. The annual demand files contain final values, and their per-row publication and revision times are unknown. The weather archive's actual publication times have also not been verified.

## Where to look

| Folder | Contents |
|---|---|
| [forecasting](forecasting/README.md) | Final pipeline, feature options and code map |
| [data](data/README.md) | Bundled inputs, units and source records |
| [experiments](experiments/README.md) | Earlier comparisons and commands to reproduce them |
| [results](results/README.md) | Saved metrics and predictions |
| [tests](tests/README.md) | Offline tests and the final prediction check |
| [docs](docs/RUNNING.md) | Run guide, data audit and model decisions |
