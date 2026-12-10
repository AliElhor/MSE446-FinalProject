# Day-ahead electricity demand in Ontario

This project predicts Ontario's electricity demand in MW for each hour of the next market day. Forecasts are issued at noon fixed EST, using past demand, calendar features and archived weather forecasts for Toronto, Ottawa, London and Sudbury.

The selected neural network had **575 MW mean absolute error (3.37% MAPE)** across 8,731 eligible hours in 2025. Copying demand from the same hour one week earlier gave **1,200 MW MAE** on those hours. We selected models using 2024 and repeatedly inspected 2025 during development, so 2025 is a follow-up year rather than an untouched test set. [Full results](results/final/metrics.csv)

## Run the project

Extract the submission archive or check out the `submission` branch. You need Python. The original results used CPython 3.8.10; the setup below uses Python 3.11 with the same pinned packages. Run these commands in a terminal:

```sh
cd MSE446-FinalProject
```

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

With the environment activated, run:

```sh
python -m unittest discover -s tests -v
python tests/verify_final.py
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `python` if you have not activated the environment. The first command runs the offline tests. The second checks a completed default run against the saved four-city predictions. [Test details](tests/README.md)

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


## Submission branch

The submission keeps the final pipeline, six comparison modules, required input data, saved results and reproducibility tests. The full development version, including acquisition tools and older data, is preserved on `codex/clear-comments-and-run-docs`.

In a Git checkout, the full version is also preserved at commit `73729cb`. To return to its branch after committing any new work:

```sh
git switch codex/clear-comments-and-run-docs
```

Use `git switch submission` to return here. A ZIP submission contains only the tracked project files, so no virtual environment, trained model or intermediate data is needed from the author's machine.
