# Reproducing the experiments

The final model runs with `python -m forecasting`; none of the steps below are needed for that command. These scripts reproduce the comparisons that led to the final model.

Run everything from the repository root in the [project environment](../docs/RUNNING.md#set-up). Commands use the bundled CSVs and work offline. Most scripts write to fixed locations in `results/` and replace earlier outputs there. The early demand/calendar study trains on 2018–2023; weather comparisons start in March 2021. Read each result with its own dates and hour counts.

## Prepare the shared inputs

```sh
python -m experiments.prepare_history
```

This writes `data/processed/targets.csv` and `data/processed/demand_calendar_features.csv.gz`. It fits no models. Run it before the comparisons below, except the standalone city tests and the plot made from saved examples.

## Demand and calendar features

```sh
python -m experiments.train --workers 3
python -m experiments.ablate
python -m experiments.compare_weekdays
python -m experiments.compare_losses
```

The first command compares linear regression, random forest and histogram gradient boosting. Use `--workers 1` to run its fits sequentially. It also writes `data/processed/demand_calendar_predictions.csv.gz`, which later comparisons need.

The other commands test feature groups, weekday encodings and training losses. They only need the shared preparation. Results go to [results/demand_calendar](../results/demand_calendar/README.md).

## Weather, summer peaks and load history

Run these in order after shared preparation:

```sh
python -m experiments.train_weather
python -m experiments.compare_correction
python -m experiments.compare_cities
python -m experiments.audit_peaks
python -m experiments.compare_heat_history
python -m experiments.compare_heat_history --recent-demand
```

| Command | Extra prerequisite | Output |
|---|---|---|
| `train_weather` | None | Toronto weather comparison in `results/weather/`; `data/processed/weather_predictions.csv.gz` |
| `compare_correction` | `train_weather` | Direct fitting versus correcting an older model in `results/correction/` |
| `compare_cities` | None | Regional scores in `results/regional_weather/`; `data/processed/regional_predictions.csv.gz` |
| `audit_peaks` | `compare_cities` | Summer summaries, day labels and example curves in `results/summer_peaks/` |
| `compare_heat_history` | `audit_peaks` | `results/summer_peaks/heat_history.csv` |
| `compare_heat_history --recent-demand` | `audit_peaks` | `results/summer_peaks/recent_demand.csv` |

To check regional weather coverage without fitting models, run `python -m experiments.compare_cities --audit-only` after shared preparation.

Next, compare load windows:

```sh
python -m experiments.compare_load_windows
```

This needs shared preparation and the predictions from `experiments.train`. It rebuilds its weather features directly from the bundled CSV and does not need the earlier weather fits. It writes validation and follow-up predictions to [results/load_windows](../results/load_windows/README.md).

## Neural networks

After shared preparation and the load-window comparison:

```sh
python -m experiments.compare_mlp
python -m experiments.compare_mlp --follow-up
```

The first command selects the training duration using an internal 2023 holdout, fits the three-city MLP and saves 2024 predictions. The second reads that training record, checks the 2024 predictions and scores 2025. Results go to [results/mlp](../results/mlp/README.md).

To compare larger networks on validation:

```sh
python -m experiments.compare_mlp --architecture 128x64
python -m experiments.compare_mlp --architecture 128x64x32
```

Their outputs go into the corresponding subfolders of `results/mlp/`. Use `--epoch-audit`, optionally with `--architecture`, for the 50-epoch internal training curve. Do not combine `--epoch-audit` with `--follow-up`.

## Daily forecasts and accuracy summaries

After the default three-city MLP validation and follow-up runs:

```sh
python -m experiments.compare_daily
python -m experiments.summarize_accuracy
```

The daily comparison also needs shared preparation; the accuracy summary needs the predictions from `experiments.train`. Outputs are [results/daily](../results/daily/README.md) and `results/mlp/accuracy_context.csv`. These describe the three-city MLP, not the final four-city model.

## Standalone city comparisons

```sh
python -m experiments.geography Sudbury
python -m experiments.geography Windsor
```

These build their own features directly from the bundled data. Sudbury compares three versus four cities using seed 446 on 2024 and 2025. Windsor compares four versus five cities using seeds 446, 447 and 448 on 2024.

New runs write `results/geography/sudbury.csv` and `results/geography/windsor.csv`. They do not replace the original evidence in [results/sudbury](../results/sudbury/README.md) or [results/windsor](../results/windsor/README.md).

## Plot the saved summer examples

Plotting needs Matplotlib, which is optional and is not in the core requirements:

```sh
python -m pip install -r requirements.txt matplotlib==3.7.5
python -m experiments.plot_summer_peaks
```

Including `requirements.txt` keeps the core package versions pinned while adding Matplotlib. The plot reads the included `results/summer_peaks/example_curves.csv` and writes `example_curves.png` in the same folder. To generate new example days, run `compare_cities` and `audit_peaks` first.

See [the decision log](../docs/DECISIONS.md) for why each model or feature was kept.
