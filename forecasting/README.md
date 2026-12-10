# Forecasting pipeline

Use [the run guide](../docs/RUNNING.md) for setup and commands. The package has three stages: prepare the features, train the model, then evaluate its predictions.

## Code map

| File | Job |
|---|---|
| [__main__.py](__main__.py) | Parse options and run the requested stages |
| [build_targets.py](build_targets.py) | Check source CSVs and build a complete hourly grid, keeping missing observations |
| [build_features.py](build_features.py) | Calculate demand history and calendar inputs |
| [weather.py](weather.py) | Read forecast temperatures and calculate weather history |
| [prepare.py](prepare.py) | Select features and save the table with its ordered feature list |
| [train.py](train.py) | Fit the scalers and MLP using training rows only |
| [evaluate.py](evaluate.py) | Score the MLP and weekly benchmark on the same hours |
| [common.py](common.py) | Define paths, split dates, fixed EST and checksum checks |

## Feature options

These flags apply to `python -m forecasting prepare` or `python -m forecasting`. Training and evaluation use the saved feature list.

| Flag | Choices | Default |
|---|---|---|
| `--cities` | `Toronto Ottawa London Sudbury Windsor`; an empty list removes weather | Toronto, Ottawa, London, Sudbury |
| `--weather` | `heating cooling overnight preceding raw`; an empty list removes weather | All except `raw` |
| `--load` | `latest week month same-hour weekly-lag`; an empty list removes demand history | All except `weekly-lag` |
| `--no-calendar` | Remove all calendar features | Calendar included |

Each supplied list replaces its default list. For example, `--weather raw` uses only raw temperatures. Keep at least one feature.

Demand inputs:

- `latest`: HE24 of the last complete market day.
- `same-hour`: the target's hour on that same complete day, two days before the target date.
- `week` and `month`: the mean, minimum and maximum for the target hour over the last 7 or 28 complete days.
- `weekly-lag`: demand exactly seven days before the target hour. This is always retained as the evaluation benchmark, even when it is not a model input.

Weather inputs, calculated separately for each city:

- `heating`: `max(18 - temperature, 0)`.
- `cooling`: `max(temperature - 18, 0)`.
- `overnight`: the minimum forecast temperature from 00:00 through 06:00 fixed EST on the target date.
- `preceding`: the mean cooling degrees over the 24 forecast hours before the target hour, excluding the target hour itself.
- `raw`: the target-hour forecast temperature in °C.

Calendar inputs are sine/cosine pairs for the target hour (one and two cycles per day), weekday and time of year, plus weekend and Ontario holiday flags.

## Details that affect reproduction

Load history ends at midnight at the start of the issue day. Forecast weather timestamps identify the hour being predicted; their nominal issue times are 48 hours earlier. These rules use fixed EST throughout the year.

Features are built before rows with missing values are removed, so missing observations cannot shift a lag. The saved feature order must also stay fixed: changing the order changes which input receives each initial neural-network weight. The model and both scalers are saved together with the prepared data's checksum.
