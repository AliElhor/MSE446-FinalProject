# Model and feature comparisons

The submission groups the original studies into six modules. The final model still runs with `python -m forecasting`; these experiments explain how it was chosen.

Run commands from the repository root in the [project environment](../docs/RUNNING.md). Each module accepts `--help`. The studies use bundled data and replace files in their named result folders. Demand/calendar comparisons train on 2018–2023; weather comparisons start in March 2021. Both use 2024 for selection and the previously inspected 2025 for follow-up.

The saved tables are the original study results. Replaying the unchanged development code on Windows with Python 3.11.3 reproduced the submission code's boosted-tree scores, but some differ from those saved tables. For example, the full demand/calendar model gave 765.339 MW validation MAE here versus the saved 764.160 MW. The prepared inputs were identical. This difference predates the consolidation; the final MLP still matches all 17,028 saved validation and follow-up predictions within 0.000001 MW.

## 1. Demand and calendar inputs

```sh
python -m experiments.demand prepare
python -m experiments.demand train
```

Preparation writes `data/processed/targets.csv` and `demand_calendar_features.csv.gz`. Training compares linear regression, random forest and histogram gradient boosting, and writes the weekly benchmark to `data/processed/demand_calendar_predictions.csv.gz`. Use `--workers 1` to run the initial fits sequentially.

Optional feature and loss comparisons, after preparation:

```sh
python -m experiments.demand ablation
python -m experiments.demand weekdays
python -m experiments.demand losses
```

`python -m experiments.demand all` runs preparation and all four comparisons. Results go to `results/demand_calendar/`.

## 2. Weather inputs

After demand preparation:

```sh
python -m experiments.weather toronto
python -m experiments.weather regional
```

These compare raw temperatures, heating/cooling degrees, multiple cities and combinations of city predictions. They write `data/processed/weather_predictions.csv.gz` and `regional_predictions.csv.gz`, with scores in `results/weather/` and `results/regional_weather/`.

`python -m experiments.weather coverage` checks city coverage without fitting. After the Toronto study, `python -m experiments.weather correction` compares fitting demand directly with correcting an older model's errors.

## 3. Summer peaks and heat history

After the regional weather comparison:

```sh
python -m experiments.heat peaks
python -m experiments.heat features
python -m experiments.heat recent
```

The first command labels complete summer days and summarizes peak errors. The others test overnight temperatures, preceding cooling degrees and the latest same-hour demand reading. Results go to `results/summer_peaks/`.

To plot the included example curves, install the optional plotting dependency while keeping the core packages pinned:

```sh
python -m pip install -r requirements.txt matplotlib==3.7.5
python -m experiments.heat plot
```

This writes `results/summer_peaks/example_curves.png`. The included example CSV works without rerunning earlier studies.

## 4. Load windows

After demand preparation and training:

```sh
python -m experiments.load
```

This rebuilds weather features from the bundled CSV and compares alternative load windows. It does not need saved weather fits. Outputs in `results/load_windows/` provide the boosted-tree reference for the neural-network comparison.

## 5. Neural networks and forecast cities

After demand preparation and the load-window comparison:

```sh
python -m experiments.mlp validation
python -m experiments.mlp follow-up
```

The validation run selects epochs on an internal 2023 holdout and fits the three-city MLP. Follow-up checks the saved 2024 predictions before scoring 2025. Both write to `results/mlp/`.

To compare architectures or inspect the internal training curve:

```sh
python -m experiments.mlp validation --architecture 128x64
python -m experiments.mlp validation --architecture 128x64x32
python -m experiments.mlp epochs
```

The architecture option also works with `epochs` and `follow-up`; run validation for that architecture before follow-up.

The city studies prepare their own inputs and need no other experiment outputs:

```sh
python -m experiments.mlp Sudbury
python -m experiments.mlp Windsor
```

Sudbury compares three versus four cities with seed 446 on both years. Windsor compares four versus five cities with three seeds on 2024. New scores go to `results/geography/`; the original score tables remain in `results/sudbury/` and `results/windsor/`.

## 6. Daily forecasts and accuracy summaries

After demand preparation, demand training and the three-city MLP validation/follow-up runs:

```sh
python -m experiments.evaluate daily
python -m experiments.evaluate accuracy
```

The daily study compares daily regression with averages of hourly forecasts. The accuracy summary compares hourly errors with the weekly benchmark. Outputs go to `results/daily/` and `results/mlp/accuracy_context.csv`.

See [the decision log](../docs/DECISIONS.md) for the findings and [the results guide](../results/README.md) for the saved evidence.
