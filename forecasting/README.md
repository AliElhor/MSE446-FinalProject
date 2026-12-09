# Forecasting pipeline

Start at [__main__.py](__main__.py) to see how the three commands fit together. To change inputs, start with [prepare.py](prepare.py). To reproduce the submitted model, use the [root quick start](../README.md).

| Stage | Where to look | What to watch for |
|---|---|---|
| Align observations | [build_targets.py](build_targets.py) | A missing observation keeps its place on the hourly grid, including at a year boundary. |
| Construct inputs | [build_features.py](build_features.py), [weather.py](weather.py) | Load windows end before issuance. Each weather timestamp denotes the **valid hour** of an archived day-2 forecast. |
| Select and save | [prepare.py](prepare.py) | The feature manifest fixes input order. Changing that order changes which input receives each initial MLP weight. |
| Fit | [train.py](train.py) | Fit input and target scalers on training rows. Save both with the fitted network. |
| Score | [evaluate.py](evaluate.py) | Compare the network and the weekly benchmark on identical hours. Positive bias means overprediction. |

[common.py](common.py) defines the split dates, fixed EST clock and dataset checksum check. The historical comparisons in [experiments](../experiments/README.md) use the same time conventions.
