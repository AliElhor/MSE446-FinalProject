# Experiment index

The [decision log](../docs/DECISIONS.md) records which findings shaped the final model. Each comparison below uses pinned local demand and forecast inputs. Results from earlier three-city experiments describe those fits. The final model uses four cities.

| Question | Reproduce from the project root | Evidence |
|---|---|---|
| Does a fourth or fifth forecast location help? | `python -m experiments.geography Sudbury` or `python -m experiments.geography Windsor` | [Sudbury](../results/sudbury/test_metrics.csv), [Windsor](../results/windsor/validation_metrics.csv). New runs write to results/geography. |
| Which history and calendar features helped the original estimators? | After historical preparation, run `experiments.train`, then optionally `experiments.ablate`, `experiments.compare_weekdays` or `experiments.compare_losses` as Python modules. | [Initial model comparison](../results/demand_calendar/metrics.csv) |
| Which forecast weather representation helped? | `experiments.train_weather` for Toronto; `experiments.compare_cities` for regional inputs and ensembles; `experiments.compare_correction` uses the Toronto experiment predictions. | [Regional scores](../results/regional_weather/metrics.csv) |
| Did recent heat or demand history improve the forecast? | After `experiments.compare_cities`, run `experiments.audit_peaks` and `experiments.compare_heat_history`; `--recent-demand` tests the latest same-hour lag. `experiments.compare_load_windows` uses saved weekly persistence from `experiments.train`. | [Heat history](../results/summer_peaks/heat_history.csv), [load windows](../results/load_windows/metrics.csv) |
| Does more model capacity help? | After the load-window comparison, run `experiments.compare_mlp`. See `--help` for architecture, epoch-audit and follow-up options. | [MLP scores](../results/mlp/metrics.csv) |
| Should we predict a daily average instead? | `experiments.compare_daily` uses historical preparation and saved hourly MLP validation/follow-up predictions. | [Daily comparison](../results/daily/metrics.csv) |

Run `python -m experiments.prepare_history` once for the earlier experiments' shared target and candidate-feature tables. This preparation fits no models. The standalone city ablations and the default forecasting workflow do not require these intermediate tables. The earlier load/calendar study uses a longer training period than the weather comparisons. Each set of scores should be interpreted with its own split and coverage.
