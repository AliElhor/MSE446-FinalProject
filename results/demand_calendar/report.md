# Day-ahead Ontario demand: demand and calendar experiments

This report records the initial demand/calendar study and its follow-up comparisons. Later weather and neural-network results are in [the experiment guide](../../experiments/README.md); the final model's scores are in [final scores](../final/metrics.csv).

Random forest with load history and calendar features had the lowest 2024 validation MAE (751.3 MW). Its frozen fit scored 864.6 MW MAE, 1,208.5 MW RMSE and 5.03% MAPE on the common 2025 hours. Linear regression with the same inputs recorded the lowest 2025 MAE (830.1 MW). Model selection used validation MAE.

## Feature definitions

All fitted models receive four cyclic market-hour terms (sine and cosine at one and two cycles per day). Each row predicts a single target hour. At noon on market date D, the target day is D+1. The newest historical load used is HE24 of D−1, which ended at the start of D.

| Feature set | Additional inputs beyond the four hour terms | Total inputs |
|---|---|---:|
| Calendar only | Weekday and annual sine/cosine pairs, weekend flag and Ontario public holiday flag | 10 |
| Recent load | One MW reading, HE24 of D−1, shared by the 24 targets | 5 |
| Recent load + 7-day history | Recent load, same target hour seven days earlier, and the mean, minimum and maximum at that target hour across D−7 through D−1 | 9 |
| Recent load + 7- and 28-day history | All 7-day inputs plus the same three summaries across D−28 through D−1 | 12 |
| Load history + calendar | All 28-day history inputs and the six calendar inputs | 18 |

The holiday indicator marks the nine named Ontario ESA holidays on their calendar dates. It omits employer-specific substitute days. Seasons in the error breakdown use December–February, March–May, June–August and September–November. [Ontario public holidays](https://www.ontario.ca/document/your-guide-employment-standards-act-0/public-holidays)

## Evaluation

| Target market dates | Role | Scheduled hours | Scored or fitted |
|---|---|---:|---:|
| Jan 1, 2018 – Dec 30, 2023 | Fit all 15 models | 52,560 | 52,560 |
| Jan 1 – Dec 31, 2024 | Select by MAE | 8,784 | 8,784 |
| Jan 1 – Dec 31, 2025 | Score frozen fits | 8,760 | 8,731 |

December 31, 2023 provides a boundary between training labels and the first validation forecast. Earlier archive years provide history. All runs share the complete-case mask, including the previous-week reference. The missing May 1, 2025 HE1 observation excludes one target. Another 28 target hours lack a complete history. There is no imputation. Except for the calendar-only inputs, results assume historical load readings were available in their archived form by issue time. Annual files lack per-row publication and revision timestamps.

Ordinary least squares uses an intercept. The forest uses 48 trees, maximum depth 14, at least 12 examples per leaf and 80% of features per split. Histogram gradient boosting uses 160 boosting iterations, learning rate 0.08, up to 31 leaves and no early stopping. Both tree models use seed 446. Hyperparameters were held fixed across sets.

## Validation MAE (MW)

Lower values indicate smaller average absolute errors.

| Feature set | Linear regression | Random forest | Histogram gradient boosting |
|---|---:|---:|---:|
| Calendar only | 1,299.1 | 974.5 | 965.5 |
| Recent load | 979.7 | 1,001.7 | 993.9 |
| Recent load + 7-day history | 903.9 | 883.0 | 873.3 |
| Recent load + 7- and 28-day history | 892.4 | 851.4 | 853.4 |
| Load history + calendar | 808.9 | 751.3 | 764.2 |

Previous-week same-hour reference on the same 8,784 hours: **1,228.8 MW MAE**.

## Test MAE (MW)

Lower values indicate smaller average absolute errors.

| Feature set | Linear regression | Random forest | Histogram gradient boosting |
|---|---:|---:|---:|
| Calendar only | 1,676.1 | 1,395.4 | 1,369.1 |
| Recent load | 990.4 | 1,104.4 | 1,087.7 |
| Recent load + 7-day history | 896.6 | 910.0 | 913.0 |
| Recent load + 7- and 28-day history | 905.5 | 928.8 | 940.4 |
| Load history + calendar | 830.1 | 864.6 | 848.1 |

Previous-week same-hour reference on the same 8,731 hours: **1,200.1 MW MAE**.

## Interpretation

Adding calendar inputs to the full demand history reduced validation and test MAE for each model. Extending seven days of history to 28 improved validation MAE for each model, while test MAE increased for all three. The selected random forest had its largest seasonal test MAE in summer (1,495.9 MW). Its MAE during high-demand test hours was 1,391.9 MW. High demand is defined by the training period's 90th percentile, 18,581 MW.

The metrics file gives MAE and RMSE in MW, MAPE in percent, and the number of scored hours for each model, feature set, period and subset. Weather forecasts require a separate issue-time and coverage audit before the paired temperature experiment. [Complete metrics](metrics.csv) · [Run manifest](experiment.json)

## Validation follow-up: isolated features, omitted groups and objectives

Each of the three model families received 17 fresh fits: eight groups individually, the full set, and the full set minus each group. The full fits reproduced the original validation MAEs. A group-only fit receives exactly its named columns, including when that means it has no hour-of-day input. Removing the latest completed day's HE24 increased validation MAE by 79–111 MW; removing the exact weekly lag changed it by less than 3 MW. The weekly-window group helped random forest by 11 MW in the full configuration, while removing it improved boosting by 6 MW. These are conditional effects from one validation year; neighboring windows share information. [All 51 fits and exact column lists](validation_ablation.csv)

With features held fixed, weighting the highest-demand training hours threefold reduced gradient boosting's high-demand summer MAE from 1,517 to 1,317 MW, while all-hour MAE changed from 764 to 766 MW. An upper-quantile forecast reduced high-demand summer MAE further to 952 MW, with all-hour MAE rising to 894 MW and an average all-hour overforecast of 610 MW. High demand used the original training threshold of 18,581 MW. Both follow-ups use the original 52,560 training and 8,784 validation hours; all metrics in this section are from 2024. [Objective comparison](validation_losses.csv)
