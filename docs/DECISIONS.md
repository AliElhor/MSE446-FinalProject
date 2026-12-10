# Model and data decisions

This log records how the project reached the final four-city MLP. Early entries describe choices made at that stage, including the initial plan to hold out 2025. We later inspected 2025 repeatedly, so the final report treats it as a follow-up year.

## Data and forecast timing

**November 25, 2026 — source data.** Use one official snapshot per year and preserve its bytes, retrieval details, market date and hour ending. Predict `Ontario Demand` in MW; keep `Market Demand` as a separate series. Use fixed EST (UTC−05:00) for interval calculations. See [the data audit](data_audit.md).

**December 1, 2026 — forecast cutoff.** Issue all 24 hourly forecasts at noon fixed EST on day D for market day D+1. HE1 covers 00:00–01:00 and HE24 covers 23:00–midnight. This gives 12–35 hours of lead time to interval starts. During daylight saving time, noon fixed EST is 13:00 Toronto civil time. We chose noon as a consistent study cutoff; its suitability for operational scheduling remains unverified.

Use demand intervals ending by midnight at the start of the issue day, twelve hours before issuance. Annual snapshots contain final values but no per-row publication or revision times. Their file creation times cannot establish when each reading became available. Same-day demand therefore needs separate evidence before we use it. [IESO real-time demand reports](https://www.ieso.ca/power-data/demand-overview/real-time-demand-reports)

Keep all 24 target rows per market day, including the missing May 1, 2025 HE1 observation. Build lags by timestamp before removing missing rows. Fit preprocessing on training data only and compare models on the same eligible hours.

## Demand and calendar models

The first benchmark copied demand from the same hour seven days earlier. Across all 8,784 hours of 2024, it gave MAE 1,228.75 MW, RMSE 1,705.71 MW and MAPE 7.53%. This used final archived values; the versions available at each historical issue time remain unknown.

**December 1, 2026 — first model comparison.** Train on January 1, 2018 through December 30, 2023. Ending on December 30 keeps every training outcome before the first validation issuance at noon on December 31. Use 2024 MAE for model selection and, initially, reserve 2025 for reporting. Earlier years supply lag history.

Compare linear regression, random forest and histogram gradient boosting with fixed settings across feature sets. Test the latest complete day's demand, 7-day and 28-day same-hour summaries, then calendar inputs. Weather requires a separate coverage check. [Demand/calendar report](../results/demand_calendar/report.md)

**December 2, 2026 — later comparisons.** Use `CURRENT_LOAD_CALENDAR` from `forecasting/build_features.py` as the common demand/calendar input set. It keeps the hour, weekday and annual cycles, weekend and holiday flags, latest load and both summary windows. Drop the exact weekly lag as an input because its effect on 2024 MAE was small across all three models. Keep it as the benchmark. Use ordinary squared error for the main weather comparison and report summer and high-demand errors separately.

## Weather and recent demand

**December 4, 2026 — regional weather.** Select histogram gradient boosting with separate heating and cooling degrees around 18°C for Toronto, Ottawa and London, using 2024 all-hour MAE. Requiring all three cities loses no hours compared with Toronto alone. Exclude hours where all cities are missing. [Regional scores](../results/regional_weather/metrics.csv)

**Heat history.** Keep overnight minimum temperature and the preceding 24-hour mean cooling degrees for each city: six extra inputs in the three-city model. Together they improved hourly MAE. The original regional model had lower summer daily peak MAE, and overnight minima alone were also useful for summer comparison. Keep those results alongside the selected configuration. [Heat-history comparison](../results/summer_peaks/heat_history.csv)

**Recent demand.** Add the target hour's demand from the last complete market day. It modestly improved 2024 MAE without losing coverage. Adding six older same-hour readings or the rest of the previous day's profile did not improve the main validation metric. The single lag's annual benefit did not repeat in 2025. [Recent-demand comparison](../results/summer_peaks/recent_demand.csv), [load-window comparison](../results/load_windows/metrics.csv)

**Humidity.** We did not find verified GFS dew point or relative humidity coverage for the original 2021–2023 training period. The three-city July checks did find temperature. Leave humidity out unless a suitable archive becomes available or enough later seasons accumulate.

**Morning demand.** Leave intraday demand out until archived publications establish what was available before each historical noon. A current real-time signal does not establish historical availability. See [the availability audit](data_audit.md#morning-demand-availability-at-the-noon-cutoff).

## Neural networks

The nine-epoch MLP improved 2024 all-hour MAE over boosting, mainly through summer gains. It also had lower all-hour and summer hourly MAE in the 2025 follow-up, with the larger gain in summer. [Validation](../results/mlp/metrics.csv), [follow-up](../results/mlp/follow_up_metrics.csv)

Keep the 64–32 network based on 2024 all-hour MAE. The larger three-layer network improved summer peak error, but that was a secondary result. The 50-epoch internal check did not change the original training-duration choices.

## Daily targets and more cities

**Daily forecasts.** Keep hourly forecasting as the main task. Direct daily regression beat averages of hourly predictions in 2025 but lost in 2024. Report daily averages as a secondary result. For complete fixed-EST days, daily energy in MWh is 24 times mean load in MW. These comparisons used the three-city model. [Daily results](../results/daily/metrics.csv)

**Additional inputs.** Set aside industrial-load and nuclear-capability inputs because of their timing or relevance to this forecast. Test Sudbury as a fourth weather location.

**Sudbury.** Keep Toronto, Ottawa, London and Sudbury. Adding Sudbury improved 2024 MAE with the same hour coverage, and the improvement repeated in 2025. Earlier daily and peak comparisons still describe the three-city model. [Sudbury results](../results/sudbury/test_metrics.csv)

**Windsor.** Keep four cities. Adding Windsor increased mean 2024 MAE across three paired seeds on the same hours. [Windsor results](../results/windsor/validation_metrics.csv)

## Final workflow

Prepare the selected features once from the included IESO and weather CSVs. Save their order and checksum so training and evaluation use the same inputs. The default is the four-city hourly MLP with nine epochs and chronological splits. Comparisons are grouped in `experiments/`. Download utilities and earlier source snapshots remain on `codex/clear-comments-and-run-docs`. [Run instructions](RUNNING.md)
