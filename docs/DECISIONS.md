# Audit decisions

**Adopted for this audit, November 25, 2026.** Compare one snapshot per selected year. Preserve source bytes, metadata, market date and hour ending. Evaluate provincial load using `Ontario Demand` in MW. Keep `Market Demand` as a separate field. Use fixed EST (UTC−05:00) for interval arithmetic and convert the resulting instants to Toronto civil time only when needed. The [audit report](data_audit.md) gives the evidence and remaining verification work.

**Forecast convention adopted December 1, 2026.** Issue all 24 forecasts at 12:00 fixed EST (17:00 UTC) on market date D. Predict the average Ontario demand in each one-hour interval of market date D+1. HE1 covers [00:00, 01:00) and HE24 covers [23:00, next midnight). This provides 12 to 35 hours of lead time to interval starts and 24 targets every day. During daylight saving, issuance occurs at 13:00 Toronto civil time and the target market day begins at 01:00 civil time. Noon is a reproducible study cutoff. Its suitability for operational scheduling remains an open question.

**Availability evidence required before feature work.** Keep observation interval, source publication or revision time, local retrieval time, forecast issue time and target valid interval separate. All future feature inputs must have a documented availability time at or before that single issue instant. An annual snapshot records historical observations retrospectively. Its creation timestamp cannot establish when an individual measurement first became available. IESO describes a separate real-time report with five-minute Ontario demand. The annual files have no per-row release timestamps. Before using same-day demand, verify when the chosen source published it and how its values relate to the annual series. [IESO real-time demand reports](https://www.ieso.ca/power-data/demand-overview/real-time-demand-reports)

**First benchmark check.** For each of the 8,784 market hours in 2024, use Ontario demand for the same hour ending seven calendar days earlier, including December 2023 history. On the audited annual values this gives MAE 1,228.75 MW, RMSE 1,705.71 MW and MAPE 7.53%. This is an exploratory calculation using retrospective values. The exact versions available at each historical issuance remain unverified. Evaluation periods for formal model comparison are still open.

**Target table.** Each covered market date has 24 scheduled targets sharing the preceding day's noon issue time. The May 1, 2025 HE1 row retains its timestamps and has a blank outcome. Keep this row when constructing time-based lags and exclude it from metrics. Join lags by timestamps so a missing observation cannot shift later predictions by one row.

**Planned feature comparisons.** Use the previous-week same-hour rule as a reference. With a common regression method, compare a latest-available-load input, 7-day and 28-day load windows, and the addition of calendar inputs (target hour, weekday, Ontario holidays and season). Align history windows to the forecast issue time and require that each contributing observation was available by noon. Compare archived target-hour forecast temperature against the same model with the same history and calendar inputs. Verify release times and coverage before selecting the weather evaluation dates.

Split by whole forecast days in chronological order and fit preprocessing on training days only. Compare paired experiments on identical eligible hours, reporting their count, coverage and excluded observations alongside MAE, RMSE and MAPE. Choose the validation and final test dates before tuning. The previously explored 2024 benchmark can inform development.

**First parallel model comparison, December 1, 2026.** Use the six recent calendar years 2018–2023 for fitting, ending with December 30, 2023 so every training outcome interval has ended before the first validation issuance at noon on December 31. Use market dates in 2024 for model selection by MAE and 2025 for held-out reporting. Keep model settings fixed across feature sets and use the same training fit on both evaluation periods. Earlier demand records supply lag history. Use the scikit-learn histogram implementation of gradient boosting, alongside ordinary least squares and random forest.

**Historical load availability assumption.** Use demand intervals ending no later than midnight at the start of the issue day, twelve hours before issuance. This is a retrospective experiment using final archived values. Release delays and revisions at historical issue times remain unverified. The calendar-only set is computable at issue time. Weather is a separate matched-period comparison pending an audit of archived forecast runs. Full feature definitions, coverage and scores are in the [experiment report](../results/demand_calendar/report.md).

**December 2, 2026 — inputs and objective for subsequent experiments.** Use `CURRENT_LOAD_CALENDAR` from `forecasting/build_features.py` as the demand/calendar control. It retains both same-hour summary windows, the annual and weekly circles, and the weekend flag. Drop the exact weekly lag because its incremental effect on 2024 MAE was small across all three models. Retain previous-week persistence as a benchmark and the original configurations for reproduction. Use unweighted squared error for the primary weather comparison and monitor summer and high-demand errors.

**December 4, 2026 — regional weather.** Adopt histogram gradient boosting with separate heating and cooling degrees around 18°C for Toronto, Ottawa and London as the hourly reference. Selection used 2024 all-hour MAE. Matching on all three forecasts costs zero additional hours relative to Toronto, so no partial-city imputation is needed for this archive. All-city gaps remain excluded from these matched scores.

**Summer heat history.** Advance six forecast heat-history inputs for the primary hourly-MAE objective. Preserve the three-city reference for peak comparison because it had lower summer daily peak MAE. Use 2024 for development and keep 2025 as previously inspected follow-up.

**Heat-history ablation.** Keep both groups for the all-hour forecast and overnight minima alone as the summer comparator. Carry both fixed specifications into the 2025 follow-up using the original training period. [Validation comparison](../results/summer_peaks/heat_history.csv)

**Selected weather configuration.** Use both heat-history groups going forward. The overnight-only fit remains a documented ablation result. [Matched validation results](../results/summer_peaks/heat_history.csv)

**Recent demand.** Retain the same-hour reading from the last complete market day alongside both weather-history groups. It modestly improved the primary 2024 metric without reducing coverage. [Recent demand comparison](../results/summer_peaks/recent_demand.csv)

**Ordered load windows and follow-up.** Keep the validation-selected single same-hour lag for reporting. Adding six older same-hour readings or the rest of the previous complete day's hourly profile did not improve 2024 all-hour MAE. The single lag's annual benefit did not repeat in 2025. [Matched results](../results/load_windows/metrics.csv)

**Defer humidity for the main forecast.** No usable GFS dew point or relative humidity has been verified in the 2021–2023 training period. The three-city July probes found temperature throughout. Keep the validation-selected feature set and close the proposed shorter-period humidity comparison for this milestone. Revisit if a forecast archive covers the original training years or enough later seasons accumulate.

**MLP validation comparison.** Advance the nine-epoch MLP with the selected features to a 2025 follow-up alongside boosting. Its 2024 gain was concentrated in summer. [Matched scores](../results/mlp/metrics.csv)

**MLP follow-up.** Report the small MLP as the leading tested model and boosted trees as its matched comparator. Both years favor the MLP on all-hour and summer hourly MAE, with the larger gain in summer. [2025 results](../results/mlp/follow_up_metrics.csv)

**MLP capacity.** Keep 64–32 as the reference under all-hour 2024 MAE. Record the three-layer model's summer peak improvement as a secondary validation finding.

**Morning load and MLP duration.** Defer intraday load until as-published historical values can be established. Retain the original early-stopping choices after the 50-epoch internal check.

**Daily target extension.** Keep the hourly task as primary. A direct daily fit won the 2025 follow-up but lost on 2024 validation against averaging the existing hourly forecasts. Daily energy and mean load are equivalent up to a factor of 24 on complete fixed-EST market days. [Comparison](../results/daily/metrics.csv)

**Next geographic test.** Retain hourly training and report daily averages of the hourly predictions as a secondary output. Close the industrial-load and nuclear-capability proposals because their timing or relevance is a poor fit for this milestone. Test Sudbury alone as a fourth forecast location.

**Sudbury selected.** Use Toronto, Ottawa, London and Sudbury in the hourly MLP. The fourth city improved the primary 2024 MAE with equal coverage and the improvement repeated in 2025. Earlier daily aggregation and peak results describe the three-city configuration. [Matched scores](../results/sudbury/test_metrics.csv)

**Weather geography after Windsor.** Retain Toronto, Ottawa, London and Sudbury. The fifth city increased mean 2024 validation MAE across the three paired seeds on identical hours. [Windsor comparison](../results/windsor/validation_metrics.csv)

**Submission workflow.** Materialize the feature set once from pinned annual IESO CSVs and a consolidated five-city forecast CSV. Training and evaluation share the ordered manifest. The default is the selected four-city hourly MLP with the original nine-epoch fit and chronological splits. Acquisition utilities live in legacy and the paired experiments are indexed separately. [Reproduction instructions](../README.md)
