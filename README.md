# Ontario hourly demand audit

The MSE 446 project starts with observed provincial electricity demand. The first milestone audits annual IESO reports. Read [the findings](docs/data_audit.md) and [the agreed forecast convention](docs/DECISIONS.md).

## Reproduce the audit

Run from the repository root. The tested interpreter is CPython 3.8.10. The dependency file pins pandas, its dependencies, and timezone data. Tests use the Python standard library.

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.download_ieso {2002..2025}
python -m src.audit_ieso data/raw/official/*/*.csv --output data/processed/official-audit.json
```

The year range uses Bash or Zsh brace expansion. The [official retrieval manifest](docs/official_audit_sources.json) identifies the exact snapshots used for the findings. Existing downloads can be audited offline.

## Files and output

- `src/download_ieso.py` saves each complete response and its provenance in `data/raw/official/<year>/`. A repeat run verifies the saved snapshot. Use `--root` with a fresh directory to retrieve a later revision.
- `src/audit_ieso.py` reads annual CSVs, including versioned filenames. Each file gets a separate result so two revisions cannot double the apparent demand history. The JSON groups identical ordered headers across files and gives missing-hour ranges, issue locations and MW statistics. Row references are one-based CSV file line numbers, including the preamble. An absent issue category means zero recorded instances for a successfully parsed file.
- `tests/` exercises the parser and downloader with synthetic inputs offline. Raw files and generated reports are ignored by Git.

A missing file, unreadable CSV, ambiguous header or integrity failure produces a per-file error and a nonzero audit exit status. Data-quality flags are findings in the JSON and permit the audit to finish. For a manual download, pass its original annual filename to the auditor and retain its URL, retrieval time and checksum alongside it.

## Build the day-ahead target table

Run `python -m src.build_targets` from the repository root after downloading the audited years. The command verifies each input against the official manifest and writes `data/processed/targets.csv`. Each row contains the shared forecast issue time, IESO market date and hour ending, inclusive interval start, exclusive interval end, and observed Ontario demand in MW. Timestamp columns use UTC. A blank demand cell marks an unavailable outcome and is excluded from scoring.

## Reproduce the demand and calendar experiments

After building the targets and installing the pinned requirements, run:

```sh
python -m unittest discover -s tests -v
python -m src.train --workers 3
```

The command fits 15 models in parallel batches of up to three. The [experiment report](results/demand_calendar/report.md) describes every feature set, split and score. The [run manifest](results/demand_calendar/experiment.json) records the target checksum, ordered feature names, parameters and coverage. Fitted scikit-learn estimators are in `models/demand_calendar/`, named by model and feature set. Pass the corresponding ordered columns from the manifest to an estimator's `predict` method.

The `data/processed/` directory contains `demand_calendar_features.csv.gz` (all scheduled split rows, actuals, split and candidate inputs) and `demand_calendar_predictions.csv.gz` (matched validation and test rows, actuals and one MW prediction column per model/feature set or benchmark). Use the manifest's feature lists to select model inputs. The actual-demand column is the outcome.

For exact inference replay from the exported feature CSV, load it with `pd.read_csv(path, float_precision="round_trip")`. The default CSV float parser can round a cyclic input across a learned tree threshold. All 15 saved estimators reproduced the exported predictions with round-trip parsing.

Run `python -m src.ablate` to reproduce the [2024 validation feature-group ablation](results/demand_calendar/validation_ablation.csv). For each estimator, “Only” fits exactly the named group, “Omit” drops it from the full feature set, and “Full” reproduces the reference configuration. Positive `mae_minus_full_mw` means higher validation error. Every row lists the exact input columns.

Run `python -m src.compare_losses` for the [validation objective comparison](results/demand_calendar/validation_losses.csv). This uses the full load-history and calendar inputs. The 3× weight applies to training outcomes at or above the training 90th percentile. The 0.80 quantile fit estimates an upper demand forecast. Bias is prediction minus observation in MW.

The [presentation log](docs/PRESENTATION_LOG.md) summarizes the evidence behind each decision and identifies planned experiments. For subsequent experiments use `CURRENT_LOAD_CALENDAR`; the original training CLI reproduces the historical 15-fit study. Run `python -m src.compare_weekdays` for the validation comparison of cyclic and categorical weekday inputs after exact weekly-lag removal.

## Retrieve forecast temperatures for the weather audit

Run `.venv/bin/python -m src.download_weather` from the repository root on a connection that can resolve Open-Meteo. The command requests Toronto GFS 2 m temperature at the previous-day-2 offset in monthly UTC blocks from March 2021 through December 2025, plus January 1, 2026 UTC for the final market-day boundary. It saves responses, request URLs, checksums and retrieval times in `data/raw/weather/toronto_gfs_day2/`. Reruns verify completed blocks and resume. Each block reports null temperatures; incomplete or duplicate timestamp arrays raise an error. The requested span is a coverage check. The one-day browser sample and its limitations are recorded in the [presentation log](docs/PRESENTATION_LOG.md).

After downloading all blocks and running the original demand/calendar experiment, use `python -m src.train_weather` for the matched weather comparison. This verifies cached responses, joins valid UTC hours, excludes missing inputs and outcomes, and fits three from-scratch models per feature set. The separate degree terms are max(18 − T, 0) and max(T − 18, 0) in °C. Results and source provenance are in `results/weather/`, trained estimators in `models/weather/` and matched hourly predictions in `data/processed/weather_predictions.csv.gz`.

Run `.venv/bin/python -m src.retry_weather` to make fresh Open-Meteo requests for both gaps plus adjacent known hours. Retries use the original Toronto coordinates, GFS model, 48-hour lead and UTC timestamps. Each retry has its own timestamped directory. The command checks overlapping values, accepts only newly populated temperatures, and probes adjacent lead offsets for diagnosis when nulls persist. If any new values match eligible study hours, it repeats the nine fits and writes `comparison.csv` with original and rerun MAE on common hours, MAE on recovered hours and MAE on the expanded set.

Run `python -m src.compare_correction` after the matched weather experiment to compare its direct boosting predictions against a frozen 2018–2020 load/calendar model plus a boosting correction. Metrics and daily peak timing are in `results/correction/`.

Run `python -m src.compare_cities --audit-only` on a connection that can reach Open-Meteo to download and verify Ottawa and London alongside the cached Toronto forecasts. The audit resumes completed monthly blocks. It writes timestamp-level differences to `city_hour_mismatches.csv` and eligible-hour counts by split to `coverage.csv`. Omitting the flag also runs training. Full results go to `results/regional_weather/`.

With the regional predictions and weather archive in place, run `python -m src.audit_peaks` followed by `python -m src.compare_heat_history` to reproduce the 2024 validation peak audit and matched heat-history comparison in `results/summer_peaks/`. To regenerate the example chart, run `python -m src.plot_summer_peaks` with matplotlib 3.7.3 installed.
# MSE446-FinalProject
