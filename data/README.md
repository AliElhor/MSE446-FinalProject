# Forecast inputs

All inputs needed by the final model and retained comparisons are included. After installing the Python packages, these runs work offline.

| Dataset | Files | Coverage |
|---|---|---|
| IESO hourly demand | `raw/official/YYYY/PUB_Demand_YYYY.csv` and each year's `source.json` | 2017–2025; Ontario Demand in MW. Hour ending 1 means 00:00–01:00 fixed EST. |
| Open-Meteo GFS day-2 forecasts | `weather/gfs_day2.csv` and `weather/sources.json` | March 1, 2021 through January 1, 2026 inclusive; 42,432 UTC valid hours and five city temperatures in °C. |

The earliest comparison trains from January 2018. The 2017 file supplies its 7-day and 28-day demand history. The final model trains from March 2021. Earlier demand snapshots and download utilities remain on `codex/clear-comments-and-run-docs`.

The demand files contain 78,887 observations. May 1, 2025 HE1 is missing; preparation keeps that scheduled hour with a blank observation. Blank weather cells also remain missing. No values are filled in for training or scoring.

The pipeline verifies the source CSVs against [the demand manifest](../docs/official_audit_sources.json) and the weather manifest. Source records include URLs, retrieval times and SHA-256 hashes. Keep the CSV bytes unchanged. Git attributes prevent line-ending conversion so checked-out files and submission archives preserve the recorded hashes.

`data/processed/` is generated locally and is not included in the submission archive. It contains feature tables, manifests and intermediate experiment predictions.

Sources: [IESO demand archive](https://reports-public.ieso.ca/public/Demand/), [IESO Terms of Use](https://ieso.ca/Terms-of-Use), [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), [Open-Meteo terms and attribution](https://open-meteo.com/en/terms).
