# Forecast inputs

| Dataset | Local files | Units and coverage |
|---|---|---|
| IESO Hourly Demand Report | `raw/official/YYYY/PUB_Demand_YYYY.csv` and its `source.json` | 2002–2025 annual snapshots. The target is Ontario Demand in MW. Hour ending 1 denotes 00:00–01:00 fixed EST. |
| Open-Meteo GFS day-2 forecasts | `weather/gfs_day2.csv` and `weather/sources.json` | One UTC valid timestamp and five city temperatures in °C. March 1, 2021 through January 1, 2026 inclusive, 42,432 timestamps. Blank cells preserve unavailable forecasts. |

The weather CSV consolidates the numeric values from the original monthly Open-Meteo JSON responses. The weather manifest records the exact URLs (including coordinates, model and lead), retrieval times, raw response checksums, missing counts and consolidated CSV checksum. The IESO stage checks each CSV against the pinned [audit manifest](../docs/official_audit_sources.json).

The `processed/` folder is generated locally. The original weather JSON cache lives under `raw/weather/` and can be reconstructed with `python -m legacy.export_weather`. A fresh download may reflect later provider revisions. Raw snapshots already on disk are validated before reuse.

Sources and terms: [Independent Electricity System Operator demand archive](https://reports-public.ieso.ca/public/Demand/), [IESO Terms of Use](https://ieso.ca/Terms-of-Use), [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), [Open-Meteo terms and attribution](https://open-meteo.com/en/terms).
