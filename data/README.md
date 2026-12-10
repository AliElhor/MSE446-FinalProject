# Forecast inputs

| Dataset | Local files | Units and coverage |
|---|---|---|
| IESO Hourly Demand Report | `raw/official/YYYY/PUB_Demand_YYYY.csv` and `source.json` | Annual snapshots for 2002–2025; 2002 starts May 1. The target is Ontario Demand in MW. Hour ending 1 means 00:00–01:00 fixed EST. |
| Open-Meteo GFS day-2 forecasts | `weather/gfs_day2.csv` and `weather/sources.json` | UTC valid hours and five city temperatures in °C. March 1, 2021 through January 1, 2026 inclusive: 42,432 timestamps. Blank cells mean no forecast was available. |

Both datasets are included. The final pipeline checks their SHA-256 hashes before use. The demand hashes are in [the audit manifest](../docs/official_audit_sources.json). The weather manifest records the monthly request URLs, coordinates, model, lead time, retrieval times, checksums and missing counts.

Keep the source CSVs unchanged, including their line endings. IESO files from 2002–2017 use CRLF; those from 2018–2025 and the weather CSV use LF. The repository's `.gitattributes` sets these endings on checkout.

`data/processed/` is generated locally and is not tracked. The original monthly weather JSON cache is also not tracked. The [legacy tools](../legacy/README.md) can download it and rebuild the weather CSV, but provider revisions may change the results.

Sources and terms: [IESO demand archive](https://reports-public.ieso.ca/public/Demand/), [IESO Terms of Use](https://ieso.ca/Terms-of-Use), [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), [Open-Meteo terms and attribution](https://open-meteo.com/en/terms).
