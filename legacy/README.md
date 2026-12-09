# Original acquisition and audit utilities

The final forecast reads the bundled data offline. For provenance work, these commands run from the repository root in the project environment:

```sh
python -m legacy.download_ieso {2002..2025}
python -m legacy.audit_ieso data/raw/official/*/*.csv --output data/processed/official-audit.json
python -m legacy.export_weather
```

The year-list syntax is for Bash and Zsh. Existing IESO and weather snapshots are verified on reuse. The weather exporter reads or retrieves monthly GFS day-2 JSON responses, validates their UTC grids and units, and writes the five-city CSV and provenance manifest into data/weather. Review any regenerated snapshot differences before adopting them. The original Toronto download and gap retry utilities are retained for the historical weather audit.
