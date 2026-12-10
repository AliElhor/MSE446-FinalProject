# Data download and audit tools

The final pipeline uses bundled data and needs no downloads. These tools are for checking source files or retrieving new copies. Run them from the repository root in the [project environment](../docs/RUNNING.md#set-up).

## Audit the included demand files

This is an offline check.

**Bash or Zsh:**

```sh
python -m legacy.audit_ieso data/raw/official/*/*.csv --output data/processed/official-audit.json
```

**PowerShell:**

```powershell
$csvFiles = Get-ChildItem data/raw/official/*/*.csv | Select-Object -ExpandProperty FullName
python -m legacy.audit_ieso $csvFiles --output data/processed/official-audit.json
```

PowerShell needs the explicit file list because it does not expand the wildcard for Python. Inspect the generated JSON for missing hours, duplicates and flagged values. The command returning successfully does not mean there are no flagged observations. [Audit findings](../docs/data_audit.md)

## Download annual demand snapshots

**Bash or Zsh:**

```sh
python -m legacy.download_ieso {2002..2025}
```

**PowerShell:**

```powershell
python -m legacy.download_ieso (2002..2025)
```

Existing files are checked against their source records and reused. To retrieve a separate copy for comparison, choose a different root:

```sh
python -m legacy.download_ieso 2025 --root data/raw/recheck
```

This writes `data/raw/recheck/official/2025/`. It does not change the pipeline's input path. Fresh downloads may differ from the bundled snapshots; compare them before changing the data or audit manifest.

## Rebuild the weather CSV

```sh
python -m legacy.export_weather
```

This reads or downloads monthly GFS day-2 forecasts for five cities, checks their timestamps and units, then replaces `data/weather/gfs_day2.csv` and `data/weather/sources.json`. The JSON cache is stored under `data/raw/weather/`. A fresh clone has the combined CSV but not that cache, so this command normally needs network access and many API requests.

Use the bundled CSV to reproduce the recorded model. Rebuilding it can pick up provider revisions and writes a new source record.

## Original Toronto checks

- `python -m legacy.download_weather` downloads only the Toronto monthly cache.
- `python -m legacy.retry_weather` retries the two recorded Toronto gaps. It needs `experiments.prepare_history` first, and `experiments.train_weather` if recovered values trigger a comparison with the original fit. It writes a dated `results/weather_retry_.../` folder and does not replace the bundled weather CSV.
