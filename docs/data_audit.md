# Demand data and timing

The submission includes nine annual IESO snapshots for 2017–2025. Each has a matching retrieval record and checksum in [official_audit_sources.json](official_audit_sources.json). Together they contain 78,887 distinct observations: every scheduled hour except May 1, 2025 HE1.

The original audit covered 2002–2025. Its acquisition tools and older snapshots remain on `codex/clear-comments-and-run-docs`. The submission keeps the data needed by the earliest retained training period, which starts in January 2018, plus a year of lag history.

## Source format

Each CSV has three metadata lines followed by `Date`, `Hour`, `Market Demand` and `Ontario Demand`. The forecasting target is Ontario Demand in MW. The original audit found no repeated timestamps, malformed rows or null demand values in the included snapshots. The missing 2025 interval is absent from the source, so the target builder inserts its place on the hourly grid with a blank outcome.

The annual files were retrieved on November 26, 2026. Keep their original bytes, including line endings. The pipeline and snapshot tests check their hashes before use. [IESO demand archive](https://reports-public.ieso.ca/public/Demand/), [Terms of Use](https://ieso.ca/Terms-of-Use)

## Hour ending and daylight saving

IESO market dates use fixed EST (UTC−05:00) throughout the year. HE1 starts at 00:00 and HE24 starts at 23:00. Every market day has 24 intervals, including Toronto's daylight-saving transitions. The pipeline converts these intervals to UTC for joins. [IESO time convention, footnote 19](https://www.ieso.ca/-/media/Files/IESO/Document-Library/engage/tdwg/TDWG-20250527-Deliverable-A-T-D-Coordination-Protocols.pdf)

All forecasts for day D+1 are issued at noon fixed EST on day D. Demand history stops at midnight at the start of D. This avoids using later observations in the feature windows.

## Morning demand availability at the noon cutoff

Annual reports contain final values and do not record each observation's publication or revision time. Real-time IESO reports establish that an intraday signal exists, but they do not establish the exact historical values available before each noon in this study. The project therefore excludes same-day demand. [IESO real-time demand reports](https://www.ieso.ca/power-data/demand-overview/real-time-demand-reports)

Archived weather inputs use a nominal 48-hour lead. Their actual publication times also remain unverified. These are limitations of the historical replay, not claims of operational availability.

Run `python -m unittest discover -s tests -v` for source-integrity and timing checks. See [the decision log](DECISIONS.md) for model choices and [the run guide](RUNNING.md) for reproduction.
