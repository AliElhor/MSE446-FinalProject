# IESO provincial hourly demand audit

**All 24 official annual files for 2002–2025 passed checksum and schema checks.** They contain 207,503 distinct hourly observations from May 1, 2002 through December 31, 2025. The only missing hour inside that span is May 1, 2025 HE1.

| Period | Observations | Coverage |
|---|---:|---|
| 2002 | 5,880 | Every hour from May 1 HE1 through Dec 31 HE24. January–April precedes this archive. |
| 2003–2024 | 192,864 | All 22 calendar years are complete, including all six leap days. |
| 2025 | 8,759 | One missing hour out of 8,760 expected. |

## Evidence and access

The downloader retrieved one annual CSV per year from IESO on November 26, 2026 between 03:58:58 and 03:59:09 UTC. Each saved file matched the SHA-256 in its retrieval record. A second audit reproduced the original JSON byte for byte. The official snapshots are the source for the findings below. IESO publishes the data under website terms covering use, reproduction and attribution. [Official retrieval manifest](official_audit_sources.json) · [IESO archive](https://reports-public.ieso.ca/public/Demand/) · [Terms of Use](https://ieso.ca/Terms-of-Use)

### Which annual file to download

Use `PUB_Demand_YYYY.csv` once per year. IESO defines a dated filename without a version suffix as a link to the latest issue for that reporting period. The undated `PUB_Demand.csv` points to the latest issue overall. A suffix such as `_v396` identifies one particular issue. The directory lists both 2025 names at January 31, 2026, 07:31, consistent with the annual link pointing to version 396. The issue number alone does not identify which observations changed. [IESO report retrieval guide](https://ieso.ca/-/media/Files/IESO/Document-Library/training/QT-Retrieving-Reports-via-IESO-Reports-Site.pdf) · [Demand archive](https://reports-public.ieso.ca/public/Demand/)

## Schema, coverage and values

All 24 files have a three-line preamble identifying the report, creation time and year. Line four has the same ordered fields in all 24 files. The parser keeps the raw header and preamble, reads fields as text, validates column names and widths, then parses dates, integer hour labels and finite numeric demand values.

| Column | Observed representation and use |
|---|---|
| Date | ISO calendar date identifying the market day |
| Hour | Integer hour ending from 1 through 24 |
| Market Demand | Numeric MW, separate market-wide series |
| Ontario Demand | Numeric MW, observed provincial hourly series |

Across all 24 snapshots, the audit found zero exact duplicate records, repeated timestamps, backwards timestamps, malformed-width rows, invalid date/hour labels or null fields. Both demand columns contained finite positive values throughout. January through April 2002 falls outside that file's coverage. IESO lists a separate historical product through April 30, 2002. [IESO data directory](https://www.ieso.ca/power-data/data-directory)

In 2025 the sequence goes directly from April 30 HE24 (13,795 MW) to May 1 HE2 (12,352 MW). The official file confirms this gap. Preserve it as missing. The reason for the gap is unresolved.

The audit flags absolute changes of at least 2,500 MW between consecutive distinct, unambiguous hours and values beyond three interquartile ranges below Q1 or above Q3 of the same file's Ontario demand. Six hourly changes met the jump threshold. The largest was a 17,012 MW drop on August 14, 2003 at HE16, followed by another 4,609 MW drop at HE17. The other flags occurred on January 30, 2006 (HE8, +2,831 MW), July 31, 2007 (HE3, −3,308 MW) and August 10, 2016 (HE14, −3,363 MW and HE15, +3,942 MW). Five observations fell outside their annual level fences, all on August 14, 2003 at HE17–HE21. These flags identify observations for review. No values were edited. The 2024 maximum of 23,852 MW at June 19 HE17 independently matches IESO's published annual peak. [IESO renewed market update, slide 24](https://ieso.ca/-/media/Files/IESO/Document-Library/engage/renewed-market/rmo-20250821-presentation-renewed-market-update.pdf)

## Hour ending and daylight saving

The source rows give a date and hour label without an offset. IESO describes market EST as UTC−05:00 year-round. The audit interprets each interval start as fixed-EST midnight on the report date plus HE minus one hours. HE24 on December 31 therefore ends at 05:00 UTC on January 1. Retain the source key and use timezone-aware UTC starts and exclusive ends for future joins. [IESO time convention, footnote 19](https://www.ieso.ca/-/media/Files/IESO/Document-Library/engage/tdwg/TDWG-20250527-Deliverable-A-T-D-Coordination-Protocols.pdf)

| Year | Toronto spring change / distinct market hours | Toronto fall change / distinct market hours |
|---|---|---|
| 2002 | Apr 7 / outside file coverage | Oct 27 / 24 |
| 2024 | Mar 10 / 24 | Nov 3 / 24 |
| 2025 | Mar 9 / 24 | Nov 2 / 24 |

All 47 covered transition dates contain HE1 through HE24 exactly once. This supports the fixed-EST interpretation. Converting interval starts to Toronto civil time produces a skipped spring clock hour and a repeated fall clock hour with different offsets. Localizing the raw labels directly to Toronto civil time would introduce ambiguity.

## Reproduction and open decisions

The [acquisition instructions](../legacy/README.md) give the download and audit commands; the [project README](../README.md) describes the tests. The JSON output contains every flagged location. Use the official manifest to identify this dataset when comparing future releases. Review flagged hours in context before deciding how to use them. A per-row publication time remains unknown. The [decision log](DECISIONS.md) records noon fixed EST as the agreed day-ahead cutoff.

### Morning demand availability at the noon cutoff

IESO documents provincial demand in the five-minute Real-time Constrained Totals report during the original training period and in the current Realtime Totals report. The current public directory lists a 30-day range for these real-time totals and links its historical hourly series separately. The ICI demand directory also lists older base-period files, but the retained historical versions postdate the covered mornings. These sources establish an official intraday signal; they do not verify a multi-year collection of the values actually published before each noon. Averaging dispatch-interval demand also requires a quantitative comparison to the hourly series. Defer the morning feature pending archived, timestamped publications. [2022 IESO description, slide 16](https://www.ieso.ca/-/media/Files/IESO/Document-Library/engage/ici/ici-20220503-presentation.pdf#page=16) · [Realtime Totals specification](https://reports-public.ieso.ca/docrefs/helpfile/RealtimeTotals_h1.pdf) · [Public report ranges](https://www.ieso.ca/Power-Data/Data-Directory) · [ICI directory](https://reports-public.ieso.ca/public/ICIDemand/)
