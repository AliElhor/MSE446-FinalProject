"""Audit each annual demand snapshot independently and compare its ordered CSV header."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

import pandas as pd
import pytz

from forecasting.common import EST, HOUR, start_time
TORONTO = pytz.timezone("America/Toronto")
COLUMNS = ["Date", "Hour", "Market Demand", "Ontario Demand"]
NULL = {"", "na", "n/a", "null", "nan"}


def timeline(year, hours):
    """Compare unique interval starts with the source year's fixed-EST hour grid."""
    current = datetime(year, 1, 1, tzinfo=EST)
    stop = current.replace(year=year + 1)
    missing_ranges, transitions = [], {}
    missing_start = None
    while current < stop:
        if current not in hours and missing_start is None:
            missing_start = current
        if current in hours and missing_start is not None:
            missing_ranges.append((missing_start, current))
            missing_start = None
        if current.hour == 0:
            tomorrow = current + timedelta(days=1)
            if current.astimezone(TORONTO).utcoffset() != tomorrow.astimezone(TORONTO).utcoffset():
                counts = [len(hours.get(current + i * HOUR, [])) for i in range(24)]
                transitions[str(current.date())] = dict(rows=sum(counts), unique_hours=sum(n > 0 for n in counts),
                    missing_he=[i for i, n in enumerate(counts, 1) if n == 0],
                    repeated_he=[i for i, n in enumerate(counts, 1) if n > 1])
        current += HOUR
    if missing_start is not None:
        missing_ranges.append((missing_start, stop))
    first, last = (min(hours), max(hours)) if hours else (None, None)
    gaps = [dict(start=a.isoformat(), end_exclusive=b.isoformat(), hours=(b-a)//HOUR)
            for a, b in missing_ranges]
    return dict(first_start=first.isoformat() if hours else None, last_start=last.isoformat() if hours else None,
                missing_full_year=sum(g["hours"] for g in gaps),
                missing_inside_span=((last-first)//HOUR + 1 - len(hours)) if hours else None,
                gaps=gaps, toronto_transition_market_days=transitions)


def audit(path):
    match = re.fullmatch(r"PUB_Demand_(\d{4})(?:_v\d+)?\.csv", path.name)
    if not match:
        raise ValueError("expected an annual PUB_Demand_YYYY[_vN].csv filename")
    year = int(match[1])
    digest = sha256(path.read_bytes()).hexdigest()
    report = dict(file=str(path), year=year, sha256=digest)
    provenance = path.parent / "source.json"
    if provenance.exists():
        report["source"] = json.loads(provenance.read_text())
        if report["source"]["sha256"] != digest:
            raise ValueError("snapshot SHA-256 differs from source.json")
    issues = defaultdict(list)
    seen = set()
    hours = defaultdict(list)
    values = []
    previous = None
    rows = 0
    by_year = Counter()
    he_counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        preamble = []
        for header in reader:
            if header and any(cell.strip() for cell in header) and not header[0].lstrip().startswith("\\"):
                break
            preamble.append(header)
        else:
            raise ValueError("missing CSV header")
        names = [cell.strip() for cell in header]
        report.update(header=header, header_line=reader.line_num, preamble=preamble,
                      missing_columns=sorted(set(COLUMNS)-set(names)),
                      additional_columns=sorted(set(names)-set(COLUMNS)))
        if len(names) != len(set(names)) or not set(COLUMNS).issubset(names):
            report["error"] = "missing required or duplicate column names"
            return report
        nulls = dict.fromkeys(names, 0)
        for row in reader:
            rows += 1
            line = reader.line_num
            key = tuple(row)
            if key in seen:
                issues["exact_duplicate_lines"].append(line)
            seen.add(key)
            if len(row) != len(names):
                issues["wrong_width_lines"].append(line)
                continue
            fields = dict(zip(names, (v.strip() for v in row)))
            for name, value in fields.items():
                if value.lower() in NULL:
                    nulls[name] += 1
            load = None
            for name in COLUMNS[2:]:
                if fields[name].lower() in NULL:
                    continue
                try:
                    number = float(fields[name])
                    if not isfinite(number):
                        raise ValueError()
                except ValueError:
                    issues["invalid_numeric"].append([line, name, fields[name]])
                    continue
                if number <= 0:
                    issues["nonpositive_mw"].append([line, name, number])
                if name == "Ontario Demand":
                    load = number
                    values.append((line, number))
            try:
                stamp = start_time(fields["Date"], fields["Hour"])
            except ValueError:
                issues["invalid_time"].append([line, fields["Date"], fields["Hour"]])
                continue
            by_year[stamp.year] += 1
            he_counts[int(fields["Hour"])] += 1
            if stamp.year != year:
                issues["outside_file_year"].append(line)
                continue
            if previous is not None and stamp < previous:
                issues["backwards_time_lines"].append(line)
            previous = stamp
            hours[stamp].append((line, load))
    for stamp, records in sorted(hours.items()):
        if len(records) > 1:
            issues["duplicate_hours"].append(dict(start=stamp.isoformat(), records=records))
        prior = hours.get(stamp-HOUR, [])
        if len(prior) == len(records) == 1:
            old, new = prior[0][1], records[0][1]
            if old is not None and new is not None and abs(new-old) >= 2500:
                issues["jumps_ge_2500_mw"].append([records[0][0], stamp.isoformat(), new-old])
    loads = pd.Series(dict(values), dtype=float)
    stats = {}
    if len(loads):
        q1, q3 = loads.quantile([0.25, 0.75])
        lower, upper = q1 - 3*(q3-q1), q3 + 3*(q3-q1)
        extremes = loads[(loads < lower) | (loads > upper)]
        issues["outside_3iqr"].extend(extremes.items())
        stats = dict(min=loads.min(), max=loads.max(), lower_fence=lower, upper_fence=upper)
    report.update(rows=rows, valid_time_rows_by_year=dict(by_year), hour_ending_counts=dict(he_counts),
                  null_counts=nulls, unique_hours=len(hours), ontario_mw=stats,
                  issues=dict(issues), **timeline(year, hours))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=Path("data/processed/audit.json"))
    args = p.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.resolve() in {f.resolve() for f in args.files} or args.output.name == "source.json":
        p.error("choose a separate JSON output file")
    reports, schemas = [], defaultdict(list)
    for path in args.files:
        try:
            result = audit(path)
        except (OSError, ValueError, KeyError, csv.Error) as exc:
            result = dict(file=str(path), error=str(exc))
        if "header" in result:
            schemas[tuple(result["header"])].append(str(path))
        reports.append(result)
    output = dict(files=reports, schemas=[dict(header=k, files=v) for k,v in schemas.items()])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(args.output)
    return int(any("error" in report for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
