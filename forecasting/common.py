"""Shared paths, time conventions and data checks."""
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EST = timezone(timedelta(hours=-5))
HOUR = timedelta(hours=1)
TARGET = "ontario_demand_mw"
BASELINE = "same_hour_7d_ago_mw"
SPLITS = {"Training": ("2021-03-01", "2023-12-30"), "Validation": ("2024-01-01", "2024-12-31"),
          "Test": ("2025-01-01", "2025-12-31")}


# Convert an IESO date and hour label to the interval start.
def start_time(day, hour):
    if not re.fullmatch(r"[0-9]{1,2}", hour) or not 1 <= int(hour) <= 24:
        raise ValueError("invalid hour ending")
    return datetime.combine(date.fromisoformat(day), datetime.min.time(), EST) + (int(hour) - 1) * HOUR


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


# Load a prepared run and check it against its saved checksum.
def dataset(run):
    folder = ROOT / "data/processed" / run
    spec = json.loads((folder / "features.json").read_text())
    path = folder / "hours.csv.gz"
    if digest(path) != spec["sha256"]:
        raise ValueError("Feature table differs from its manifest. Run prepare again.")
    table = pd.read_csv(path, float_precision="round_trip")
    return table, spec
