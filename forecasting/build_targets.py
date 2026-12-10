"""Build next-day hourly targets from the checked IESO snapshots."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from forecasting.common import EST, HOUR, start_time

ROOT = Path(__file__).resolve().parents[1]


def build_targets(observations):
    """Keep all 24 hours per market day, including missing observations."""
    starts = pd.DatetimeIndex([
        start_time(day, hour) for day, hour in zip(observations["Date"], observations["Hour"])
    ])
    demand = pd.Series(observations["Ontario Demand"].to_numpy(), index=starts)
    if starts.empty or starts.has_duplicates:
        raise ValueError("Expected a nonempty set of unique market intervals")

    # Fill missing hours so each market day has 24 rows.
    slots = pd.date_range(starts.min().normalize(), starts.max().normalize() + 23 * HOUR, freq="h", tz=EST)
    midnight = slots.normalize()
    return pd.DataFrame({
        "issue_time_utc": (midnight - 12 * HOUR).tz_convert("UTC"),
        "market_date": slots.date,
        "hour_ending": slots.hour + 1,
        "target_start_utc": slots.tz_convert("UTC"),
        "target_end_utc": (slots + HOUR).tz_convert("UTC"),
        "ontario_demand_mw": demand.reindex(slots).to_numpy(),
    })


# Load and check the included demand files.
def read_targets():
    manifest = json.loads((ROOT / "docs/official_audit_sources.json").read_text())
    frames = []
    for year, source in sorted(manifest.items()):
        path = ROOT / "data/raw/official" / year / f"PUB_Demand_{year}.csv"
        if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Re-audit changed snapshot before building targets: {path}")
        # The first three lines contain report metadata.
        frames.append(pd.read_csv(path, skiprows=3, usecols=["Date", "Hour", "Ontario Demand"],
                                  dtype={"Hour": str, "Ontario Demand": "Int64"}))
    return build_targets(pd.concat(frames, ignore_index=True))


# Save the hourly targets for the comparison scripts.
def main():
    targets = read_targets()
    output = ROOT / "data/processed/targets.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        targets.to_csv(stage, index=False)
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)
    print(f"{output}: {len(targets)} target hours, {targets.ontario_demand_mw.isna().sum()} missing labels")


if __name__ == "__main__":
    main()
