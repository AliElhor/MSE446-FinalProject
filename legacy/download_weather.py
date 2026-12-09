"""Download monthly Toronto GFS 48-hour-lead temperature snapshots in UTC."""
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
from urllib.parse import urlencode
from urllib.request import urlopen

from legacy.download_ieso import ROOT

VARIABLE = "temperature_2m_previous_day2"
ENDPOINT = "https://previous-runs-api.open-meteo.com/v1/forecast"


def check(raw, first, last):
    response = json.loads(raw)
    if response.get("error"):
        raise ValueError(response.get("reason", "API error"))
    if response["utc_offset_seconds"] != 0 or response["hourly_units"][VARIABLE] != "°C":
        raise ValueError("Expected UTC hours and Celsius temperatures")
    hours = response["hourly"]["time"]
    values = response["hourly"][VARIABLE]
    start = datetime.combine(first, datetime.min.time())
    expected = [ (start + timedelta(hours=i)).isoformat(timespec="minutes")
                for i in range(24 * ((last-first).days+1))]
    if hours != expected or len(values) != len(hours):
        raise ValueError("Missing, repeated or unexpected UTC timestamps")
    if any(v is not None and (type(v) not in (float, int) or not isfinite(v)) for v in values):
        raise ValueError("Expected finite temperatures or nulls")
    return len(values), values.count(None)


def fetch(first, last, root, latitude=43.65, longitude=-79.38):
    url = ENDPOINT + "?" + urlencode(dict(latitude=latitude, longitude=longitude, hourly=VARIABLE,
        models="gfs_seamless", timezone="GMT", start_date=str(first), end_date=str(last)))
    folder = root / f"{first}_{last}"
    if folder.exists():
        raw = (folder / "response.json").read_bytes()
        meta = json.loads((folder / "source.json").read_text())
        if meta["source_url"] != url or meta["sha256"] != sha256(raw).hexdigest():
            raise ValueError(f"Cached snapshot mismatch in {folder}")
        return check(raw, first, last)
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    counts = check(raw, first, last)
    meta = dict(source_url=url, retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                sha256=sha256(raw).hexdigest(), utc_hours=counts[0], null_temperatures=counts[1])
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(dir=root))
    try:
        (stage / "response.json").write_bytes(raw)
        (stage / "source.json").write_text(json.dumps(meta, indent=2)+"\n")
        stage.rename(folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return counts


def main():
    # Include Jan 1 UTC to cover Dec 31 HE24 in fixed EST.
    first, stop = date(2021, 3, 1), date(2026, 1, 1)
    total = missing = 0
    while first <= stop:
        last = min(first.replace(day=monthrange(first.year, first.month)[1]), stop)
        try:
            hours, nulls = fetch(first, last, ROOT / "data/raw/weather/toronto_gfs_day2")
        except (ValueError, KeyError, OSError) as exc:
            sys.exit(f"{first} through {last}: {exc}")
        print(f"{first} through {last}: {hours} UTC hours, {nulls} null temperatures", flush=True)
        total += hours
        missing += nulls
        first = last + timedelta(days=1)
    print(f"{total} UTC hours checked; {missing} null temperatures")


if __name__ == "__main__":
    main()
