"""Package five verified monthly weather archives into one offline input table."""
from datetime import date, timedelta
from calendar import monthrange
from hashlib import sha256
import json
import pandas as pd

from legacy.download_weather import ROOT, fetch, VARIABLE

CITIES = {"Toronto": (43.65, -79.38), "Ottawa": (45.42, -75.70), "London": (42.98, -81.25),
          "Sudbury": (46.49, -80.99), "Windsor": (42.31, -83.04)}


def main():
    table, sources = {}, {}
    for city, coords in CITIES.items():
        root = ROOT / "data/raw/weather" / (city.lower() + "_gfs_day2")
        blocks = []
        first, stop = date(2021, 3, 1), date(2026, 1, 1)
        sources[city] = []
        while first <= stop:
            last = min(first.replace(day=monthrange(first.year, first.month)[1]), stop)
            fetch(first, last, root, *coords)
            block = root / f"{first}_{last}"
            hourly = json.loads((block / "response.json").read_bytes())["hourly"]
            blocks.append(pd.Series(hourly[VARIABLE], index=pd.to_datetime(hourly["time"], utc=True)))
            sources[city].append(json.loads((block / "source.json").read_bytes()))
            first = last + timedelta(days=1)
        table[city] = pd.concat(blocks)
    folder = ROOT / "data/weather"
    folder.mkdir(exist_ok=True)
    path = folder / "gfs_day2.csv"
    pd.DataFrame(table).to_csv(path, index_label="target_start_utc")
    (folder / "sources.json").write_text(json.dumps(dict(variable=VARIABLE, unit="°C",
        sha256=sha256(path.read_bytes()).hexdigest(), sources=sources), indent=2)+"\n")


if __name__ == "__main__":
    main()
