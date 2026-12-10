import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SnapshotTests(unittest.TestCase):
    def test_bundled_csv_checksums(self):
        sources = json.loads((ROOT / "docs/official_audit_sources.json").read_text())
        snapshots = [(f"data/raw/official/{year}/PUB_Demand_{year}.csv", source["sha256"])
                     for year, source in sources.items()]
        weather = json.loads((ROOT / "data/weather/sources.json").read_text())
        snapshots.append(("data/weather/gfs_day2.csv", weather["sha256"]))
        for name, expected in snapshots:
            with self.subTest(file=name):
                actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                self.assertEqual(actual, expected, "Snapshot bytes changed; extract a fresh copy of the ZIP.")
