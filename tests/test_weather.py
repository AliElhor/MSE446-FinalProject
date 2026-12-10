import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from forecasting.common import digest
from forecasting.weather import read_temperatures


class WeatherTableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        folder = self.root / "data/weather"
        folder.mkdir(parents=True)
        self.csv = folder / "gfs_day2.csv"
        self.csv.write_text("target_start_utc,Toronto,Ottawa\n"
                            "2024-01-01T00:00:00Z,13,\n"
                            "2024-01-01T01:00:00Z,14,12\n", encoding="utf-8")
        self.sources = {"Toronto": [], "Ottawa": []}
        (folder / "sources.json").write_text(json.dumps({
            "sha256": digest(self.csv), "sources": self.sources}), encoding="utf-8")

    def test_city_order_utc_and_missing_values(self):
        with patch("forecasting.weather.ROOT", self.root):
            temperatures, sources = read_temperatures(["Ottawa", "Toronto"])
        self.assertEqual(list(temperatures), ["Ottawa", "Toronto"])
        self.assertEqual(str(temperatures.index.tz), "UTC")
        self.assertTrue(pd.isna(temperatures.Ottawa.iloc[0]))
        self.assertEqual(temperatures.Toronto.tolist(), [13, 14])
        self.assertEqual(sources, self.sources)

    def test_changed_source_is_rejected(self):
        self.csv.write_bytes(self.csv.read_bytes() + b"\n")
        with patch("forecasting.weather.ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read_temperatures(["Toronto"])
