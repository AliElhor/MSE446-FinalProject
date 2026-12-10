import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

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
        self.source = {
            "source": "Open-Meteo Previous Runs API", "unit": "°C", "timezone": "UTC",
            "cities": {"Toronto": {"latitude": 43.65, "longitude": -79.38},
                       "Ottawa": {"latitude": 45.42, "longitude": -75.70}},
        }
        (folder / "sources.json").write_text(
            json.dumps(self.source, ensure_ascii=False), encoding="utf-8")

    def test_city_order_utc_and_missing_values(self):
        with patch("forecasting.weather.ROOT", self.root):
            temperatures, source = read_temperatures(["Ottawa", "Toronto"])
        self.assertEqual(list(temperatures), ["Ottawa", "Toronto"])
        self.assertEqual(str(temperatures.index.tz), "UTC")
        self.assertTrue(pd.isna(temperatures.Ottawa.iloc[0]))
        self.assertEqual(temperatures.Toronto.tolist(), [13, 14])
        self.assertEqual(source, self.source)
        self.assertEqual(list(source["cities"]), ["Ottawa", "Toronto"])

    def test_edited_csv_is_loaded(self):
        self.csv.write_text(self.csv.read_text().replace(",13,", ",15,"), encoding="utf-8")
        with patch("forecasting.weather.ROOT", self.root):
            temperatures, source = read_temperatures(["Toronto"])
        self.assertEqual(temperatures.Toronto.tolist(), [15, 14])
        self.assertEqual(list(source["cities"]), ["Toronto"])
