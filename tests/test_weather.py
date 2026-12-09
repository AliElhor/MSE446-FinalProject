from datetime import date
import json
from pathlib import Path
import unittest

from legacy.download_weather import check, VARIABLE


class WeatherSampleTests(unittest.TestCase):
    def test_user_supplied_open_meteo_response(self):
        raw = (Path(__file__).parent / "fixtures/toronto_2021-04-01.json").read_bytes()
        day = date(2021, 4, 1)
        self.assertEqual(check(raw, day, day), (24, 0))
        response = json.loads(raw)
        response["hourly"][VARIABLE][0] = None
        self.assertEqual(check(json.dumps(response), day, day), (24, 1))
        response["hourly"]["time"][1] = response["hourly"]["time"][0]
        with self.assertRaises(ValueError):
            check(json.dumps(response), day, day)


class WeatherRecoveryTests(unittest.TestCase):
    def test_recover_only_original_nulls_and_require_consistent_overlap(self):
        from legacy.retry_weather import fill_missing
        import pandas as pd
        original = pd.Series([None, 3., None])
        fresh = pd.Series([1., 3., None])
        self.assertEqual(fill_missing(original, fresh).to_dict(), {0: 1.})
        self.assertTrue(pd.isna(original.iloc[0]))
        with self.assertRaises(ValueError):
            fill_missing(original, pd.Series([1., 4., None]))
        with self.assertRaises(ValueError):
            fill_missing(original, pd.Series([1., None, None]))
