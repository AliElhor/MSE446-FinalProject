import unittest
import pandas as pd
from forecasting.weather import history_features
from forecasting.build_features import last_complete_day_load


class HeatHistoryTests(unittest.TestCase):
    def test_prior_window_overnight_and_cutoff(self):
        grid = pd.date_range("2024-07-01 05:00", periods=48, freq="h", tz="UTC")
        temps = pd.DataFrame({"city": range(48)}, index=grid)
        issue = pd.Series([grid[12]], index=[grid[24]])
        features = history_features(temps, issue)
        self.assertEqual(features.loc[grid[24], "city overnight minimum"], 24)
        self.assertAlmostEqual(features.loc[grid[24], "city preceding cooling"], 15/24)
        temps.loc[grid[0]] = float("nan")
        self.assertTrue(pd.isna(history_features(temps, issue).loc[grid[24], "city preceding cooling"]))
        with self.assertRaises(ValueError):
            history_features(temps, issue - pd.Timedelta(hours=36))

    def test_recent_load_uses_exact_market_hour(self):
        grid = pd.date_range("2024-07-01 05:00", periods=72, freq="h", tz="UTC")
        load = pd.Series(range(72), index=grid).drop(grid[22])
        issue = pd.Series(grid[36], index=grid[-2:])
        feature = last_complete_day_load(load, issue)
        self.assertTrue(pd.isna(feature.iloc[0]))
        self.assertEqual(feature.iloc[1], 23)
        with self.assertRaises(ValueError):
            last_complete_day_load(load, issue - pd.Timedelta(days=1))
