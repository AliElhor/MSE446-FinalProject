import unittest
from datetime import date

import numpy as np
import pandas as pd

from forecasting.common import EST
from forecasting.build_features import FEATURE_SETS, build_features, holiday_dates


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.date_range("2024-02-01", periods=42*24, freq="h", tz=EST)
        self.frame = pd.DataFrame({
            "target_start_utc": self.start.tz_convert("UTC"),
            "issue_time_utc": (self.start.normalize() - pd.Timedelta(hours=12)).tz_convert("UTC"),
            "ontario_demand_mw": np.arange(len(self.start), dtype=float),
        })

    def test_lags_and_window_membership(self):
        table = build_features(self.frame)
        i = 38*24+17
        self.assertEqual(table.same_hour_7d_ago_mw[i], i-168)
        self.assertEqual(table.last_completed_day_he24_mw[i], 37*24-1)
        for n in (7,28):
            days = i - 24*np.arange(2,2+n)
            self.assertEqual(table[f"same_hour_{n}day_mean_mw"][i], days.mean())
            self.assertEqual(table[f"same_hour_{n}day_min_mw"][i], days.min())
            self.assertEqual(table[f"same_hour_{n}day_max_mw"][i], days.max())

    def test_future_mutation_and_missing_hour(self):
        original = build_features(self.frame)
        changed = self.frame.copy()
        changed.loc[37*24:, "ontario_demand_mw"] = 1e9
        cols = sorted(set().union(*FEATURE_SETS.values()))
        rows = slice(38*24,39*24)
        pd.testing.assert_frame_equal(original.iloc[rows][cols],build_features(changed).iloc[rows][cols])
        self.frame.loc[36*24+8, "ontario_demand_mw"] = np.nan
        with_gap = build_features(self.frame)
        self.assertTrue(np.isnan(with_gap.same_hour_7day_mean_mw[38*24+8]))
        self.assertFalse(np.isnan(with_gap.same_hour_7day_mean_mw[38*24+9]))

    def test_holiday_and_issue_validation(self):
        self.assertIn(date(2024,3,29), holiday_dates(2024))
        self.assertIn(date(2025,5,19), holiday_dates(2025))
        self.frame["issue_time_utc"] += pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):
            build_features(self.frame)
