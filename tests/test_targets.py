import unittest

import pandas as pd

from forecasting.build_targets import build_targets


class TargetTests(unittest.TestCase):
    def test_full_day_and_cutoff_on_year_boundary_and_dst(self):
        for day in ["2024-01-01", "2024-02-29", "2024-03-10", "2024-11-03"]:
            with self.subTest(day=day):
                frame = pd.DataFrame({"Date": [day, day], "Hour": ["24", "2"],
                                      "Ontario Demand": [13000, 12000]})
                table = build_targets(frame)
                midnight = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=5)
                self.assertEqual(table.hour_ending.tolist(), list(range(1, 25)))
                self.assertEqual(table.issue_time_utc.unique().tolist(), [midnight - pd.Timedelta(hours=12)])
                self.assertEqual(table.target_start_utc.iloc[0], midnight)
                self.assertEqual(table.target_end_utc.iloc[-1], midnight + pd.Timedelta(days=1))
                self.assertTrue(table.ontario_demand_mw.isna().iloc[0])
                self.assertEqual(table.ontario_demand_mw.dropna().tolist(), [12000, 13000])

    def test_repeated_target_is_ambiguous(self):
        frame = pd.DataFrame({"Date": ["2024-05-01"] * 2, "Hour": ["1"] * 2,
                              "Ontario Demand": [13000, 14000]})
        with self.assertRaises(ValueError):
            build_targets(frame)
