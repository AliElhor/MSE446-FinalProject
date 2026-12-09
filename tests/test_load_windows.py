import unittest

import pandas as pd

from experiments.audit_peaks import EST
from experiments.compare_load_windows import ordered_windows


class LoadWindowsTests(unittest.TestCase):
    def test_order_and_cutoff(self):
        grid = pd.date_range("2024-07-01", periods=12*24, freq="h", tz=EST)
        load = pd.Series(range(len(grid)), index=grid)
        day = grid[-24:]
        issue = pd.Series(day[0] - pd.Timedelta(hours=12), index=day)
        windows = ordered_windows(load, issue)
        self.assertEqual(windows.iloc[17]["Same hour 8 days ago"], load.iloc[-24+17-8*24])
        self.assertTrue(windows["Last complete day HE1"].eq(load.iloc[-72]).all())
        self.assertTrue(windows["Last complete day HE24"].eq(load.iloc[-49]).all())
        load.loc[issue.iloc[0].normalize():] = -1
        pd.testing.assert_frame_equal(windows, ordered_windows(load, issue))
