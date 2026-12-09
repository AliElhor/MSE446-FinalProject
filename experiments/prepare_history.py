"""Generate the broad candidate table used by the early ablations. These experiments use
load history back to 2018, before the archived weather training period.
"""
import pandas as pd

from forecasting.build_targets import main as write_targets
from forecasting.build_features import build_features
from forecasting.common import ROOT, SPLITS

HISTORICAL_SPLITS = dict(SPLITS, Training=("2018-01-01", "2023-12-30"))


def main():
    write_targets()
    folder = ROOT / "data/processed"
    table = build_features(pd.read_csv(folder / "targets.csv"))
    for name, (start, end) in HISTORICAL_SPLITS.items():
        table.loc[table.market_date.between(start, end), "split"] = name
    table.loc[table.split.notna()].to_csv(folder/"demand_calendar_features.csv.gz", index=False)


if __name__ == "__main__":
    main()
