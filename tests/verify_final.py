"""Integration check after python -m forecasting, against the original four-city run."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = json.loads((ROOT / "data/processed/final/features.json").read_text())
    assert spec["coverage"]["Training"]["eligible"] == 24216
    assert len(spec["columns"]) == 34
    for split, count in [("validation", 8297), ("test", 8731)]:
        filename = split + "_predictions.csv.gz"
        reference = pd.read_csv(ROOT/"tests/fixtures/final"/filename, index_col="target_start_utc")
        replay = pd.read_csv(ROOT/"results/final"/filename, index_col="target_start_utc")
        assert len(replay) == count and replay.index.is_unique
        pd.testing.assert_index_equal(reference.index, replay.index)
        np.testing.assert_allclose(reference["Add Sudbury"], replay.MLP, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(reference.ontario_demand_mw, replay.ontario_demand_mw)
        print(f"{split}: {count} hourly targets and predictions match")


if __name__ == "__main__":
    main()
