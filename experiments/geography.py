"""Add one city at a time on common eligible hours. Sudbury repeats the original seed;
Windsor repeats the paired comparison across three seeds to check sensitivity to
initialization.
"""
import argparse
from types import SimpleNamespace

import pandas as pd
from forecasting.prepare import CITIES, WEATHER, feature_table
from forecasting.common import ROOT, TARGET
from experiments.compare_mlp import fit_epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", choices=["Sudbury", "Windsor"])
    args = parser.parse_args()
    cities = CITIES[:CITIES.index(args.city)+1]
    data, five_or_four = feature_table(SimpleNamespace(cities=cities, weather=WEATHER[:4],
        calendar=True, load=["latest","week","month","same-hour"]))
    previous = [c for c in five_or_four if not c.startswith(args.city+" ")]
    # Drop incomplete rows once so both city configurations see identical dates.
    matched = data.dropna(subset=five_or_four + [TARGET])
    train = matched[matched.split.eq("Training")]
    splits = ["Validation","Test"] if args.city == "Sudbury" else ["Validation"]
    seeds = [446] if args.city == "Sudbury" else [446,447,448]
    rows = []
    for split in splits:
        valid = matched[matched.split.eq(split)]
        summer = valid.market_date.str.slice(5, 7).isin(["06","07","08"])
        for seed in seeds:
            for name, cols in [("Existing cities", previous), ("Add "+args.city, five_or_four)]:
                pred, _ = fit_epochs(train, valid, cols, 9, seed=seed)
                err = pred - valid[TARGET]
                rows.append(dict(split=split, seed=seed, model=name, training_hours=len(train),
                                 hours=len(valid), mae_mw=err.abs().mean(), summer_mae_mw=err[summer].abs().mean()))
    scores = pd.DataFrame(rows)
    folder = ROOT / "results/geography"
    folder.mkdir(exist_ok=True, parents=True)
    scores.to_csv(folder/(args.city.lower()+".csv"), index=False)
    print(scores.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
