"""Run from the project root with python -m forecasting."""
import argparse
import re

from forecasting.prepare import CITIES, LOAD, WEATHER, prepare


# Read the options and run the requested pipeline stages.
def main():
    parser = argparse.ArgumentParser(description="Ontario next-day hourly demand forecasting")
    parser.add_argument("step", nargs="?", default="run", choices=["run","prepare","train","evaluate"])
    parser.add_argument("--run", default="final", help="Run name shared by preparation, training and evaluation")
    parser.add_argument("--cities", nargs="*", choices=CITIES, help="Forecast cities (empty for no weather)")
    parser.add_argument("--load", nargs="*", choices=list(LOAD)+["same-hour"], help="Demand history groups")
    parser.add_argument("--weather", nargs="*", choices=WEATHER, help="Weather transformations")
    parser.add_argument("--no-calendar", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Use letters, numbers, underscores or hyphens for the run name")
    if args.step in ("train","evaluate") and (args.no_calendar or any(
            getattr(args, key) is not None for key in ("load","weather","cities"))):
        parser.error("Set feature flags during prepare or run; train and evaluate read the saved manifest")
    args.calendar = not args.no_calendar
    for key, default in [("cities", CITIES[:4]), ("load", ["latest","week","month","same-hour"]),
                         ("weather", WEATHER[:4])]:
        value = getattr(args,key)
        if value is not None and len(value) != len(set(value)):
            parser.error(f"Duplicate values for --{key}")
        setattr(args,key,default if value is None else value)
    if args.step in ("prepare","run"):
        prepare(args)
    if args.step in ("train","run"):
        from forecasting.train import train
        train(args)
    if args.step in ("evaluate","run"):
        from forecasting.evaluate import evaluate
        evaluate(args)


if __name__ == "__main__":
    main()
