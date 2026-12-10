"""Build weather features available before the noon EST cutoff."""
import json
import pandas as pd

from forecasting.common import EST, ROOT


def history_features(temps, issue):
    """Compute overnight minima and the previous 24 hours' mean cooling degrees.

    Rolling windows use UTC hours; overnight means 00:00 through 06:00 EST.
    """
    local = temps.index.tz_convert(EST)
    dates = local.normalize()
    if not temps.index.equals(pd.date_range(temps.index[0], temps.index[-1], freq="h")):
        raise ValueError("Heat history requires an uninterrupted hourly timestamp grid")
    # The overnight minimum includes forecasts through 06:00 EST.
    latest = pd.Series(local, index=temps.index).clip(lower=dates + pd.Timedelta(hours=6))
    if ((latest.reindex(issue.index) - pd.Timedelta(hours=48)) >= issue).any():
        raise ValueError("Nominal weather issue time reaches the forecast cutoff")

    # Build the overnight and previous-day weather summaries.
    overnight = temps.loc[local.hour <= 6].groupby(dates[local.hour <= 6])
    minimum = overnight.min().where(overnight.count().eq(7))
    overnight_rows = minimum.reindex(dates).set_axis(temps.index)
    cooling = (temps - 18).clip(lower=0).shift(1).rolling(24, min_periods=24).mean()
    return overnight_rows.add_suffix(" overnight minimum").join(cooling.add_suffix(" preceding cooling"))



def read_temperatures(cities):
    """Read the forecast CSV and source details for the requested cities."""
    folder = ROOT / "data/weather"
    path = folder / "gfs_day2.csv"
    source = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    source["cities"] = {city: source["cities"][city] for city in cities}
    temps = pd.read_csv(path, index_col="target_start_utc", usecols=["target_start_utc"] + list(cities))
    temps.index = pd.to_datetime(temps.index, utc=True)
    return temps[list(cities)], source
