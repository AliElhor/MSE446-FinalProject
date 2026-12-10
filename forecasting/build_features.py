"""Build demand history and calendar features using fixed EST."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter

from forecasting.common import EST, HOUR

HOUR_FEATURES = ["hour_sin", "hour_cos", "hour_sin_2", "hour_cos_2"]
CALENDAR = ["weekday_sin", "weekday_cos", "year_sin", "year_cos", "is_weekend", "is_ontario_holiday"]
RECENT = ["last_completed_day_he24_mw"]
WEEK = ["same_hour_7d_ago_mw", "same_hour_7day_mean_mw", "same_hour_7day_min_mw", "same_hour_7day_max_mw"]
MONTH = ["same_hour_28day_mean_mw", "same_hour_28day_min_mw", "same_hour_28day_max_mw"]
FEATURE_SETS = {
    "Calendar only": HOUR_FEATURES + CALENDAR,
    "Recent load": HOUR_FEATURES + RECENT,
    "Recent load + 7-day history": HOUR_FEATURES + RECENT + WEEK,
    "Recent load + 7- and 28-day history": HOUR_FEATURES + RECENT + WEEK + MONTH,
    "Load history + calendar": HOUR_FEATURES + RECENT + WEEK + MONTH + CALENDAR,
}


# Later experiments omit the exact weekly lag; FEATURE_SETS keeps the original sets.
CURRENT_LOAD_CALENDAR = HOUR_FEATURES + RECENT + WEEK[1:] + MONTH + CALENDAR

# Get the Ontario holidays for a given year.
def holiday_dates(year):
    def monday_on_or_after(month, day):
        start = date(year, month, day)
        return start + timedelta(days=(-start.weekday()) % 7)

    return {date(year, 1, 1), monday_on_or_after(2, 15), easter(year) - timedelta(days=2),
            monday_on_or_after(5, 18), date(year, 7, 1), monday_on_or_after(9, 1),
            monday_on_or_after(10, 8), date(year, 12, 25), date(year, 12, 26)}


# Add past demand and calendar inputs to each target hour.
def build_features(targets):
    t = targets.copy()
    start = pd.DatetimeIndex(pd.to_datetime(t.target_start_utc, utc=True)).tz_convert(EST)
    issue = pd.DatetimeIndex(pd.to_datetime(t.issue_time_utc, utc=True)).tz_convert(EST)
    if not start.equals(pd.date_range(start.min(), start.max(), freq="h")):
        raise ValueError("Expected a complete, ordered hourly grid including blank outcomes")
    if not (issue == start.normalize() - 12 * HOUR).all():
        raise ValueError("Unexpected issue time for the target market day")
    load = pd.Series(t.ontario_demand_mw.to_numpy(), index=start)
    # At noon on day D, demand history stops at midnight at the start of D.
    history_end = issue.normalize()
    t[RECENT[0]] = load.reindex(history_end - HOUR).to_numpy()
    t[WEEK[0]] = load.reindex(start - pd.Timedelta(days=7)).to_numpy()
    # Same-hour windows end two days before the target, on the last complete day.
    last_same_hour = start - pd.Timedelta(days=2)
    for days, names in [(7, WEEK[1:]), (28, MONTH)]:
        summaries = load.groupby(start.hour).rolling(days, min_periods=days).agg(["mean", "min", "max"])
        t[names] = summaries.droplevel(0).reindex(last_same_hour).to_numpy()

    # Add the time-of-day, weekday and seasonal inputs.
    hour = 2 * np.pi * start.hour / 24
    for harmonic, names in [(1, HOUR_FEATURES[:2]), (2, HOUR_FEATURES[2:])]:
        t[names[0]] = np.sin(hour * harmonic)
        t[names[1]] = np.cos(hour * harmonic)
    weekday = 2 * np.pi * start.weekday / 7
    year = 2 * np.pi * (start.dayofyear - 1) / np.where(start.is_leap_year, 366, 365)
    t["weekday_sin"], t["weekday_cos"] = np.sin(weekday), np.cos(weekday)
    t["year_sin"], t["year_cos"] = np.sin(year), np.cos(year)
    t["is_weekend"] = start.weekday >= 5
    holidays = set().union(*(holiday_dates(y) for y in set(start.year)))
    t["is_ontario_holiday"] = pd.Index(start.date).isin(holidays)
    return t


# Get the same-hour reading from the last complete day.
def last_complete_day_load(load, issue):
    source = issue.index - pd.Timedelta(days=2)
    cutoff = issue.dt.tz_convert(EST).dt.normalize()
    if (source + pd.Timedelta(hours=1) > cutoff).any():
        raise ValueError("Recent load interval ends after the historical demand cutoff")
    return load.reindex(source).set_axis(issue.index)
