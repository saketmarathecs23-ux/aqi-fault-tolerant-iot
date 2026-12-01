"""Shared feature logic. Used by BOTH training (data_prep.py) and streaming (edge_node.py),
so the model sees identical features in both places. This file imports nothing from
the rest of the project on purpose.

The TARGET is calendar-based (exactly `horizon` days later; see add_target).
Lags and rolling windows are ROW-based: "lag1" is the previous available reading of
that city. This is exactly what a streaming buffer can see, so training and streaming agree.
Every shift / rolling goes through groupby("City") so one city never leaks into the next.
"""
import pandas as pd

# Columns that come out of add_features(), in a fixed order.
LAG_COLS = ["AQI_lag1", "AQI_lag2", "AQI_lag3", "AQI_roll3", "AQI_roll7"]
CALENDAR_COLS = ["month", "dayofweek"]
FEATURE_BASE = ["AQI"] + LAG_COLS + CALENDAR_COLS   # pollutants + City dummies are added by the trainer

# CPCB bands: upper edge of each band and its name.
CPCB_BANDS = [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
              (300, "Poor"), (400, "Very Poor"), (float("inf"), "Severe")]


def add_target(df, horizon=1):
    """AQI_next = the AQI `horizon` days later, shifted within each city.
    Row t then holds today's features and a FUTURE answer (no same-day leakage).
    Rows with missing AQI were dropped, so the row `horizon` places ahead is not always `horizon`
    calendar days ahead (a few cities have gaps of weeks). Those targets are set to NaN, so the
    label is always exactly `horizon` days later."""
    df = df.copy()
    g = df.groupby("City")
    df["AQI_next"] = g["AQI"].shift(-horizon)
    target_date = g["Date"].shift(-horizon)
    df.loc[(target_date - df["Date"]) != pd.Timedelta(days=horizon), "AQI_next"] = float("nan")
    return df


def add_features(df):
    """Add lag, rolling-mean and calendar features. df needs City, Date, AQI and must be
    sorted by City, Date. Incomplete windows stay NaN (rolling(n) needs n values)."""
    df = df.copy()
    g = df.groupby("City")["AQI"]
    df["AQI_lag1"] = g.shift(1)
    df["AQI_lag2"] = g.shift(2)
    df["AQI_lag3"] = g.shift(3)
    df["AQI_roll3"] = g.transform(lambda s: s.rolling(3).mean())
    df["AQI_roll7"] = g.transform(lambda s: s.rolling(7).mean())
    df["month"] = df["Date"].dt.month
    df["dayofweek"] = df["Date"].dt.day_of_week
    return df


def cpcb_category(aqi):
    """Map an AQI number to its CPCB health category name."""
    for upper, name in CPCB_BANDS:
        if aqi <= upper:
            return name
