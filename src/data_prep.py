"""Clean city_day.csv, build the next-day target and the features, save processed CSVs.
Run:  python -m src.data_prep
Everything that looks across rows is done per city (groupby("City")).
"""
import pandas as pd

from src import config
from src.features import add_features, add_target


def load_clean(path=config.RAW_CSV, verbose=False):
    """Load, sort, drop rows with no AQI, forward-fill pollutants within each city."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)

    if verbose:   # Missing-value report BEFORE we drop anything.
        print("Missing % per column, all cities:")
        print((df.isna().mean() * 100).round(1).to_string())
        blr = df[df["City"] == config.CITY]
        print(f"\nMissing % per column, {config.CITY} ({len(blr)} rows before dropping missing AQI):")
        print((blr.isna().mean() * 100).round(1).to_string())

    # AQI is the source of our target, so a row without it is useless.
    df = df.dropna(subset=["AQI"])

    # Keep only the chosen pollutants (see config.POLLUTANTS for why the rest go).
    df = df[["City", "Date"] + config.POLLUTANTS + ["AQI"]].copy()

    # Forward-fill WITHIN each city, at most 3 rows, so a gap never borrows from another city
    # and a long outage is not hidden by stale data. Leftover NaNs are imputed later (train only).
    # Note: the limit counts ROWS (readings), not calendar days. Rows without AQI were dropped above,
    # so across a data gap a value can be carried to a reading more than 3 days later.
    df[config.POLLUTANTS] = df.groupby("City")[config.POLLUTANTS].ffill(limit=config.FFILL_LIMIT)
    return df.reset_index(drop=True)


def build_features(df, horizon=1):
    """Target + features, one-hot City (keeping the City column), drop NaN rows.
    horizon=1 is the real project target; evaluate.py also tries 3 and 7 days ahead."""
    df = add_target(df, horizon=horizon)    # AQI_next = AQI `horizon` days later, per city
    df = add_features(df)                   # lags / rolling / calendar, per city
    # Drop the last row of each city (no tomorrow), rows whose next reading is not exactly
    # `horizon` days later (data gaps), and the first rows (no lags yet).
    df = df.dropna(subset=["AQI_next", "AQI_lag1", "AQI_lag2", "AQI_lag3", "AQI_roll3", "AQI_roll7"])
    dummies = pd.get_dummies(df["City"], prefix="City", dtype=int)
    return pd.concat([df, dummies], axis=1).reset_index(drop=True)


def main():
    df = build_features(load_clean(verbose=True))
    config.PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.ALL_FEATURES_CSV, index=False)
    blr = df[df["City"] == config.CITY]
    blr.to_csv(config.BLR_FEATURES_CSV, index=False)
    print(f"\nAll cities: {len(df)} rows, {df['City'].nunique()} cities -> {config.ALL_FEATURES_CSV.name}")
    print(f"{config.CITY}: {len(blr)} rows, {blr['Date'].min().date()} to {blr['Date'].max().date()}"
          f" -> {config.BLR_FEATURES_CSV.name}")


if __name__ == "__main__":
    main()
