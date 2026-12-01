"""Train Linear Regression and Random Forests, compare with persistence on Bengaluru test rows.
Run:  python -m src.train_model
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.baselines import persistence_predict, regression_metrics
from src.features import FEATURE_BASE

TARGET = "AQI_next"


def load_data():
    return pd.read_csv(config.ALL_FEATURES_CSV, parse_dates=["Date"])


def city_dummy_cols(df):
    return sorted(c for c in df.columns if c.startswith("City_"))


def feature_cols(df, with_city=True):
    """Pollutants + AQI/lag/rolling/calendar features (+ City one-hot columns)."""
    cols = config.POLLUTANTS + FEATURE_BASE
    return cols + city_dummy_cols(df) if with_city else cols


def purge_before(df, cutoff, horizon=1):
    """Rows whose TARGET date (Date + horizon days) is still before `cutoff`. A row dated the day
    before the cutoff has tomorrow's AQI as its answer, which is already in the next period, so it goes."""
    return df[df["Date"] + pd.Timedelta(days=horizon) < cutoff]


def split_by_date(df, test_fraction=config.TEST_FRACTION, horizon=1):
    """Chronological split on the DATE axis (global, all cities): the latest 20% of
    dates are the test set. Nothing is shuffled, so we never train on the future, and training
    rows whose answer falls inside the test period are purged."""
    dates = np.sort(df["Date"].unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * (1 - test_fraction))])
    return purge_before(df, cutoff, horizon), df[df["Date"] >= cutoff], cutoff


def make_rf():
    # Imputer lives inside the pipeline, so its median is learned from training rows only.
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1))])


def make_lr():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("lr", LinearRegression())])


def fit_timed(model, X, y):
    t = time.time()
    model.fit(X, y)
    return time.time() - t


def residual_quantiles(train):
    """Prediction range: fit on the early part of train, then take the 10th/90th percentile of
    (actual - predicted) on the later part (validation). The test set is never touched.
    Residuals use Bengaluru validation rows only: pooled residuals would include noisy cities
    like Delhi and make Bengaluru's range far too wide."""
    dates = np.sort(train["Date"].unique())
    val_start = pd.Timestamp(dates[int(len(dates) * 0.85)])
    fit_part, val_part = purge_before(train, val_start), train[train["Date"] >= val_start]
    val_part = val_part[val_part["City"] == config.CITY]
    cols = feature_cols(train)
    m = make_rf()
    m.fit(fit_part[cols], fit_part[TARGET])
    resid = val_part[TARGET].to_numpy() - m.predict(val_part[cols])
    return float(np.percentile(resid, 10)), float(np.percentile(resid, 90))


def main():
    df = load_data()
    train, test, cutoff = split_by_date(df)
    test_blr = test[test["City"] == config.CITY]
    print(f"Train: {len(train)} rows up to {train['Date'].max().date()} (purged: answers before {cutoff.date()}); "
          f"test: {len(test)} rows from {cutoff.date()} ({len(test_blr)} Bengaluru rows)")

    rows = []
    rows.append(("Persistence", "n/a", 0.0, regression_metrics(test_blr[TARGET], persistence_predict(test_blr))))

    cols = feature_cols(df)
    lr = make_lr()
    t = fit_timed(lr, train[cols], train[TARGET])
    rows.append(("Linear Regression", "pooled", t, regression_metrics(test_blr[TARGET], lr.predict(test_blr[cols]))))

    rf = make_rf()
    t = fit_timed(rf, train[cols], train[TARGET])
    rows.append(("Random Forest", "pooled + City", t, regression_metrics(test_blr[TARGET], rf.predict(test_blr[cols]))))

    # Bengaluru-only: same model, but only Bengaluru training rows and no City columns.
    cols_b = feature_cols(df, with_city=False)
    train_blr = train[train["City"] == config.CITY]
    rf_b = make_rf()
    t = fit_timed(rf_b, train_blr[cols_b], train_blr[TARGET])
    rows.append(("Random Forest", "Bengaluru-only", t, regression_metrics(test_blr[TARGET], rf_b.predict(test_blr[cols_b]))))

    table = pd.DataFrame([{"Model": n, "Trained on": w, "Bengaluru MAE": m["MAE"], "Bengaluru RMSE": m["RMSE"],
                           "Bengaluru R2": m["R2"], "Train time (s)": s} for n, w, s, m in rows])
    print("\nResults on Bengaluru test rows only:")
    print(table.round(3).to_string(index=False))
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(config.ASSETS_DIR / "results_table.csv", index=False)

    lo, hi = residual_quantiles(train)
    print(f"\nValidation residual quantiles (actual - predicted): q10={lo:.2f}, q90={hi:.2f}")

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": rf, "feature_cols": cols, "resid_q10": lo, "resid_q90": hi,
                 "pollutants": config.POLLUTANTS, "split_date": str(cutoff.date())},
                config.MODEL_DIR / "rf_pooled.pkl", compress=3)   # lossless: ~263 MB -> ~49 MB
    print("Saved models/rf_pooled.pkl")


if __name__ == "__main__":
    main()
