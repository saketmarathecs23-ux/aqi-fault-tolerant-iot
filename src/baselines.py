"""Metrics and the persistence baseline ("tomorrow = today").
Run:  python -m src.baselines
"""
import numpy as np

from src import config


def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R2 (formulas from iotell.md section 2.4)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def persistence_predict(df):
    """The dumbest forecast: tomorrow's AQI equals today's AQI."""
    return df["AQI"].to_numpy()


def main():
    # Imported here so baselines.py has no import cycle with train_model.py.
    from src.train_model import load_data, split_by_date
    df = load_data()
    train, test, cutoff = split_by_date(df)
    blr = test[test["City"] == config.CITY]
    m = regression_metrics(blr["AQI_next"], persistence_predict(blr))
    print(f"Split date {cutoff.date()}; Bengaluru test rows: {len(blr)}")
    print("Persistence on Bengaluru test:", {k: round(v, 3) for k, v in m.items()})


if __name__ == "__main__":
    main()
