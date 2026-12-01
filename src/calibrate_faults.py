"""Calibrate the edge node's two answers to stuck sensors and drift, from CLEAN TRAINING-PERIOD data only.

1. Stuck sensor. A frozen sensor repeats the whole previous reading. An exact repeat of every field almost never
   happens in clean data (1 reading in 24,824 over all cities), so detection needs no threshold. What is calibrated
   is the STAND-IN value. Keeping the frozen value is just persistence, which gets worse with every extra day. A
   better guess shrinks it toward the recent mean:
        estimate = w * last_good_value + (1 - w) * mean_of_last_14_good_values
   w depends on the lead (days since the last good reading): w(1) ~ 0.5, falling toward 0.1. For each lead bucket the
   weight is the least-squares fit on clean training data, pooled over all fields with each field scaled by its own
   recent mean (so one table serves every pollutant).

2. Drift in the reported AQI. By CPCB's definition the AQI is the highest pollutant sub-index, so the AQI can be rebuilt
   from the pollutants the node also reports (src/cpcb.py). On clean data the reported AQI sits slightly ABOVE the rebuilt
   one (some pollutants are not in the dataset), by a typical OFFSET (the median of AQI - rebuilt). A drifting AQI grows
   further above it. The check flags an AQI that exceeds rebuilt + OFFSET by more than RECON_TOL, and repairs it as
   rebuilt + OFFSET. RECON_TOL follows the same rule as the other thresholds: the smallest value on the grid whose false-flag
   rate on clean training readings is at most 1%, on the same window as the PM2.5 cross-check (2018-01-01 to the cutoff).

Only rows of the chosen city before the train/test cutoff are used. Run:  python -m src.calibrate_faults
"""
import numpy as np
import pandas as pd

from src import config, edge_node
from src.calibrate_edge import ADOPTED_WINDOW_START, CROSSCHECK_WINDOW, FALSE_FLAG_BUDGET
from src.cpcb import aqi_from_pollutants
from src.data_prep import load_clean
from src.train_model import load_data, split_by_date

RECON_TOL_GRID = [10, 20, 30, 40, 50, 60, 80, 100, 150, 200]
LEAD_BUCKETS = {1: (1, 1), 2: (2, 2), 3: (3, 3), 4: (4, 7), 8: (8, 14)}     # key = first lead of the bucket
MEAN_DAYS = 14
FIELDS = ["AQI"] + config.POLLUTANTS


def training_window(city, cutoff, start):
    d = load_clean()
    d = d[(d["City"] == city) & (d["Date"] < cutoff)]
    return d[d["Date"] >= start] if start else d


def recon_gap(window):
    """Reported AQI minus the AQI rebuilt from the pollutants, for the readings where it can be rebuilt."""
    rec = pd.Series([aqi_from_pollutants({f: r[f] for f in config.POLLUTANTS}) for _, r in window.iterrows()],
                    index=window.index)
    return (window["AQI"] - rec)[rec.notna() & window["AQI"].notna()]


def calibrate_recon(city=config.CITY, cutoff=None, start=ADOPTED_WINDOW_START):
    """Offset and tolerance of the full-AQI check. start=None: the portable rule (latest 500 readings)."""
    if cutoff is None:
        _, _, cutoff = split_by_date(load_data())
    train = training_window(city, cutoff, None)
    window = train[train["Date"] >= start] if start else train.tail(CROSSCHECK_WINDOW)
    gap = recon_gap(window)
    offset = float(gap.median())
    excess = gap - offset
    rates = {t: 100 * float((excess > t).mean()) for t in RECON_TOL_GRID}
    ok = [t for t in RECON_TOL_GRID if rates[t] <= FALSE_FLAG_BUDGET]
    return {"offset": offset, "tol": min(ok) if ok else max(RECON_TOL_GRID), "rates": rates, "n": len(gap),
            "window_start": window["Date"].min(), "cutoff": cutoff}


def calibrate_stuck(city=config.CITY, cutoff=None, start=ADOPTED_WINDOW_START):
    """Weight on the last good value for each lead bucket, pooled over all fields (each scaled by its recent mean)."""
    if cutoff is None:
        _, _, cutoff = split_by_date(load_data())
    train = training_window(city, cutoff, start)
    sums = {k: [0.0, 0.0] for k in LEAD_BUCKETS}           # sum(x*y), sum(x*x) per bucket
    aqi = {k: {"n": 0, "persist": 0.0, "mean": 0.0, "blend": 0.0} for k in LEAD_BUCKETS}
    series = {}
    for f in FIELDS:
        s = train.set_index("Date")[f]
        series[f] = s.reindex(pd.date_range(s.index.min(), s.index.max()))
    # first pass: weights
    for f, s in series.items():
        last = s.shift(1)
        mean = s.shift(1).rolling(MEAN_DAYS, min_periods=10).mean()
        for key, (lo, hi) in LEAD_BUCKETS.items():
            for j in range(lo, hi + 1):
                tgt = s.shift(-(j - 1))
                df = pd.DataFrame({"last": last, "mean": mean, "tgt": tgt}).dropna()
                df = df[df["mean"] > 0]
                x, y = (df["last"] - df["mean"]) / df["mean"], (df["tgt"] - df["mean"]) / df["mean"]
                sums[key][0] += float((x * y).sum())
                sums[key][1] += float((x * x).sum())
    weights = {k: float(np.clip(sxy / sxx, 0, 1)) for k, (sxy, sxx) in sums.items()}
    # second pass: how much better the blend is for the AQI itself (the table in the report)
    s = series["AQI"]
    last, mean = s.shift(1), s.shift(1).rolling(MEAN_DAYS, min_periods=10).mean()
    for key, (lo, hi) in LEAD_BUCKETS.items():
        for j in range(lo, hi + 1):
            df = pd.DataFrame({"last": last, "mean": mean, "tgt": s.shift(-(j - 1))}).dropna()
            blend = weights[key] * df["last"] + (1 - weights[key]) * df["mean"]
            a = aqi[key]
            a["n"] += len(df)
            a["persist"] += float(((df["tgt"] - df["last"]) ** 2).sum())
            a["mean"] += float(((df["tgt"] - df["mean"]) ** 2).sum())
            a["blend"] += float(((df["tgt"] - blend) ** 2).sum())
    table = pd.DataFrame({f"leads {lo}-{hi}" if hi > lo else f"lead {lo}":
                          {"weight on last value": weights[k], "RMSE keep frozen value": np.sqrt(aqi[k]["persist"] / aqi[k]["n"]),
                           "RMSE recent mean": np.sqrt(aqi[k]["mean"] / aqi[k]["n"]),
                           "RMSE blend": np.sqrt(aqi[k]["blend"] / aqi[k]["n"])}
                          for k, (lo, hi) in LEAD_BUCKETS.items()}).T
    return {"weights": weights, "table": table, "cutoff": cutoff}


def main():
    r = calibrate_recon()
    print(f"Full-AQI check: {r['n']} clean readings, {r['window_start'].date()} to {r['cutoff'].date()}")
    print(f"  typical offset (reported AQI minus AQI rebuilt from pollutants): {r['offset']:.1f}")
    print("  % of readings with AQI above rebuilt + offset by more than tol:", {t: round(v, 2) for t, v in r["rates"].items()})
    print(f"  chosen tolerance {r['tol']} (edge_node.RECON_TOL = {edge_node.RECON_TOL}, offset constant = "
          f"{edge_node.RECON_OFFSET}) | matches: {edge_node.RECON_TOL == r['tol'] and round(r['offset'], 1) == edge_node.RECON_OFFSET}")
    p = calibrate_recon(start=None)
    print(f"  portable rule (latest {CROSSCHECK_WINDOW} readings) would choose tolerance {p['tol']}, offset {p['offset']:.1f}")
    s = calibrate_stuck()
    print("\nStuck-sensor stand-in: weight on the last good value by lead (days since the last good reading)")
    print(s["table"].round(2).to_string())
    w = {k: round(v, 2) for k, v in s["weights"].items()}
    print("calibrated weights:", w, "| edge_node.STUCK_WEIGHTS =", edge_node.STUCK_WEIGHTS,
          "| matches:", edge_node.STUCK_WEIGHTS == w)
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"false flag %": r["rates"]}).rename_axis("tolerance").round(3).to_csv(
        config.ASSETS_DIR / "edge_recon_tolerance.csv")
    s["table"].round(3).to_csv(config.ASSETS_DIR / "edge_stuck_weights.csv")


if __name__ == "__main__":
    main()
