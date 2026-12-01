"""Headline IoT result: how does next-day prediction error grow with sensor faults, and how much
does the edge layer's repair help?

For each fault rate (0, 5, 10, 20% of messages starting a fault event) and each edge mode
(repair OFF / ON) the Bengaluru TEST period is replayed through FaultInjector -> EdgeProcessor ->
Predictor (the same classes the MQTT nodes use), over several seeds. EVERY test day is scored
against the true next-day AQI; a day with no prediction gets a persistence fallback (see
score_all_days), so lost data costs accuracy. Results are averaged over seeds (mean +- std).

Run:  python -m src.robustness_experiment
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.data_prep import build_features, load_clean
from src.edge_node import EdgeProcessor
from src.fault_injector import KINDS, FaultInjector
from src.mqtt_publisher import SensorReplay
from src.train_model import TARGET, split_by_date, load_data

RATES = [0.0, 0.05, 0.10, 0.20]
SEEDS = [1, 2, 3, 4, 5]
WARMUP_ROWS = 7           # replay starts a week before the test period so predictions begin on day 1


def setup(city=config.CITY, cutoff=None, end=None):
    """Rows of one city to replay and the true next-day AQI for every test day (cutoff <= date < end).
    Defaults: Bengaluru and the project's train/test cutoff. Other cities and cutoffs are used by
    generalisation.py (second cities, rolling origins)."""
    if cutoff is None:
        _, _, cutoff = split_by_date(load_data())
    clean = load_clean()
    rows = clean[clean["City"] == city].reset_index(drop=True)
    first = int((rows["Date"] >= cutoff).idxmax())
    replay_rows = rows.iloc[max(0, first - WARMUP_ROWS):]
    full = build_features(clean)
    truth = full[(full["City"] == city) & (full["Date"] >= cutoff)].set_index("Date")[TARGET]
    if end is not None:
        replay_rows, truth = replay_rows[replay_rows["Date"] < end], truth[truth.index < end]
    return replay_rows, truth, cutoff


def score_all_days(feats, truth, predictor):
    """Score EVERY test day, not just the days that got a prediction (otherwise losing data would
    look free). For each day:
      - the model's prediction for it (the last one emitted, if a duplicate produced two), or
      - if the day got no prediction (dropped / unrepairable), a fallback: persistence from the last
        AQI the pipeline did see before that day ("tomorrow = the last reading we have").
    Returns RMSE / MAE over all days, the share of days the model predicted, and predictions emitted."""
    if not feats:
        return {"RMSE": np.nan, "MAE": np.nan, "Days predicted %": 0.0, "Predictions": 0}
    dates = pd.to_datetime([f["date"] for f in feats])
    preds = pd.Series(predictor.predict_batch(feats), index=dates).groupby(level=0).last()
    seen = pd.Series([f["features"]["AQI"] for f in feats], index=dates, dtype=float).dropna()
    last_seen = seen.groupby(level=0).last().sort_index()
    # Last AQI seen strictly before each test day (ffill), or the first one if nothing came earlier (bfill).
    fallback = last_seen.reindex(last_seen.index.union(truth.index)).ffill().shift(1).bfill()
    final = preds.reindex(truth.index).fillna(fallback.reindex(truth.index))
    err = truth.to_numpy() - final.to_numpy()
    in_test = [d for d in dates if d in truth.index]
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err))),
            "Days predicted %": 100 * len(set(in_test)) / len(truth), "Predictions": len(in_test)}


def run_once(replay_rows, truth, cutoff, predictor, rate, repair, seed, kinds=KINDS):
    injector = FaultInjector(rate, seed, kinds)
    edge = EdgeProcessor(repair=repair)
    feats = []
    for msg in SensorReplay(replay_rows, injector).messages():
        feats += edge.process(msg)
    return score_all_days(feats, truth, predictor)


def sweep(replay_rows, truth, cutoff, predictor, rates, kinds=KINDS):
    rows = []
    for rate in rates:
        for repair in (False, True):
            runs = pd.DataFrame([run_once(replay_rows, truth, cutoff, predictor, rate, repair, s, kinds)
                                 for s in SEEDS])
            rows.append({"Fault rate": f"{rate:.0%}", "Edge repair": "ON" if repair else "OFF",
                         "RMSE mean": runs["RMSE"].mean(), "RMSE std": runs["RMSE"].std(),
                         "MAE mean": runs["MAE"].mean(), "Days predicted %": runs["Days predicted %"].mean(),
                         "Predictions": runs["Predictions"].mean()})
    return pd.DataFrame(rows)


def main():
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    replay_rows, truth, cutoff = setup()
    predictor = Predictor()
    print(f"Test period from {cutoff.date()}: {len(truth)} Bengaluru days; {len(SEEDS)} seeds per cell; "
          f"fault rate = share of messages that start a fault event (types: {', '.join(KINDS)})\n")

    table = sweep(replay_rows, truth, cutoff, predictor, RATES)
    wide = table.pivot(index="Fault rate", columns="Edge repair", values=["RMSE mean", "RMSE std"])
    print("Robustness table: next-day RMSE on Bengaluru test days (mean +- std over seeds)")
    print("| Fault rate | Edge repair OFF (RMSE) | Edge repair ON (RMSE) |\n|---|---|---|")
    for rate in table["Fault rate"].unique():
        cells = [f"{wide.loc[rate, ('RMSE mean', m)]:.2f} +- {wide.loc[rate, ('RMSE std', m)]:.2f}" for m in ("OFF", "ON")]
        print(f"| {rate} | {cells[0]} | {cells[1]} |")
    print("\nFull table (MAE, share of test days that received a prediction, predictions emitted):")
    print(table.round(2).to_string(index=False))
    table.round(3).to_csv(config.ASSETS_DIR / "robustness_table.csv", index=False)

    # Which faults does repair actually fix? Each type alone at 10%.
    per_kind = []
    for kind in KINDS:
        t = sweep(replay_rows, truth, cutoff, predictor, [0.10], kinds=[kind])
        per_kind.append({"Fault (10% alone)": kind, "RMSE OFF": t.loc[t["Edge repair"] == "OFF", "RMSE mean"].item(),
                         "RMSE ON": t.loc[t["Edge repair"] == "ON", "RMSE mean"].item(),
                         "Days predicted % OFF": t.loc[t["Edge repair"] == "OFF", "Days predicted %"].item(),
                         "Days predicted % ON": t.loc[t["Edge repair"] == "ON", "Days predicted %"].item()})
    per_kind = pd.DataFrame(per_kind)
    print("\nPer fault type, 10% rate, one type at a time:")
    print(per_kind.round(2).to_string(index=False))
    per_kind.round(3).to_csv(config.ASSETS_DIR / "robustness_by_fault.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, color in (("OFF", "tab:red"), ("ON", "tab:green")):
        t = table[table["Edge repair"] == mode]
        x = [float(r.strip("%")) for r in t["Fault rate"]]
        axes[0].errorbar(x, t["RMSE mean"], yerr=t["RMSE std"], marker="o", capsize=3, color=color,
                         label=f"repair {mode}")
        axes[1].plot(x, t["Days predicted %"], marker="o", color=color, label=f"repair {mode}")
    axes[0].set_xlabel("Fault rate (%)"); axes[0].set_ylabel("Next-day RMSE (Bengaluru)")
    axes[0].set_title("Prediction error vs sensor fault rate"); axes[0].legend()
    axes[1].set_xlabel("Fault rate (%)"); axes[1].set_ylabel("% of test days with a prediction")
    axes[1].set_title("Availability"); axes[1].legend()
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "robustness.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(per_kind))
    ax.bar(x - 0.2, per_kind["RMSE OFF"], 0.4, color="tab:red", label="repair OFF")
    ax.bar(x + 0.2, per_kind["RMSE ON"], 0.4, color="tab:green", label="repair ON")
    ax.set_xticks(x, per_kind["Fault (10% alone)"]); ax.set_ylabel("RMSE"); ax.legend()
    ax.set_title("Which faults does edge repair fix? (10% rate, one type at a time)")
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "robustness_by_fault.png", dpi=150); plt.close()
    print(f"\nSaved robustness_table.csv, robustness_by_fault.csv and 2 plots to report/assets/")


if __name__ == "__main__":
    main()
