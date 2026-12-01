"""Where does edge repair work, and where does it break? (follow-up to robustness_experiment.py)

1. Calibration check: the edge thresholds (edge_node.py, chosen by calibrate_edge.py) were chosen on CLEAN data from the
   TRAINING period only. Here we show how often they falsely flag clean readings, per period. The
   test period is reported only as a held-out check; it was not used to choose anything.
2. Spike severity: 10% of messages get a spike of a given size (x1.2 to x8), on AQI or on PM2.5.
   For each size: RMSE with repair OFF / ON, and the share of injected spikes the edge detected.
3. Stuck length: a frozen sensor for 3, 7 or 14 readings. The edge can flag it but not repair it.

Scoring is the same as robustness_experiment.py: every test day, persistence fallback for missing days.
Run:  python -m src.severity_experiment
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.data_prep import load_clean
from src.edge_node import EdgeProcessor
from src.fault_injector import FaultInjector
from src.mqtt_publisher import SensorReplay
from src.robustness_experiment import SEEDS, score_all_days, setup

RATE = 0.10
SPIKE_BANDS = [(1.2, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 8.0)]
SPIKE_FIELDS = ["AQI", "PM2.5"]
STUCK_LENS = [3, 7, 14]


def flagged(feats):
    """(date, field) pairs the edge called a spike, an invalid value or a PM2.5/AQI mismatch."""
    out = set()
    for f in feats:
        for fl in f["flags"]:
            kind, field = fl.split("_", 1)
            if kind in ("spike", "invalid", "mismatch"):
                out.add((f["date"], field))
    return out


def run(replay_rows, truth, predictor, repair, seed, kinds, make_edge=None, rate=RATE, city=config.CITY,
        **fault_settings):
    """One replay. make_edge: optional factory for a different edge/filter (used by filter_comparison.py)."""
    inj = FaultInjector(rate, seed, kinds, **fault_settings)
    edge, feats = (make_edge() if make_edge else EdgeProcessor(repair=repair, city=city)), []
    for msg in SensorReplay(replay_rows, inj, city=city).messages():
        feats += edge.process(msg)
    result = score_all_days(feats, truth, predictor)
    if repair:
        spikes = {(d, field) for d, kind, field in inj.log if kind == "spike"}
        if spikes:
            result["Spikes detected %"] = 100 * len(spikes & flagged(feats)) / len(spikes)
        stuck = {d for d, kind, _ in inj.log if kind == "stuck"}
        if stuck:
            stuck_flags = {f["date"] for f in feats if "stuck_AQI" in f["flags"] or "stuck_reading" in f["flags"]}
            result["Stuck readings flagged %"] = 100 * len(stuck & stuck_flags) / len(stuck)
        drift = {(d, field) for d, kind, field in inj.log if kind == "drift"}
        if drift:
            result["Drift readings flagged %"] = 100 * len(drift & flagged(feats)) / len(drift)
    return result


def cell(replay_rows, truth, predictor, label, kinds, **fault_settings):
    """OFF and ON over all seeds -> one table row."""
    row = dict(label)
    for repair in (False, True):
        runs = pd.DataFrame([run(replay_rows, truth, predictor, repair, s, kinds, **fault_settings) for s in SEEDS])
        mode = "ON" if repair else "OFF"
        row[f"RMSE {mode}"], row[f"RMSE {mode} std"] = runs["RMSE"].mean(), runs["RMSE"].std()
        for c in ("Spikes detected %", "Stuck readings flagged %"):
            if c in runs:
                row[c] = runs[c].mean()
    return row


def calibration(cutoff):
    """False flags on clean data (no faults injected), training period vs test period."""
    clean = load_clean()
    blr = clean[clean["City"] == config.CITY]
    rows = []
    for period, part in (("training period (used to set thresholds)", blr[blr["Date"] < cutoff]),
                         ("test period (held out)", blr[blr["Date"] >= cutoff])):
        edge, feats = EdgeProcessor(repair=True), []
        for msg in SensorReplay(part).messages():
            feats += edge.process(msg)
        flags = [fl for f in feats for fl in f["flags"]]
        n = len(feats)
        rows.append({"Period": period, "Readings": n,
                     "AQI falsely flagged %": 100 * sum(fl in ("spike_AQI", "invalid_AQI") for fl in flags) / n,
                     "Pollutant values falsely flagged %": 100 * sum(fl.startswith(("spike_", "invalid_", "mismatch_"))
                                                                     and not fl.endswith("_AQI") for fl in flags)
                     / (n * len(config.POLLUTANTS)),
                     "Stuck flags": sum(fl == "stuck_AQI" for fl in flags)})
    return pd.DataFrame(rows)


def main():
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    replay_rows, truth, cutoff = setup()
    predictor = Predictor()
    edge, feats = EdgeProcessor(repair=True), []
    for msg in SensorReplay(replay_rows).messages():
        feats += edge.process(msg)
    clean_rmse = score_all_days(feats, truth, predictor)["RMSE"]

    print("1) Edge thresholds on CLEAN data (no faults): how often is a good reading flagged?")
    cal = calibration(cutoff)
    print(cal.round(2).to_string(index=False))
    cal.round(3).to_csv(config.ASSETS_DIR / "edge_calibration.csv", index=False)

    print(f"\n2) Spike severity ({RATE:.0%} of messages spiked, {len(SEEDS)} seeds, RMSE over all test days):")
    spikes = pd.DataFrame([cell(replay_rows, truth, predictor, {"Field": field, "Spike size": f"x{lo:g}-{hi:g}"},
                                ["spike"], spike_range=(lo, hi), spike_fields=[field])
                           for field in SPIKE_FIELDS for lo, hi in SPIKE_BANDS])
    print(spikes.round(2).to_string(index=False))
    spikes.round(3).to_csv(config.ASSETS_DIR / "severity_spikes.csv", index=False)

    print(f"\n3) Stuck sensor length ({RATE:.0%} of messages start a stuck event):")
    stuck = pd.DataFrame([cell(replay_rows, truth, predictor, {"Stuck length (readings)": n}, ["stuck"], stuck_len=n)
                          for n in STUCK_LENS])
    print(stuck.round(2).to_string(index=False))
    stuck.round(3).to_csv(config.ASSETS_DIR / "severity_stuck.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(SPIKE_BANDS))
    names = [f"x{lo:g}-{hi:g}" for lo, hi in SPIKE_BANDS]
    for field, style in zip(SPIKE_FIELDS, ("-", "--")):
        t = spikes[spikes["Field"] == field]
        axes[0].plot(x, t["RMSE OFF"], style, marker="o", color="tab:red", label=f"{field} spikes, repair OFF")
        axes[0].plot(x, t["RMSE ON"], style, marker="o", color="tab:green", label=f"{field} spikes, repair ON")
        axes[1].plot(x, t["Spikes detected %"], style, marker="o", color="tab:blue", label=f"{field} spikes")
    axes[0].axhline(clean_rmse, color="grey", ls=":", label=f"no faults ({clean_rmse:.2f})")
    axes[0].set_xticks(x, names); axes[0].set_xlabel("Spike size"); axes[0].set_ylabel("Next-day RMSE")
    axes[0].set_title(f"Error vs spike size ({RATE:.0%} of messages)"); axes[0].legend(fontsize=8)
    axes[1].set_xticks(x, names); axes[1].set_xlabel("Spike size"); axes[1].set_ylabel("% of spikes detected")
    axes[1].set_ylim(0, 105); axes[1].set_title("Edge detection rate"); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "severity.png", dpi=150); plt.close()
    print(f"\nSaved edge_calibration.csv, severity_spikes.csv, severity_stuck.csv and severity.png to report/assets/")


if __name__ == "__main__":
    main()
