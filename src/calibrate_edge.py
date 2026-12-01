"""Choose the edge node's spike thresholds from CLEAN TRAINING-PERIOD data only.

The edge calls a reading a spike when it is far from the recent median in two ways: a robust z-score
above Z_LIMIT AND a ratio to the median above a per-field limit (SPIKE_RATIO in edge_node.py).
The ratio limit is the knob. Too low and good readings get flagged; too high and real spikes slip through.

Rule (stated before looking at any fault results):
    for each field, use the SMALLEST ratio on the grid whose false-flag rate on clean
    training-period readings is at most FALSE_FLAG_BUDGET (1%). If none qualifies, use the largest.

The PM2.5-vs-AQI cross-check tolerance (edge_node.PM25_AQI_TOL) follows the same rule, but on a recent window of
clean readings, not on all training years. Why: in Bengaluru in 2016-2017 the source data is inconsistent (PM2.5 of
100-240 next to an AQI of 60-80), so a tolerance fitted on all years would be loose enough to ignore the check.
Two windows are available:
  * the adopted one for the main results: Bengaluru from 2018-01-01 (498 readings), which gives 50. It was
    hand-picked after seeing the 2016-2017 problem.
  * a portable rule for other cities and cutoffs: the most recent CROSSCHECK_WINDOW (500) readings. At the main
    cutoff this gives 30, not 50: 30 flags 5 of 500 readings (1.0%, just inside the budget) and 5 of 498 is just
    outside. That knife edge is real, so the main results are re-run with both values (see RESULTS.md).
The grid was not changed to get a nicer number.

Only rows of the chosen city before the train/test cutoff are used. The test period is never touched here.
Run:  python -m src.calibrate_edge      (prints the table, writes report/assets/edge_thresholds.csv)
"""
from collections import Counter

import pandas as pd

from src import config, edge_node
from src.data_prep import load_clean
from src.mqtt_publisher import SensorReplay
from src.train_model import load_data, split_by_date

RATIO_GRID = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
TOL_GRID = [0, 15, 30, 50, 100, 150, 200, 300]   # AQI points the PM2.5 sub-index may exceed the AQI by
ADOPTED_WINDOW_START = "2018-01-01"   # Bengaluru cross-check window of the main results (hand-picked, see above)
CROSSCHECK_WINDOW = 500          # calibrate the cross-check on the most recent 500 clean readings (with PM2.5 and AQI)
FALSE_FLAG_BUDGET = 1.0          # percent of clean readings that may be falsely flagged, per field


def false_flag_rates(rows, ratio, city=config.CITY, **edge_kwargs):
    """% of clean readings flagged as a spike, per field, when every field uses this ratio.
    edge_kwargs: other detector settings to test (z_limit, sigma_rel_floor, sigma_abs_floor)."""
    edge = edge_node.EdgeProcessor(repair=True, city=city, spike_ratio={f: ratio for f in edge_node.FIELDS},
                                   **edge_kwargs)
    counts, n = Counter(), 0
    for msg in SensorReplay(rows, city=city).messages():
        for out in edge.process(msg):
            n += 1
            counts.update(fl[6:] for fl in out["flags"] if fl.startswith("spike_"))
    return {f: 100 * counts[f] / n for f in edge_node.FIELDS}, n


def tolerance_rates(window):
    """% of clean readings (with both PM2.5 and AQI) whose PM2.5 sub-index exceeds AQI by more than tol."""
    both = window.dropna(subset=["PM2.5", "AQI"])
    gap = both["PM2.5"].map(edge_node.pm25_subindex) - both["AQI"]
    return {tol: 100 * float((gap > tol).mean()) for tol in TOL_GRID}


def calibrate(city=config.CITY, cutoff=None, crosscheck_from=None, **edge_kwargs):
    """Ratios (per field) and cross-check tolerance for one city, from its clean readings before `cutoff`.
    crosscheck_from: start date of the cross-check window; default is the portable rule (latest 500 readings)."""
    if cutoff is None:
        _, _, cutoff = split_by_date(load_data())
    train = load_clean()
    train = train[(train["City"] == city) & (train["Date"] < cutoff)]
    table = {}
    for ratio in RATIO_GRID:
        rates, n = false_flag_rates(train, ratio, city, **edge_kwargs)
        table[ratio] = rates
    table = pd.DataFrame(table).T                      # rows: ratio, columns: field
    table.index.name = "ratio"
    chosen = {}
    for field in edge_node.FIELDS:
        ok = [r for r in RATIO_GRID if table.loc[r, field] <= FALSE_FLAG_BUDGET]
        chosen[field] = min(ok) if ok else max(RATIO_GRID)
    both = train.dropna(subset=["PM2.5", "AQI"])
    window = both[both["Date"] >= crosscheck_from] if crosscheck_from else both.tail(CROSSCHECK_WINDOW)
    tol_all = tolerance_rates(both)                    # all training years (for comparison)
    tol_rates = tolerance_rates(window)                # the window the rule uses
    ok = [t for t in TOL_GRID if tol_rates[t] <= FALSE_FLAG_BUDGET]
    recent = tolerance_rates(both.tail(CROSSCHECK_WINDOW))
    ok_recent = [t for t in TOL_GRID if recent[t] <= FALSE_FLAG_BUDGET]
    return {"table": table, "ratios": chosen, "n": n, "cutoff": cutoff, "tol_rates": tol_rates,
            "tol": min(ok) if ok else max(TOL_GRID), "tol_all": tol_all, "window_start": window["Date"].min(),
            "window_n": len(window), "tol_recent500": min(ok_recent) if ok_recent else max(TOL_GRID)}


def main():
    c = calibrate(crosscheck_from=ADOPTED_WINDOW_START)    # the window the main results use
    print(f"False-flag rate (% of {c['n']} clean Bengaluru training readings, before {c['cutoff'].date()}) "
          f"by spike ratio limit:")
    print(c["table"].round(2).to_string())
    print(f"\nRule: smallest ratio with false flags <= {FALSE_FLAG_BUDGET}% per field.")
    print("Chosen:", c["ratios"])
    current = {f: edge_node.SPIKE_RATIO.get(f, edge_node.DEFAULT_SPIKE_RATIO) for f in edge_node.FIELDS}
    print("edge_node.SPIKE_RATIO currently uses:", current)
    print("Matches the calibration:", current == c["ratios"])
    print("\nPM2.5 vs AQI cross-check: % of clean readings in the calibration window where PM2.5 sub-index exceeds AQI by more than tol")
    print({t: round(r, 2) for t, r in c["tol_rates"].items()})
    print("Chosen tolerance:", c["tol"], "| edge_node.PM25_AQI_TOL =", edge_node.PM25_AQI_TOL,
          "| matches:", edge_node.PM25_AQI_TOL == c["tol"])
    print(f"(window: {c['window_n']} readings, {c['window_start'].date()} up to the cutoff {c['cutoff'].date()}; "
          f"for comparison, all training years:", {t: round(r, 2) for t, r in c["tol_all"].items()}, ")")
    print(f"Portable rule (latest {CROSSCHECK_WINDOW} readings) would choose: {c['tol_recent500']}  <- knife edge, see top")
    pd.DataFrame({"false flag % (adopted window, 2018-01-01 on)": c["tol_rates"],
                  "false flag % (all training years)": c["tol_all"]}).rename_axis("tolerance").round(3).to_csv(
        config.ASSETS_DIR / "edge_crosscheck_tolerance.csv")
    out = c["table"].round(3).copy()
    out.loc["chosen"] = pd.Series(c["ratios"])
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.ASSETS_DIR / "edge_thresholds.csv")


if __name__ == "__main__":
    main()
