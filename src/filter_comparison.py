"""Is our edge filter better than the standard outlier filters? (answers "why not just use a Hampel filter?")

Every method runs through the SAME pipeline: same fault injector and seeds, same dedupe / reordering /
invalid-value handling (EdgeProcessor), same saved model, same scoring (every test day, persistence fallback).
Only the spike detection and repair differ:

  No spike filter       invalid values and duplicates are still handled, nothing else
  Rolling median        every value is replaced by the median of the last 7 readings (incl. today)
  Hampel (t=3)          textbook Hampel: |x - median| > 3 * 1.4826 * MAD of the last 7 readings
                        -> replaced by that median. No floors, no ratio test.
  Hampel (calibrated)   the same filter, but with the threshold t chosen PER FIELD from clean
                        training-period data by the same rule as our edge (smallest t on its grid that
                        falsely flags at most 1% of clean readings). This is the fair comparison.
  Edge, ratio rule      our edge node without the PM2.5-vs-AQI cross-check (an ablation)
  Edge (ours)           the full edge node
  Cross-check only      no spike filter, but the PM2.5-vs-AQI cross-check (isolates its contribution)
  Hampel (cal.) + cc    the calibrated Hampel filter PLUS the same cross-check (is the cross-check the whole story?)

Run:  python -m src.filter_comparison          (all methods, about 30 minutes)
      python -m src.filter_comparison --add    (only the two cross-check variants; merged into the existing CSVs)
      python -m src.filter_comparison --mixed-pm25   (only: all five fault types, with spikes on AQI *and* PM2.5)
Each writes its CSVs (filter_*.csv) and the plots to report/assets/.
"""
import argparse
import math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.data_prep import load_clean
from src.edge_node import FIELDS, HISTORY, MIN_HISTORY, EdgeProcessor
from src.fault_injector import KINDS
from src.mqtt_publisher import SensorReplay
from src.robustness_experiment import SEEDS, setup
from src.severity_experiment import SPIKE_BANDS, SPIKE_FIELDS, run

HAMPEL_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0]
FALSE_FLAG_BUDGET = 1.0          # same budget as calibrate_edge.py
MIXED_RATES = [0.10, 0.20]


class FilterEdge(EdgeProcessor):
    """EdgeProcessor with the spike detection replaced by a standard filter. Everything else is inherited."""

    def __init__(self, method, hampel_t=3.0, crosscheck=False, city=config.CITY, pm25_tol=None):
        super().__init__(repair=True, crosscheck=crosscheck, city=city, pm25_tol=pm25_tol)
        self.method = method
        self.hampel_t = hampel_t if isinstance(hampel_t, dict) else {f: hampel_t for f in FIELDS}

    def _replacement(self, field, v, hist):
        """The value to use instead of v, or None to keep v."""
        if self.method == "none" or len(hist) < MIN_HISTORY:
            return None
        if self.method == "median":
            window = hist[-(HISTORY - 1):] + [v]
            med = float(np.median(window))
            return med if med != v else None
        s = pd.Series(hist[-HISTORY:])                       # "hampel"
        med = float(s.median())
        sigma = 1.4826 * float((s - med).abs().median())
        return med if abs(v - med) > self.hampel_t[field] * sigma else None

    def _clean(self, date, values):
        flags, repaired = [], dict(values)
        for f in FIELDS:
            v = values[f]
            if self._invalid(f, v):
                last_ok = self._history(f, date, "values")
                flags.append(f"invalid_{f}")
                repaired[f] = last_ok[-1] if last_ok else math.nan
            elif not math.isnan(v):
                new = self._replacement(f, v, self._history(f, date, "raw"))
                if new is not None:
                    flags.append(f"spike_{f}")
                    repaired[f] = new
        self._crosscheck(date, values, flags, repaired)       # no-op unless crosscheck=True
        return repaired, flags


def hampel_false_flags(rows, t, city=config.CITY):
    """% of clean readings flagged as a spike, per field, with every field using threshold t."""
    edge, counts, n = FilterEdge("hampel", t, city=city), Counter(), 0
    for msg in SensorReplay(rows, city=city).messages():
        for out in edge.process(msg):
            n += 1
            counts.update(fl[6:] for fl in out["flags"] if fl.startswith("spike_"))
    return {f: 100 * counts[f] / n for f in FIELDS}


def calibrate_hampel(train, city=config.CITY):
    """Smallest t per field with <= 1% false flags on clean training-period readings."""
    table = pd.DataFrame({t: hampel_false_flags(train, t, city) for t in HAMPEL_GRID}).T
    table.index.name = "t"
    chosen = {}
    for f in FIELDS:
        ok = [t for t in HAMPEL_GRID if table.loc[t, f] <= FALSE_FLAG_BUDGET]
        chosen[f] = min(ok) if ok else max(HAMPEL_GRID)
    return table, chosen


def clean_flag_rates(make_edge, part):
    """On clean data: % of AQI readings and % of pollutant values the method changed or flagged."""
    edge, flags, n = make_edge(), [], 0
    for msg in SensorReplay(part).messages():
        for out in edge.process(msg):
            n += 1
            flags += out["flags"]
    kinds = ("spike_", "invalid_", "mismatch_")
    return (100 * sum(f in ("spike_AQI", "invalid_AQI") for f in flags) / n,
            100 * sum(f.startswith(kinds) and not f.endswith("_AQI") for f in flags) / (n * len(config.POLLUTANTS)))


def methods(hampel_t, city=config.CITY, edge_kwargs=None):
    """The compared methods. city / edge_kwargs (spike_ratio, pm25_tol, ...) let another city use its own
    calibrated settings; the defaults are the Bengaluru ones."""
    ek = dict(edge_kwargs or {})
    tol = ek.get("pm25_tol")
    ek_ratio = {k: v for k, v in ek.items() if k != "pm25_tol"}
    return {"No spike filter": lambda: FilterEdge("none", city=city),
            "Rolling median": lambda: FilterEdge("median", city=city),
            "Hampel (t=3)": lambda: FilterEdge("hampel", 3.0, city=city),
            "Hampel (calibrated)": lambda: FilterEdge("hampel", hampel_t, city=city),
            "Edge, ratio rule only": lambda: EdgeProcessor(repair=True, crosscheck=False, city=city, **ek_ratio),
            "Edge (ours)": lambda: EdgeProcessor(repair=True, city=city, **ek),
            "Cross-check only": lambda: FilterEdge("none", crosscheck=True, city=city, pm25_tol=tol),
            "Hampel (cal.) + cross-check": lambda: FilterEdge("hampel", hampel_t, crosscheck=True, city=city,
                                                               pm25_tol=tol)}


NEW_METHODS = ["Cross-check only", "Hampel (cal.) + cross-check"]


def mean_std(make_edge, replay_rows, truth, predictor, kinds, rate, **settings):
    runs = pd.DataFrame([run(replay_rows, truth, predictor, True, s, kinds, make_edge=make_edge, rate=rate, **settings)
                         for s in SEEDS])
    det = runs["Spikes detected %"].mean() if "Spikes detected %" in runs else np.nan
    return runs["RMSE"].mean(), runs["RMSE"].std(), det


# Colour-blind-validated categorical slots (blue, aqua, orange, yellow, magenta) + neutral grey for "no filter".
STYLE = {"No spike filter": ("#8a8985", "--", "x"), "Rolling median": ("#e87ba4", "-", "v"),
         "Hampel (t=3)": ("#eda100", "-", "s"), "Hampel (calibrated)": ("#eb6834", "-", "D"),
         "Edge, ratio rule only": ("#1baf7a", "-", "^"), "Edge (ours)": ("#2a78d6", "-", "o"),
         "Cross-check only": ("#6250d6", "-", "P"), "Hampel (cal.) + cross-check": ("#0ca30c", "-", "*")}


def plot(spikes, no_fault_rmse, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    names = [f"x{lo:g}-{hi:g}" for lo, hi in SPIKE_BANDS]
    for ax, field in zip(axes, SPIKE_FIELDS):
        ax.set_facecolor("#fcfcfb")
        for method, (color, ls, marker) in STYLE.items():
            d = spikes[(spikes["Field"] == field) & (spikes["Method"] == method)]
            ax.plot(range(len(names)), d["RMSE"], color=color, ls=ls, marker=marker, lw=2, ms=7,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.2, label=method)
        ax.axhline(no_fault_rmse, color="#52514e", lw=1, ls=":", label=f"no faults ({no_fault_rmse:.2f})")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(f"{field} spikes (10% of messages)", color="#0b0b0b", fontsize=11, loc="left")
        ax.set_xlabel("spike size (multiple of the true value)", color="#52514e")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#52514e")
    axes[0].set_ylabel("next-day RMSE over all test days", color="#52514e")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor="#0b0b0b")
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()


def mixed_with_pm25(all_methods, replay_rows, truth, predictor):
    """All five fault types at 10% and 20%, where each spike hits AQI or PM2.5 (chosen at random).
    The default mixed-fault table only spikes AQI, so it never exercised the PM2.5 cross-check."""
    methods_here = {"Repair OFF (naive)": lambda: EdgeProcessor(repair=False), **all_methods}
    rows = []
    for rate in MIXED_RATES:
        for name, make in methods_here.items():
            runs = pd.DataFrame([run(replay_rows, truth, predictor, True, s, KINDS, make_edge=make, rate=rate,
                                     spike_fields=["AQI", "PM2.5"]) for s in SEEDS])
            rows.append({"Fault rate": f"{rate:.0%}", "Method": name, "RMSE": runs["RMSE"].mean(),
                         "RMSE std": runs["RMSE"].std(),
                         "Spikes detected %": runs["Spikes detected %"].mean() if "Spikes detected %" in runs else np.nan})
            print(f"  {rate:.0%} {name:<28} {rows[-1]['RMSE']:6.2f} +- {rows[-1]['RMSE std']:.2f}   "
                  f"spikes detected {rows[-1]['Spikes detected %']:.0f}%", flush=True)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(config.ASSETS_DIR / "filter_mixed_pm25.csv", index=False)
    return out


def merge_csv(path, new, sort_keys=()):
    """Write `new` into the CSV, replacing any earlier rows of the same methods and keeping the rest."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["Method"].isin(new["Method"].unique())], new], ignore_index=True)
    rank = {m: i for i, m in enumerate(STYLE)}
    new = new.assign(_r=new["Method"].map(rank)).sort_values(list(sort_keys) + ["_r"], kind="stable").drop(columns="_r")
    new.round(3).to_csv(path, index=False)
    return new


def main(add_only=False, mixed_pm25=False):
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    replay_rows, truth, cutoff = setup()
    predictor = Predictor()
    clean = load_clean()
    blr = clean[clean["City"] == config.CITY]
    train, test = blr[blr["Date"] < cutoff], blr[blr["Date"] >= cutoff]
    thr_path = config.ASSETS_DIR / "filter_hampel_thresholds.csv"

    if add_only and thr_path.exists():                 # reuse the saved thresholds so the Hampel filter is identical
        hampel_t = pd.read_csv(thr_path, index_col=0).loc["chosen"].astype(float).to_dict()
        print("0) Hampel thresholds read from filter_hampel_thresholds.csv:", hampel_t, flush=True)
    else:
        print("0) Hampel threshold per field, chosen on clean TRAINING data (smallest t with <= 1% false flags):", flush=True)
        table, hampel_t = calibrate_hampel(train)
        print(table.round(2).to_string())
        print("Chosen t:", hampel_t, flush=True)
        out = table.round(3).copy()
        out.loc["chosen"] = pd.Series(hampel_t)
        out.to_csv(thr_path)

    all_methods = methods(hampel_t)
    if mixed_pm25:
        print(f"\n4) Mixed faults (all five types) where spikes hit AQI or PM2.5, {len(SEEDS)} seeds, RMSE over all test days:", flush=True)
        mixed_with_pm25(all_methods, replay_rows, truth, predictor)
        print("\nSaved filter_mixed_pm25.csv to report/assets/")
        return
    todo = {n: all_methods[n] for n in NEW_METHODS} if add_only else all_methods

    print("\n1) Clean data: how much does each filter touch good readings, and what does that cost? (no faults)", flush=True)
    rows = []
    for name, make in todo.items():
        a_tr, p_tr = clean_flag_rates(make, train)
        a_te, p_te = clean_flag_rates(make, test)
        r = run(replay_rows, truth, predictor, True, 0, KINDS, make_edge=make, rate=0.0)["RMSE"]
        rows.append({"Method": name, "AQI changed % (train)": a_tr, "Pollutants changed % (train)": p_tr,
                     "AQI changed % (test)": a_te, "Pollutants changed % (test)": p_te, "RMSE, no faults": r})
    clean_tbl = merge_csv(config.ASSETS_DIR / "filter_clean.csv", pd.DataFrame(rows))
    print(clean_tbl.round(2).to_string(index=False), flush=True)
    no_fault = float(clean_tbl.loc[clean_tbl["Method"] == "Edge (ours)", "RMSE, no faults"].iloc[0])

    print(f"\n2) Mixed faults (all five types, default sizes), {len(SEEDS)} seeds, RMSE over all test days:", flush=True)
    rows = []
    for rate in MIXED_RATES:
        for name, make in todo.items():
            m, s, _ = mean_std(make, replay_rows, truth, predictor, KINDS, rate)
            rows.append({"Fault rate": f"{rate:.0%}", "Method": name, "RMSE": m, "RMSE std": s})
            print(f"  {rate:.0%} {name:<28} {m:6.2f} +- {s:.2f}", flush=True)
    merge_csv(config.ASSETS_DIR / "filter_mixed.csv", pd.DataFrame(rows), ["Fault rate"])

    print("\n3) Spike severity (10% of messages spiked), RMSE and share of spikes detected:", flush=True)
    rows = []
    for field in SPIKE_FIELDS:
        for lo, hi in SPIKE_BANDS:
            for name, make in todo.items():
                m, s, det = mean_std(make, replay_rows, truth, predictor, ["spike"], 0.10,
                                     spike_range=(lo, hi), spike_fields=[field])
                rows.append({"Field": field, "Spike size": f"x{lo:g}-{hi:g}", "Method": name, "RMSE": m,
                             "RMSE std": s, "Spikes detected %": det})
            print(f"  {field} x{lo:g}-{hi:g} done", flush=True)
    spikes = merge_csv(config.ASSETS_DIR / "filter_spikes.csv", pd.DataFrame(rows), ["Field", "Spike size"])
    wide = spikes.pivot_table(index=["Field", "Spike size"], columns="Method", values="RMSE", sort=False)
    print(wide[[m for m in STYLE if m in wide.columns]].round(2).to_string(), flush=True)
    plot(spikes, no_fault, config.ASSETS_DIR / "filter_comparison.png")
    print("\nSaved filter_hampel_thresholds.csv, filter_clean.csv, filter_mixed.csv, filter_spikes.csv and "
          "filter_comparison.png to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", action="store_true", help="run only the two cross-check variants and merge into the CSVs")
    ap.add_argument("--mixed-pm25", action="store_true", help="only the mixed-fault run with spikes on AQI and PM2.5")
    args = ap.parse_args()
    main(add_only=args.add, mixed_pm25=args.mixed_pm25)
