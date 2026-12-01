"""Does the result hold in other cities, in other years, and for other calibration choices?

Everything before this used one city (Bengaluru) and one test period (2019-05-27 to 2020-06-30). Settings here:

  Delhi, Hyderabad   same cutoff, other cities. Delhi is the hard regime (mean AQI 259; most x3-8 spikes exceed the
                     500 cap, so a range check alone catches them: read its result with that in mind). Hyderabad has
                     a Bengaluru-like AQI level and a long record.
                     The edge is tested twice: with the BENGALURU settings unchanged (does it transfer?) and
                     RECALIBRATED on the city's own training data (src/calibrate_edge.py).
  Fold 2018-07 ...   rolling origins for Bengaluru: for each origin the model is retrained on data before it, and
                     the edge and the Hampel filter are recalibrated on data before it (the portable window rule
                     for the cross-check), then tested on the following 182 days. 2020-01 contains the COVID
                     lockdown, a regime change.
  Sensitivity        Bengaluru main test, edge with the cross-check tolerance 50 (adopted) vs 30 (what the portable
                     window rule would give): are the conclusions sensitive to that knife-edge choice?

Faults: all five default types at 10% and 20% with spikes on AQI or PM2.5 (scenario B of the paired test).
Methods are compared with paired tests over seeds (Holm-corrected across all comparisons here).

Run:  python -m src.generalisation --setting Delhi        (one setting per process; resumable)
      python -m src.generalisation --analyse              (paired statistics over all finished settings)
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.calibrate_edge import calibrate
from src.data_prep import build_features, load_clean
from src.edge_node import EdgeProcessor
from src.fault_injector import KINDS
from src.filter_comparison import FilterEdge, calibrate_hampel
from src.paired_test import holm, paired_stats
from src.robustness_experiment import setup
from src.severity_experiment import run
from src.train_model import TARGET, feature_cols, load_data, make_rf, purge_before

RATES = [0.10, 0.20]
SPIKE_FIELDS = ["AQI", "PM2.5"]
FOLD_DAYS = 182
FOLDS = ["2018-07-01", "2019-01-01", "2019-07-01", "2020-01-01"]
SETTINGS = {"Delhi": dict(kind="city", city="Delhi", seeds=20),
            "Hyderabad": dict(kind="city", city="Hyderabad", seeds=20),
            "Sensitivity": dict(kind="sensitivity", city=config.CITY, seeds=20)}
for _f in FOLDS:
    SETTINGS[f"Fold {_f[:7]}"] = dict(kind="fold", city=config.CITY, cutoff=_f, seeds=10)


def slug(name):
    return name.lower().replace(" ", "_")


def seed_csv(name):
    return config.ASSETS_DIR / f"gen_{slug(name)}_seed_rmse.csv"


def info_json(name):
    return config.ASSETS_DIR / f"gen_{slug(name)}_info.json"


def fold_predictor(cutoff):
    """Pooled Random Forest (same settings) trained only on rows whose answer is before `cutoff`."""
    df = load_data()
    train = purge_before(df, cutoff)
    cols = feature_cols(df)
    model = make_rf()
    model.fit(train[cols], train[TARGET])
    return Predictor(bundle={"model": model, "feature_cols": cols, "resid_q10": 0.0, "resid_q90": 0.0})


def persistence_rmse(city, cutoff, end):
    """For context: RMSE of 'tomorrow = today' on the same test days."""
    full = build_features(load_clean())
    d = full[(full["City"] == city) & (full["Date"] >= cutoff)]
    if end is not None:
        d = d[d["Date"] < end]
    return float(np.sqrt(((d[TARGET] - d["AQI"]) ** 2).mean()))


def build_setting(name, spec):
    """Everything one setting needs: replay rows, truth, predictor, calibrated methods, info for the report."""
    city, kind = spec["city"], spec["kind"]
    cutoff = pd.Timestamp(spec["cutoff"]) if kind == "fold" else None
    end = cutoff + pd.Timedelta(days=FOLD_DAYS) if kind == "fold" else None
    replay_rows, truth, cutoff = setup(city, cutoff, end)
    predictor = fold_predictor(cutoff) if kind == "fold" else Predictor()
    info = {"city": city, "cutoff": str(cutoff.date()), "test days": int(len(truth)),
            "persistence RMSE": persistence_rmse(city, cutoff, end)}
    if kind == "sensitivity":
        methods = {"Edge (tol 50, adopted)": lambda: EdgeProcessor(repair=True, pm25_tol=50.0),
                   "Edge (tol 30, window rule)": lambda: EdgeProcessor(repair=True, pm25_tol=30.0)}
        return replay_rows, truth, predictor, methods, info
    train = load_clean()
    train = train[(train["City"] == city) & (train["Date"] < cutoff)]
    print(f"[{name}] calibrating the edge and the Hampel filter on {len(train)} clean {city} training readings", flush=True)
    cal = calibrate(city, cutoff)                       # portable window rule for the cross-check
    _, hampel_t = calibrate_hampel(train, city)
    ek = {"spike_ratio": cal["ratios"], "pm25_tol": float(cal["tol"])}
    info.update({"edge ratios": cal["ratios"], "cross-check tolerance": cal["tol"], "hampel t": hampel_t,
                 "training readings": len(train)})
    methods = {"Repair OFF (naive)": lambda: EdgeProcessor(repair=False, city=city),
               "Hampel (calibrated)": lambda: FilterEdge("hampel", hampel_t, city=city),
               "Hampel (cal.) + cross-check": lambda: FilterEdge("hampel", hampel_t, crosscheck=True, city=city,
                                                                  pm25_tol=ek["pm25_tol"]),
               "Edge (recalibrated)": lambda: EdgeProcessor(repair=True, city=city, **ek)}
    if kind == "city":
        methods["Edge (Bengaluru settings)"] = lambda: EdgeProcessor(repair=True, city=city)
    return replay_rows, truth, predictor, methods, info


def run_setting(name):
    spec = SETTINGS[name]
    seeds = list(range(1, spec["seeds"] + 1))
    replay_rows, truth, predictor, methods, info = build_setting(name, spec)
    path = seed_csv(name)
    cols = ["Setting", "Fault rate", "Method", "Seed", "RMSE"]
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    have = set(zip(done["Fault rate"], done["Method"], done["Seed"]))
    # clean accuracy of each method (no faults), for the cost-on-good-data column
    clean = {m: run(replay_rows, truth, predictor, True, 0, KINDS, make_edge=make, rate=0.0, city=spec["city"])["RMSE"]
             for m, make in methods.items()}
    info["RMSE, no faults"] = clean
    info_json(name).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    for rate in RATES:
        for m, make in methods.items():
            new = []
            for seed in seeds:
                if (f"{rate:.0%}", m, seed) in have:
                    continue
                r = run(replay_rows, truth, predictor, True, seed, KINDS, make_edge=make, rate=rate, city=spec["city"],
                        spike_fields=SPIKE_FIELDS)["RMSE"]
                new.append({"Setting": name, "Fault rate": f"{rate:.0%}", "Method": m, "Seed": seed, "RMSE": r})
            if new:
                done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                done.round(4).to_csv(path, index=False)
            sel = done[(done["Fault rate"] == f"{rate:.0%}") & (done["Method"] == m)]["RMSE"]
            print(f"[{name}] {rate:.0%} {m:<30} {sel.mean():6.2f} +- {sel.std():.2f}  ({len(sel)} seeds)", flush=True)
    print(f"[{name}] test days {info['test days']}, persistence RMSE {info['persistence RMSE']:.2f}, "
          f"no-fault RMSE {({k: round(v, 2) for k, v in clean.items()})}", flush=True)


# difference = first - second, negative: the first method is better
def comparisons_for(name):
    kind = SETTINGS[name]["kind"]
    if kind == "sensitivity":
        return [("Edge (tol 30, window rule)", "Edge (tol 50, adopted)")]
    out = [("Edge (recalibrated)", "Hampel (cal.) + cross-check"), ("Edge (recalibrated)", "Hampel (calibrated)"),
           ("Edge (recalibrated)", "Repair OFF (naive)")]
    if kind == "city":
        out.append(("Edge (Bengaluru settings)", "Edge (recalibrated)"))
    return out


def analyse():
    rows = []
    for name in SETTINGS:
        if not seed_csv(name).exists():
            continue
        d = pd.read_csv(seed_csv(name))
        for a, b in comparisons_for(name):
            for rate in RATES:
                sel = d[d["Fault rate"] == f"{rate:.0%}"]
                va, vb = (sel[sel["Method"] == m].set_index("Seed")["RMSE"] for m in (a, b))
                seeds = sorted(set(va.index) & set(vb.index))
                if len(seeds) < 5:
                    continue
                rows.append({"Setting": name, "Fault rate": f"{rate:.0%}", "Tested": a, "Compared with": b,
                             "Tested RMSE": va.loc[seeds].mean(), "Reference RMSE": vb.loc[seeds].mean(),
                             **paired_stats(va.loc[seeds], vb.loc[seeds])})
    # Added AFTER seeing the per-fold results: with only 10 seeds per fold, Holm over this many comparisons cannot go below
    # p = 0.055 for the Wilcoxon test, so each fold alone is underpowered. Here each seed's RMSE is averaged over the
    # folds first (the seeds are independent fault patterns) and the paired test is run on those 10 fold-averages.
    fold_names = [n for n in SETTINGS if SETTINGS[n]["kind"] == "fold" and seed_csv(n).exists()]
    if len(fold_names) >= 2:
        allf = pd.concat([pd.read_csv(seed_csv(n)) for n in fold_names], ignore_index=True)
        pooled = allf.groupby(["Fault rate", "Method", "Seed"])["RMSE"].mean().reset_index()
        label = f"All {len(fold_names)} folds (per-seed mean; added after seeing per-fold results)"
        for a, b in comparisons_for(fold_names[0]):
            for rate in RATES:
                sel = pooled[pooled["Fault rate"] == f"{rate:.0%}"]
                va, vb = (sel[sel["Method"] == m].set_index("Seed")["RMSE"] for m in (a, b))
                seeds = sorted(set(va.index) & set(vb.index))
                rows.append({"Setting": label, "Fault rate": f"{rate:.0%}", "Tested": a, "Compared with": b,
                             "Tested RMSE": va.loc[seeds].mean(), "Reference RMSE": vb.loc[seeds].mean(),
                             **paired_stats(va.loc[seeds], vb.loc[seeds])})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    out.round(4).to_csv(config.ASSETS_DIR / "generalisation_tests.csv", index=False)
    show = out.copy()
    show["diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in out.iterrows()]
    show["tested better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in out.iterrows()]
    cols = ["Setting", "Fault rate", "Tested", "Compared with", "Tested RMSE", "Reference RMSE", "diff [95% CI]",
            "tested better in", "p Holm (paired t)", "p Holm (Wilcoxon)"]
    print("Paired comparisons, difference = tested - reference (negative: tested is better)")
    print(show[cols].round(4).to_string(index=False))
    print("\nSaved generalisation_tests.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(SETTINGS))
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if a.analyse:
        analyse()
    elif a.setting:
        run_setting(a.setting)
    else:
        ap.error("give --setting NAME or --analyse")
