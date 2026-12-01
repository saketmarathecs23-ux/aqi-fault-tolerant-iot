"""Do the stuck-sensor and AQI-drift additions hold up outside Bengaluru's main test period?

src/stuck_drift.py tested the two opt-in edge additions (stuck_fix, recon_check) on one city and one period. Here:
Delhi, Hyderabad (same cutoff as the main results) and the four rolling Bengaluru windows of src/generalisation.py
(model, edge and the additions are recalibrated on data before each window).

Calibration rules, fixed before running (clean data of the city before the cutoff only):
  * AQI check offset and tolerance: the portable rule of calibrate_faults (latest 500 clean readings, 1% false flags)
  * stuck weights: the 500 days before the cutoff (about the 512 days the Bengaluru weights used)
Methods: Edge (recalibrated, as in generalisation.py); Edge + both with settings recalibrated for that city and window;
Edge + both with the BENGALURU settings (does it transfer unchanged?).
Faults (10% of messages start an event, seeds 1 to 10): no faults, stuck 7 readings, AQI drift (+5% per reading, 14),
all seven kinds mixed.

Analysis rules, fixed before running: paired tests of each "Edge + both" against "Edge (recalibrated)", Holm-corrected
over every comparison; one pooled comparison over the four rolling windows (each seed's RMSE averaged over the windows
first), planned in advance this time. The additions count as holding up in a setting only if the paired 95% interval
excludes zero in the same direction as in Bengaluru; a cost on no-fault data above +0.10 is reported.

Run:  python -m src.stuck_drift_generalise --setting Delhi      (one setting per process; resumable)
      python -m src.stuck_drift_generalise --analyse
"""
import argparse
import json

import pandas as pd

from src import config
from src.calibrate_faults import calibrate_recon, calibrate_stuck
from src.edge_node import EdgeProcessor
from src.fault_injector import KINDS
from src.fault_types import MIX
from src.generalisation import SETTINGS, build_setting, slug
from src.paired_test import holm, paired_stats
from src.severity_experiment import run

SEEDS = list(range(1, 11))
NAMES = [n for n in SETTINGS if SETTINGS[n]["kind"] != "sensitivity"]
FAULTS = {"No faults": dict(kinds=KINDS, rate=0.0),
          "Stuck, 7 readings": dict(kinds=["stuck"], rate=0.10, stuck_len=7),
          "Drift on AQI (+5% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["AQI"], drift_rate=0.05),
          "All seven kinds, 10%": dict(rate=0.10, **MIX)}
BASE, RECAL, BLR = "Edge (recalibrated)", "Edge + both (recalibrated)", "Edge + both (Bengaluru settings)"
TESTS = [(RECAL, BASE), (BLR, BASE)]


def seed_csv(name):
    return config.ASSETS_DIR / f"sdg_{slug(name)}_seed_rmse.csv"


def info_json(name):
    return config.ASSETS_DIR / f"sdg_{slug(name)}_info.json"


def run_setting(name):
    spec = dict(SETTINGS[name], seeds=len(SEEDS))
    replay_rows, truth, predictor, methods, info = build_setting(name, spec)
    city, cutoff = spec["city"], pd.Timestamp(info["cutoff"])
    ek = {"spike_ratio": info["edge ratios"], "pm25_tol": float(info["cross-check tolerance"])}
    rc = calibrate_recon(city, cutoff, start=None)
    sw = calibrate_stuck(city, cutoff, start=cutoff - pd.Timedelta(days=500))["weights"]
    info.update({"AQI check offset": rc["offset"], "AQI check tolerance": rc["tol"], "stuck weights": sw})
    info_json(name).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"[{name}] AQI check offset {rc['offset']:.1f}, tolerance {rc['tol']}; stuck weights "
          f"{ {k: round(v, 2) for k, v in sw.items()} }", flush=True)
    makers = {BASE: lambda: EdgeProcessor(repair=True, city=city, **ek),
              RECAL: lambda: EdgeProcessor(repair=True, city=city, **ek, stuck_fix=True, recon_check=True,
                                           recon_tol=rc["tol"], recon_offset=rc["offset"], stuck_weights=sw),
              BLR: lambda: EdgeProcessor(repair=True, city=city, **ek, stuck_fix=True, recon_check=True)}
    path = seed_csv(name)
    cols = ["Setting", "Fault", "Method", "Seed", "RMSE"]
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    have = set(zip(done["Fault"], done["Method"], done["Seed"]))
    for fault, spec_f in FAULTS.items():
        spec_f = dict(spec_f)
        rate, kinds = spec_f.pop("rate"), spec_f.pop("kinds", KINDS)
        for m, make in makers.items():
            new = [{"Setting": name, "Fault": fault, "Method": m, "Seed": s,
                    "RMSE": run(replay_rows, truth, predictor, True, s, kinds, make_edge=make, rate=rate, city=city,
                                **spec_f)["RMSE"]}
                   for s in SEEDS if (fault, m, s) not in have]
            if new:
                done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                done.round(4).to_csv(path, index=False)
            sel = done[(done["Fault"] == fault) & (done["Method"] == m)]["RMSE"]
            print(f"[{name}] {fault:<36} {m:<34} {sel.mean():6.2f} +- {sel.std():.2f}", flush=True)


def analyse():
    rows = []
    folds = [n for n in NAMES if SETTINGS[n]["kind"] == "fold" and seed_csv(n).exists()]
    data = {n: pd.read_csv(seed_csv(n)) for n in NAMES if seed_csv(n).exists()}
    if len(folds) >= 2:
        allf = pd.concat([data[n] for n in folds], ignore_index=True)
        pooled = allf.groupby(["Fault", "Method", "Seed"])["RMSE"].mean().reset_index()
        pooled["Setting"] = f"All {len(folds)} rolling windows (per-seed mean)"
        data[pooled["Setting"].iloc[0]] = pooled
    summary = []
    for name, d in data.items():
        for fault in FAULTS:
            sel = d[d["Fault"] == fault]
            summary.append({"Setting": name, "Fault": fault,
                            **{m: sel[sel["Method"] == m]["RMSE"].mean() for m in (BASE, RECAL, BLR)}})
            for a, b in TESTS:
                va, vb = (sel[sel["Method"] == m].set_index("Seed")["RMSE"] for m in (a, b))
                seeds = sorted(set(va.index) & set(vb.index))
                if len(seeds) >= 5:
                    rows.append({"Setting": name, "Fault": fault, "Tested": a, "Compared with": b,
                                 "Tested RMSE": va.loc[seeds].mean(), "Reference RMSE": vb.loc[seeds].mean(),
                                 **paired_stats(va.loc[seeds], vb.loc[seeds])})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    out.round(4).to_csv(config.ASSETS_DIR / "stuck_drift_generalise_tests.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.round(3).to_csv(config.ASSETS_DIR / "stuck_drift_generalise_rmse.csv", index=False)
    print("Mean RMSE (10 seeds)")
    print(summ.round(2).to_string(index=False))
    show = out.copy()
    show["diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in out.iterrows()]
    show["better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in out.iterrows()]
    print("\nPaired, difference = tested - Edge (recalibrated); negative: the addition helps")
    print(show[["Setting", "Fault", "Tested", "diff [95% CI]", "better in", "p Holm (paired t)", "p Holm (Wilcoxon)"]]
          .round(4).to_string(index=False))
    print("\nSaved stuck_drift_generalise_rmse.csv and _tests.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=NAMES)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        analyse()
    elif a.setting:
        run_setting(a.setting)
    else:
        ap.error("give --setting NAME or --analyse")
