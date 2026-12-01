"""Can the edge also handle stuck sensors and drift? (follow-up to fault_types.py, which found nothing that did.)

Two additions to the edge, both OFF by default so every earlier table stays valid (EdgeProcessor arguments):
  stuck_fix    a reading that repeats an earlier one in every field is a frozen sensor; its values are replaced by a
               blend of the last good value and the recent mean (weights fitted on training data)
  recon_check  the reported AQI is compared with the AQI rebuilt from the pollutants (CPCB formula); an AQI far above it is
               replaced by the rebuilt value
Both settings come from clean training-period data only (src/calibrate_faults.py), fixed before any fault run below.

Setups, each on every fault: Repair OFF, Edge (as in all earlier results), Edge + stuck fix, Edge + AQI check, Edge + both.
Faults: stuck 3/7/14 readings, drift on AQI (up and down), drift on PM2.5, drift on AQI and PM2.5 TOGETHER (the case the
check cannot see: the reported AQI and its main input drift together), spikes on AQI (a regression check), no faults (the
cost of the additions on clean data), and the default five and all seven fault kinds mixed.
10 seeds (1 to 10). Paired tests of "Edge + both" against "Edge" for every fault, and of each single addition against
"Edge" on the fault it targets, Holm-corrected over all of them.

Rules fixed before running:
  * the additions stay opt-in (the default edge is not changed), whatever the result; they are described as an extension
  * they count as helping on a fault only if the paired 95% interval of (Edge + both) - Edge excludes zero
  * cost: on no faults and on AQI spikes, a mean difference above +0.10 RMSE is reported as a cost

Run:  python -m src.stuck_drift --group 0     (groups 0 to 3 can run in parallel; resumable)
      python -m src.stuck_drift --analyse
"""
import argparse

import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.edge_node import EdgeProcessor
from src.fault_injector import KINDS
from src.fault_types import MIX
from src.paired_test import holm, paired_stats
from src.robustness_experiment import setup
from src.severity_experiment import run

SEEDS = list(range(1, 11))
N_GROUPS = 4
FAULTS = {
    "No faults": dict(kinds=KINDS, rate=0.0),
    "Stuck, 3 readings": dict(kinds=["stuck"], rate=0.10),
    "Stuck, 7 readings": dict(kinds=["stuck"], rate=0.10, stuck_len=7),
    "Stuck, 14 readings": dict(kinds=["stuck"], rate=0.10, stuck_len=14),
    "Drift on AQI (+5% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["AQI"], drift_rate=0.05),
    "Drift on AQI, downward (-3% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["AQI"],
                                                          drift_rate=-0.03),
    "Drift on PM2.5 (+5% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["PM2.5"], drift_rate=0.05),
    "Drift on AQI and PM2.5 together": dict(kinds=["drift"], rate=0.10, drift_fields=["AQI", "PM2.5"], drift_rate=0.05),
    "Spike x3-8 on AQI": dict(kinds=["spike"], rate=0.10, spike_fields=["AQI"]),
    "Default five kinds, 10%": dict(kinds=KINDS, rate=0.10, spike_fields=["AQI", "PM2.5"]),
    "Default five kinds, 20%": dict(kinds=KINDS, rate=0.20, spike_fields=["AQI", "PM2.5"]),
    "All seven kinds, 10%": dict(rate=0.10, **MIX),
    "All seven kinds, 20%": dict(rate=0.20, **MIX),
}
SETUPS = {"Repair OFF": dict(repair=False),
          "Edge": dict(),
          "Edge + stuck fix": dict(stuck_fix=True),
          "Edge + AQI check": dict(recon_check=True),
          "Edge + both": dict(stuck_fix=True, recon_check=True)}
SINGLE = {"Stuck, 3 readings": "Edge + stuck fix", "Stuck, 7 readings": "Edge + stuck fix",
          "Stuck, 14 readings": "Edge + stuck fix", "Drift on AQI (+5% per reading, 14)": "Edge + AQI check",
          "Drift on AQI, downward (-3% per reading, 14)": "Edge + AQI check"}   # single additions tested on their target
REFERENCE = "Edge"
DETECT = ["Stuck readings flagged %", "Drift readings flagged %"]


def csv_path(group):
    return config.ASSETS_DIR / f"sd_group{group}_seed_rmse.csv"


def run_group(group):
    replay_rows, truth, _ = setup()
    predictor = Predictor()
    path = csv_path(group)
    cols = ["Fault", "Setup", "Seed", "RMSE"] + DETECT
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    have = set(zip(done["Fault"], done["Setup"], done["Seed"]))
    for fault in [f for i, f in enumerate(FAULTS) if i % N_GROUPS == group]:
        spec = dict(FAULTS[fault])
        rate, kinds = spec.pop("rate"), spec.pop("kinds", KINDS)
        for name, kw in SETUPS.items():
            new = []
            for seed in SEEDS:
                if (fault, name, seed) in have:
                    continue
                opts = dict(kw)
                repair = opts.pop("repair", True)
                r = run(replay_rows, truth, predictor, repair, seed, kinds, rate=rate,
                        make_edge=lambda: EdgeProcessor(repair=repair, **opts), **spec)
                new.append({"Fault": fault, "Setup": name, "Seed": seed, "RMSE": r["RMSE"],
                            **{c: r.get(c) for c in DETECT}})
            if new:
                done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                done.round(4).to_csv(path, index=False)
            sel = done[(done["Fault"] == fault) & (done["Setup"] == name)]["RMSE"]
            print(f"{fault:<46} {name:<18} {sel.mean():6.2f} +- {sel.std():.2f}", flush=True)


def analyse():
    d = pd.concat([pd.read_csv(csv_path(g)) for g in range(N_GROUPS) if csv_path(g).exists()], ignore_index=True)
    wide = d.groupby(["Fault", "Setup"])["RMSE"].mean().unstack().reindex(list(FAULTS))[list(SETUPS)]
    wide.round(3).to_csv(config.ASSETS_DIR / "stuck_drift_rmse.csv")
    det = d.groupby(["Fault", "Setup"])[DETECT].mean().reindex(
        [(f, s) for f in FAULTS for s in SETUPS if s != "Repair OFF"]).dropna(how="all")
    det.round(1).to_csv(config.ASSETS_DIR / "stuck_drift_detection.csv")

    rows = []
    for fault in FAULTS:
        sel = d[d["Fault"] == fault]
        ref = sel[sel["Setup"] == REFERENCE].set_index("Seed")["RMSE"]
        others = ["Edge + both"] + ([SINGLE[fault]] if fault in SINGLE else [])
        for other in others:
            o = sel[sel["Setup"] == other].set_index("Seed")["RMSE"]
            seeds = sorted(set(ref.index) & set(o.index))
            if len(seeds) >= 5:
                rows.append({"Fault": fault, "Tested": other, "Tested RMSE": o.loc[seeds].mean(),
                             "Edge RMSE": ref.loc[seeds].mean(), **paired_stats(o.loc[seeds], ref.loc[seeds])})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    out.round(4).to_csv(config.ASSETS_DIR / "stuck_drift_tests.csv", index=False)

    print("RMSE by fault (mean over 10 seeds):")
    print(wide.round(2).to_string())
    print("\nShare of injected readings the edge flagged (%):")
    print(det.round(1).to_string())
    show = out.copy()
    show["diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in out.iterrows()]
    show["tested better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in out.iterrows()]
    print("\nPaired: tested minus Edge (negative: the addition helps)")
    print(show[["Fault", "Tested", "Tested RMSE", "Edge RMSE", "diff [95% CI]", "tested better in",
                "p Holm (paired t)", "p Holm (Wilcoxon)"]].round(4).to_string(index=False))
    old = config.ASSETS_DIR / "fault_types_rmse.csv"
    if old.exists():                       # the default edge must reproduce the fault-type results exactly
        ft = pd.read_csv(old, index_col=0)["Clean + Edge"]
        both = [f for f in FAULTS if f in ft.index and f in wide.index]
        gap = max(abs(wide.loc[f, "Edge"] - ft[f]) for f in both)
        print(f"\nReproducibility: default Edge vs fault_types.py on {len(both)} shared faults, largest difference {gap:.4f}")
    print("\nSaved stuck_drift_rmse.csv, stuck_drift_detection.csv and stuck_drift_tests.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, choices=range(N_GROUPS))
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.group is not None:
        run_group(a.group)
    elif a.analyse:
        analyse()
    else:
        ap.error("give --group N or --analyse")
