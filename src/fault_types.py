"""Which faults does each defence handle? A breakdown by fault type, with the seven kinds of the sensor-fault
taxonomy of Ni et al. (ACM Trans. Sensor Networks, 2009): outlier/spike, stuck-at, dropout (data loss), plus excess
noise and calibration drift, and the delay / duplicate faults of a network. Spikes are also tested on PM10, which the
edge has no cross-check for. The last two rows mix all seven kinds.

Setups compared on each fault (10% of messages start an event unless noted; scenario of one fault type at a time):
  Clean model, repair OFF           the naive pipeline
  Clean model, edge ON              our edge
  Clean model, Hampel + cross-check the strongest alternative filter (calibrated Hampel + the PM2.5-vs-AQI check)
  Augmented model, repair OFF       model trained on corrupted data (AQI+PM2.5 spikes, default fault kinds, see
                                    augmented_training.py), no edge
  Augmented model, edge ON          both
The augmented model never saw noise, drift or PM10 spikes in training: for those rows it is a MISMATCH test.

10 seeds (1 to 10), paired tests of "clean model + edge" against each other setup, Holm-corrected over all.

Run:  python -m src.fault_types --build-cache        (trains the augmented model once, about 2 minutes)
      python -m src.fault_types --group 0            (groups 0 to 3 can run in parallel; resumable)
      python -m src.fault_types --analyse
"""
import argparse
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.augmented_training import AUG_B, AUG_FIELDS, train_augmented
from src.cloud_predictor import Predictor
from src.data_prep import load_clean
from src.edge_node import EdgeProcessor
from src.fault_injector import KINDS
from src.filter_comparison import FilterEdge
from src.paired_test import holm, paired_stats
from src.robustness_experiment import setup
from src.severity_experiment import run
from src.train_model import feature_cols, load_data, split_by_date

SEEDS = list(range(1, 11))
N_GROUPS = 4
ALL_KINDS = KINDS + ["noise", "drift"]
MIX = dict(kinds=ALL_KINDS, spike_fields=["AQI", "PM2.5", "PM10"], noise_fields=["AQI", "PM2.5"],
           drift_fields=["AQI", "PM2.5"], noise_sd=0.2, drift_rate=0.05)
FAULTS = {
    "Stuck, 3 readings": dict(kinds=["stuck"], rate=0.10),
    "Stuck, 14 readings": dict(kinds=["stuck"], rate=0.10, stuck_len=14),
    "Dropout": dict(kinds=["dropout"], rate=0.10),
    "Delay": dict(kinds=["delay"], rate=0.10),
    "Duplicate": dict(kinds=["duplicate"], rate=0.10),
    "Spike x3-8 on AQI": dict(kinds=["spike"], rate=0.10, spike_fields=["AQI"]),
    "Spike x3-8 on PM2.5": dict(kinds=["spike"], rate=0.10, spike_fields=["PM2.5"]),
    "Spike x3-8 on PM10": dict(kinds=["spike"], rate=0.10, spike_fields=["PM10"]),
    "Noise on AQI (sd 20%, 7 readings)": dict(kinds=["noise"], rate=0.10, noise_fields=["AQI"], noise_sd=0.2),
    "Noise on PM2.5 (sd 40%, 7 readings)": dict(kinds=["noise"], rate=0.10, noise_fields=["PM2.5"], noise_sd=0.4),
    "Drift on AQI (+5% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["AQI"], drift_rate=0.05),
    "Drift on PM2.5 (+5% per reading, 14)": dict(kinds=["drift"], rate=0.10, drift_fields=["PM2.5"], drift_rate=0.05),
    "All seven kinds, 10%": dict(rate=0.10, **MIX),
    "All seven kinds, 20%": dict(rate=0.20, **MIX),
}
SETUPS = ["Clean + OFF", "Clean + Edge", "Clean + Hampel + cross-check", "Augmented + OFF", "Augmented + Edge"]
REFERENCE = "Clean + Edge"
CACHE = Path(tempfile.gettempdir()) / "iot_aug_b_bundle.pkl"


def augmented_bundle():
    """The AQI+PM2.5-spike augmented model (trained once, then cached on disk)."""
    if CACHE.exists():
        return joblib.load(CACHE)
    df = load_data()
    train, _, cutoff = split_by_date(df)
    cols, city_cols = feature_cols(df), [c for c in df.columns if c.startswith("City_")]
    base = joblib.load(config.MODEL_DIR / "rf_pooled.pkl")
    bundle = train_augmented(AUG_FIELDS[AUG_B], train, load_clean(), cutoff, cols, city_cols, base)
    joblib.dump(bundle, CACHE)
    return bundle


def csv_path(group):
    return config.ASSETS_DIR / f"ft_group{group}_seed_rmse.csv"


def run_group(group):
    replay_rows, truth, _ = setup()
    clean_model, aug_model = Predictor(), Predictor(bundle=augmented_bundle())
    hampel_t = pd.read_csv(config.ASSETS_DIR / "filter_hampel_thresholds.csv", index_col=0).loc["chosen"].astype(float).to_dict()
    setups = {"Clean + OFF": (clean_model, lambda: EdgeProcessor(repair=False)),
              "Clean + Edge": (clean_model, lambda: EdgeProcessor(repair=True)),
              "Clean + Hampel + cross-check": (clean_model, lambda: FilterEdge("hampel", hampel_t, crosscheck=True)),
              "Augmented + OFF": (aug_model, lambda: EdgeProcessor(repair=False)),
              "Augmented + Edge": (aug_model, lambda: EdgeProcessor(repair=True))}
    path = csv_path(group)
    cols = ["Fault", "Setup", "Seed", "RMSE"]
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    have = set(zip(done["Fault"], done["Setup"], done["Seed"]))
    mine = [f for i, f in enumerate(FAULTS) if i % N_GROUPS == group]
    for fault in mine:
        spec = dict(FAULTS[fault])
        rate, kinds = spec.pop("rate"), spec.pop("kinds", KINDS)
        for name, (predictor, make) in setups.items():
            new = []
            for seed in SEEDS:
                if (fault, name, seed) in have:
                    continue
                r = run(replay_rows, truth, predictor, True, seed, kinds, make_edge=make, rate=rate, **spec)["RMSE"]
                new.append({"Fault": fault, "Setup": name, "Seed": seed, "RMSE": r})
            if new:
                done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                done.round(4).to_csv(path, index=False)
            sel = done[(done["Fault"] == fault) & (done["Setup"] == name)]["RMSE"]
            print(f"{fault:<40} {name:<30} {sel.mean():6.2f} +- {sel.std():.2f}", flush=True)


def analyse():
    d = pd.concat([pd.read_csv(csv_path(g)) for g in range(N_GROUPS) if csv_path(g).exists()], ignore_index=True)
    summary = d.groupby(["Fault", "Setup"])["RMSE"].agg(["mean", "std"]).reset_index()
    wide = summary.pivot(index="Fault", columns="Setup", values="mean").reindex(list(FAULTS))[SETUPS]
    wide_sd = summary.pivot(index="Fault", columns="Setup", values="std").reindex(list(FAULTS))[SETUPS]
    wide.round(3).to_csv(config.ASSETS_DIR / "fault_types_rmse.csv")
    rows = []
    for fault in FAULTS:
        sel = d[d["Fault"] == fault]
        ref = sel[sel["Setup"] == REFERENCE].set_index("Seed")["RMSE"]
        for other in SETUPS:
            if other == REFERENCE:
                continue
            o = sel[sel["Setup"] == other].set_index("Seed")["RMSE"]
            seeds = sorted(set(ref.index) & set(o.index))
            if len(seeds) >= 5:
                rows.append({"Fault": fault, "Edge vs": other, "Edge RMSE": ref.loc[seeds].mean(),
                             "Other RMSE": o.loc[seeds].mean(), **paired_stats(ref.loc[seeds], o.loc[seeds])})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    out.round(4).to_csv(config.ASSETS_DIR / "fault_types_tests.csv", index=False)
    print("RMSE by fault type (mean over 10 seeds; no-fault RMSE is 10.10):")
    print(wide.round(2).to_string())
    show = out.copy()
    show["diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in out.iterrows()]
    show["edge better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in out.iterrows()]
    print("\nPaired: Clean + Edge minus the other setup (negative: the edge is better)")
    print(show[["Fault", "Edge vs", "diff [95% CI]", "edge better in", "p Holm (paired t)", "p Holm (Wilcoxon)"]]
          .round(4).to_string(index=False))
    print("\nSaved fault_types_rmse.csv and fault_types_tests.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--group", type=int, choices=range(N_GROUPS))
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.build_cache:
        augmented_bundle()
        print("augmented model cached at", CACHE)
    elif a.group is not None:
        run_group(a.group)
    elif a.analyse:
        analyse()
    else:
        ap.error("give --build-cache, --group N or --analyse")
