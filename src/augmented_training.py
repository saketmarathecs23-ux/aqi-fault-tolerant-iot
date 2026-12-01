"""Edge repair or a model trained on faulty data? ("why repair at the edge instead of making the model robust?")

Fault-augmented training: the training-period readings of all 26 cities are passed through the SAME fault
injector the experiments use, features are rebuilt from the corrupted arrival-order stream with the SAME
feature code (features.add_features), and the model is trained on clean rows plus corrupted copies with the
CLEAN next-day AQI as the answer. The model then learns to predict tomorrow from bad inputs.

Models (all the same Random Forest settings and clean training rows):
  Clean-trained                    the project's model (models/rf_pooled.pkl)
  Augmented (AQI spikes)           + corrupted copies at 10% and 20% faults, spikes on AQI only
  Augmented (AQI+PM2.5 spikes)     + corrupted copies, spikes on AQI or PM2.5
Each is tested with repair OFF (naive pipeline) and with the edge ON, on the Bengaluru TEST period, with
faults from different seeds than the augmentation used (and a later time period).

Fairness notes (also in report/RESULTS.md):
  * The augmentation uses the same fault KINDS, sizes (x3-8) and rates as the test, so it is the best case for
    the augmented model. Testing "Augmented (AQI spikes)" on PM2.5 spikes shows what a MISMATCH costs.
  * Augmented models also cost accuracy on clean data (reported).
Planned paired comparisons (fixed before running): see COMPARISONS. Holm-corrected over all of them.

Run:  python -m src.augmented_training              (resumable, about 40 minutes)
      python -m src.augmented_training --stats-only (recompute the statistics from saved per-seed results)
"""
import argparse

import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.data_prep import load_clean
from src.edge_node import FIELDS
from src.fault_injector import KINDS, FaultInjector
from src.features import LAG_COLS, add_features, add_target
from src.mqtt_publisher import SensorReplay
from src.paired_test import PAIRED_SEEDS, RATES, SCENARIOS, holm, paired_stats
from src.robustness_experiment import setup
from src.severity_experiment import run
from src.train_model import TARGET, feature_cols, load_data, make_rf, split_by_date

AUG_RATES = [0.10, 0.20]
AUG_SEED = 1001                       # augmentation faults use seeds 1001+, the tests use 1 to 20
CLEAN, AUG_A, AUG_B = "Clean-trained", "Augmented (AQI spikes)", "Augmented (AQI+PM2.5 spikes)"
AUG_FIELDS = {AUG_A: ("AQI",), AUG_B: ("AQI", "PM2.5")}
OFF, ON = "Repair OFF", "Edge ON"
A_SC, B_SC = "A: spikes on AQI", "B: spikes on AQI or PM2.5"
# (scenario, (model, pipeline) being tested, (model, pipeline) it is compared with); difference = first - second
COMPARISONS = [(A_SC, (AUG_A, OFF), (CLEAN, ON)),      # does robust training ALONE match edge repair?
               (A_SC, (AUG_A, ON), (CLEAN, ON)),       # does it add anything ON TOP of edge repair?
               (A_SC, (AUG_A, OFF), (CLEAN, OFF)),     # does it help at all without an edge?
               (B_SC, (AUG_B, OFF), (CLEAN, ON)),
               (B_SC, (AUG_B, ON), (CLEAN, ON)),
               (B_SC, (AUG_B, OFF), (CLEAN, OFF)),
               (B_SC, (AUG_A, OFF), (CLEAN, ON)),      # mismatch: trained without PM2.5 spikes, tested with them
               (B_SC, (AUG_A, ON), (CLEAN, ON))]
PER_SEED_CSV = config.ASSETS_DIR / "augmented_seed_rmse.csv"
STATS_CSV = config.ASSETS_DIR / "augmented_tests.csv"
CLEAN_CSV = config.ASSETS_DIR / "augmented_clean.csv"
PAIRED_CSV = config.ASSETS_DIR / "paired_seed_rmse.csv"


def corrupt_training(clean, cutoff, rate, seed, spike_fields, city_cols):
    """Feature table built from fault-corrupted readings but with the CLEAN answer.
    clean: cleaned readings (City, Date, FIELDS), sorted by City, Date. Only rows whose answer is before the
    cutoff are used (the same purge as the real training set). Features come from the arrival-order stream,
    which is exactly what the naive edge node would compute."""
    truth = add_target(clean)[["City", "Date", TARGET]]
    pieces = []
    for i, (city, part) in enumerate(clean.groupby("City", sort=True)):
        part = part[part["Date"] + pd.Timedelta(days=1) < cutoff].sort_values("Date")
        if part.empty:
            continue
        injector = FaultInjector(rate, seed + i, KINDS, spike_fields=spike_fields)
        msgs = list(SensorReplay(part, injector, city=city).messages())
        if msgs:
            pieces.append(pd.DataFrame(msgs))
    arrived = pd.concat(pieces, ignore_index=True).rename(columns={"city": "City", "date": "Date"})
    arrived["Date"] = pd.to_datetime(arrived["Date"])
    arrived[FIELDS] = arrived[FIELDS].astype(float)
    feats = add_features(arrived[["City", "Date"] + FIELDS])         # per city, in arrival order
    feats = feats.merge(truth, on=["City", "Date"], how="left")      # the answer is always the TRUE tomorrow
    feats = feats.dropna(subset=[TARGET] + LAG_COLS)                 # warm-up rows, as in data_prep
    for c in city_cols:
        feats[c] = (feats["City"] == c[len("City_"):]).astype(int)
    return feats.reset_index(drop=True)


def train_augmented(spike_fields, train, clean, cutoff, cols, city_cols, base_bundle):
    parts = [train]
    for k, rate in enumerate(AUG_RATES):
        parts.append(corrupt_training(clean, cutoff, rate, AUG_SEED + 100 * k, spike_fields, city_cols))
    data = pd.concat(parts, ignore_index=True)
    model = make_rf()
    model.fit(data[cols], data[TARGET])
    print(f"  trained on {len(train)} clean + {len(data) - len(train)} corrupted rows", flush=True)
    return {**base_bundle, "model": model}


def build_models():
    df = load_data()
    train, _, cutoff = split_by_date(df)
    cols, city_cols = feature_cols(df), [c for c in df.columns if c.startswith("City_")]
    clean = load_clean()
    import joblib
    base = joblib.load(config.MODEL_DIR / "rf_pooled.pkl")
    print("Training the augmented models (same Random Forest settings, extra corrupted rows):", flush=True)
    models = {CLEAN: Predictor()}
    for name, fields in AUG_FIELDS.items():
        print(f" {name}", flush=True)
        models[name] = Predictor(bundle=train_augmented(fields, train, clean, cutoff, cols, city_cols, base))
    return models


def scenario_settings(scenario):
    fields = SCENARIOS[scenario]
    return {"spike_fields": fields} if fields else {}


def needed(scenario):
    return sorted({mp for s, a, b in COMPARISONS if s == scenario for mp in (a, b)})


def collect(models, replay_rows, truth):
    cols = ["Scenario", "Fault rate", "Model", "Pipeline", "Seed", "RMSE"]
    done = pd.read_csv(PER_SEED_CSV) if PER_SEED_CSV.exists() else pd.DataFrame(columns=cols)
    # The clean-trained model with the edge ON is exactly the "Edge (ours)" run of the paired test, so those
    # per-seed results are reused. A fresh run must reproduce one of them, otherwise the reuse is not valid.
    if PAIRED_CSV.exists():
        pr = pd.read_csv(PAIRED_CSV)
        pr = pr[pr["Method"] == "Edge (ours)"].assign(Model=CLEAN, Pipeline=ON)[cols]
        probe = pr[(pr["Scenario"] == B_SC) & (pr["Fault rate"] == "10%") & (pr["Seed"] == 1)]["RMSE"].iloc[0]
        fresh = run(replay_rows, truth, models[CLEAN], True, 1, KINDS, rate=0.10, **scenario_settings(B_SC))["RMSE"]
        assert abs(fresh - probe) < 1e-3, f"reused paired-test results do not reproduce: {fresh} vs {probe}"
        keys = ["Scenario", "Fault rate", "Model", "Pipeline", "Seed"]
        known = set(map(tuple, done[keys].to_numpy().tolist()))
        pr = pr[[tuple(k) not in known for k in pr[keys].to_numpy().tolist()]]
        done = pd.concat([done, pr], ignore_index=True)
    have = set(zip(done["Scenario"], done["Fault rate"], done["Model"], done["Pipeline"], done["Seed"]))
    for scenario in SCENARIOS:
        for rate in RATES:
            for model, pipe in needed(scenario):
                new = []
                for seed in PAIRED_SEEDS:
                    if (scenario, f"{rate:.0%}", model, pipe, seed) in have:
                        continue
                    r = run(replay_rows, truth, models[model], pipe == ON, seed, KINDS, rate=rate,
                            **scenario_settings(scenario))["RMSE"]
                    new.append({"Scenario": scenario, "Fault rate": f"{rate:.0%}", "Model": model, "Pipeline": pipe,
                                "Seed": seed, "RMSE": r})
                if new:
                    done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                    done.round(4).to_csv(PER_SEED_CSV, index=False)
                print(f"  {scenario:<27} {rate:.0%}  {model:<30} {pipe:<11} {len(PAIRED_SEEDS)} seeds ready", flush=True)
    done.round(4).to_csv(PER_SEED_CSV, index=False)
    return done


def clean_cost(models, replay_rows, truth):
    """RMSE with no faults: what does augmenting the training data cost on good data?"""
    rows = []
    for name, predictor in models.items():
        row = {"Model": name}
        for pipe in (OFF, ON):
            row[f"RMSE no faults, {pipe}"] = run(replay_rows, truth, predictor, pipe == ON, 0, KINDS, rate=0.0)["RMSE"]
        rows.append(row)
    return pd.DataFrame(rows)


def analyse(per_seed):
    rows = []
    for scenario, (ma, pa), (mb, pb) in COMPARISONS:
        for rate in RATES:
            sel = per_seed[(per_seed["Scenario"] == scenario) & (per_seed["Fault rate"] == f"{rate:.0%}")]
            va = sel[(sel["Model"] == ma) & (sel["Pipeline"] == pa)].set_index("Seed")["RMSE"]
            vb = sel[(sel["Model"] == mb) & (sel["Pipeline"] == pb)].set_index("Seed")["RMSE"]
            seeds = sorted(set(va.index) & set(vb.index))
            res = paired_stats(va.loc[seeds], vb.loc[seeds])
            rows.append({"Scenario": scenario, "Fault rate": f"{rate:.0%}", "Tested": f"{ma} + {pa}",
                         "Compared with": f"{mb} + {pb}", "Tested RMSE": va.loc[seeds].mean(),
                         "Reference RMSE": vb.loc[seeds].mean(), **res})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    return out


def summary(per_seed):
    g = per_seed.groupby(["Scenario", "Fault rate", "Model", "Pipeline"])["RMSE"].agg(["mean", "std"]).reset_index()
    return g.rename(columns={"mean": "RMSE mean", "std": "RMSE std"})


def main(stats_only=False):
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if stats_only:
        per_seed = pd.read_csv(PER_SEED_CSV)
    else:
        replay_rows, truth, _ = setup()
        models = build_models()
        cc = clean_cost(models, replay_rows, truth)
        cc.round(3).to_csv(CLEAN_CSV, index=False)
        print("\nCost on good data (no faults):")
        print(cc.round(2).to_string(index=False), flush=True)
        per_seed = collect(models, replay_rows, truth)
    print("\nRMSE over 20 seeds (mean, std):")
    print(summary(per_seed).round(2).to_string(index=False))
    result = analyse(per_seed)
    result.round(4).to_csv(STATS_CSV, index=False)
    show = result.copy()
    show["diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in result.iterrows()]
    show["tested better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in result.iterrows()]
    cols = ["Scenario", "Fault rate", "Tested", "Compared with", "Tested RMSE", "Reference RMSE", "diff [95% CI]",
            "tested better in", "p Holm (paired t)", "p Holm (Wilcoxon)"]
    print("\nPaired comparisons, difference = tested - reference (negative: tested is better)")
    print(show[cols].round(4).to_string(index=False))
    print("\nSaved augmented_seed_rmse.csv, augmented_tests.csv and augmented_clean.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true")
    main(stats_only=ap.parse_args().stats_only)
