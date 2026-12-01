"""Choose the edge's remaining hand-set parameters on VALIDATION data inside the training period.

The detector has two settings that were set by hand early on, partly while looking at clean data that included the
test period (REVIEW.md I-5): the robust z-score limit (Z_LIMIT = 3) and the relative sigma floor
(SIGMA_REL_FLOOR = 0.25). This script chooses them without touching the test period:

  * Validation slice: the last 15% of the training dates (the same split train_model.residual_quantiles uses),
    Bengaluru only. A pooled Random Forest is fitted on the rows BEFORE that slice (answers purged), so the
    validation predictions are honest.
  * For every (z_limit, sigma_rel_floor) in the grid, the per-field spike ratios are re-calibrated on clean
    training data before the slice (same 1% false-flag rule as calibrate_edge.py). False flags are therefore held
    constant by construction, and the grid compares only how much each setting helps under faults.
  * Score = mean validation RMSE over scenarios A and B (spikes on AQI / on AQI or PM2.5), 10% and 20% faults,
    10 seeds (101 to 110: not used by any test experiment).
  * Decision rule (fixed before running): adopt a different setting only if its mean validation RMSE beats the current
    one (3.0, 0.25) by at least 0.10 and the paired 95% interval over seeds excludes zero. Otherwise keep the
    current values. The test period is not used for this choice.

Run:  python -m src.tune_edge --z 3.0       (one z_limit per process; resumable)
      python -m src.tune_edge --analyse
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from src import config
from src.calibrate_edge import calibrate
from src.cloud_predictor import Predictor
from src.edge_node import SIGMA_REL_FLOOR, Z_LIMIT, EdgeProcessor
from src.fault_injector import KINDS
from src.paired_test import paired_stats
from src.robustness_experiment import setup
from src.severity_experiment import run
from src.train_model import TARGET, feature_cols, load_data, make_rf, purge_before, split_by_date

Z_GRID = [2.5, 3.0, 4.0]
FLOOR_GRID = [0.1, 0.25, 0.5]
SEEDS = list(range(101, 111))
RATES = [0.10, 0.20]
SCENARIOS = {"A": None, "B": ["AQI", "PM2.5"]}
MIN_GAIN = 0.10


def validation_setup():
    df = load_data()
    train, _, cutoff = split_by_date(df)
    dates = np.sort(train["Date"].unique())
    val_start = pd.Timestamp(dates[int(len(dates) * 0.85)])
    fit = purge_before(train, val_start)
    cols = feature_cols(df)
    model = make_rf()
    model.fit(fit[cols], fit[TARGET])
    predictor = Predictor(bundle={"model": model, "feature_cols": cols, "resid_q10": 0.0, "resid_q90": 0.0})
    replay_rows, truth, _ = setup(config.CITY, val_start, cutoff - pd.Timedelta(days=1))
    return predictor, replay_rows, truth, val_start


def csv_path(z):
    return config.ASSETS_DIR / f"tune_z{z}_seed_rmse.csv"


def tune_one_z(z):
    predictor, replay_rows, truth, val_start = validation_setup()
    print(f"validation slice: {replay_rows['Date'].min().date()} to {replay_rows['Date'].max().date()}, "
          f"{len(truth)} scored days, model fitted on data before {val_start.date()}", flush=True)
    path = csv_path(z)
    cols = ["z_limit", "sigma_rel_floor", "Scenario", "Fault rate", "Seed", "RMSE"]
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    for floor in FLOOR_GRID:
        have = set(zip(done["sigma_rel_floor"], done["Scenario"], done["Fault rate"], done["Seed"]))
        if all((floor, s, f"{r:.0%}", sd) in have for s in SCENARIOS for r in RATES for sd in SEEDS):
            continue
        cal = calibrate(config.CITY, val_start, z_limit=z, sigma_rel_floor=floor)        # clean data before the slice
        kw = {"z_limit": z, "sigma_rel_floor": floor, "spike_ratio": cal["ratios"]}
        new = []
        for scen, fields in SCENARIOS.items():
            for rate in RATES:
                for seed in SEEDS:
                    if (floor, scen, f"{rate:.0%}", seed) in have:
                        continue
                    settings = {"spike_fields": fields} if fields else {}
                    r = run(replay_rows, truth, predictor, True, seed, KINDS, rate=rate,
                            make_edge=lambda: EdgeProcessor(repair=True, **kw), **settings)["RMSE"]
                    new.append({"z_limit": z, "sigma_rel_floor": floor, "Scenario": scen, "Fault rate": f"{rate:.0%}",
                                "Seed": seed, "RMSE": r})
        done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
        done.round(4).to_csv(path, index=False)
        print(f"z={z} floor={floor}: validation RMSE {pd.DataFrame(new)['RMSE'].mean():.3f}  ratios {cal['ratios']}", flush=True)


def analyse():
    d = pd.concat([pd.read_csv(csv_path(z)) for z in Z_GRID if csv_path(z).exists()], ignore_index=True)
    per_seed = d.groupby(["z_limit", "sigma_rel_floor", "Seed"])["RMSE"].mean().reset_index()   # mean over the 4 cells
    summary = per_seed.groupby(["z_limit", "sigma_rel_floor"])["RMSE"].agg(["mean", "std"]).reset_index()
    summary = summary.rename(columns={"mean": "validation RMSE", "std": "std over seeds"})
    cur = per_seed[(per_seed["z_limit"] == Z_LIMIT) & (per_seed["sigma_rel_floor"] == SIGMA_REL_FLOOR)].set_index("Seed")["RMSE"]
    rows = []
    for (z, fl), g in per_seed.groupby(["z_limit", "sigma_rel_floor"]):
        s = paired_stats(g.set_index("Seed")["RMSE"].loc[cur.index], cur)
        rows.append({"z_limit": z, "sigma_rel_floor": fl, "diff vs current": s["mean diff"], "CI low": s["CI low"],
                     "CI high": s["CI high"], "better in seeds": s["a better in seeds"]})
    out = summary.merge(pd.DataFrame(rows), on=["z_limit", "sigma_rel_floor"])
    out.round(4).to_csv(config.ASSETS_DIR / "tune_edge.csv", index=False)
    print("Validation RMSE (mean over scenarios A/B and 10%/20% faults; 10 seeds); diff = setting - current (3.0, 0.25)")
    print(out.round(3).to_string(index=False))
    best = out.sort_values("validation RMSE").iloc[0]
    adopt = (best["z_limit"], best["sigma_rel_floor"]) != (Z_LIMIT, SIGMA_REL_FLOOR) \
        and best["diff vs current"] <= -MIN_GAIN and best["CI high"] < 0
    print(f"\nBest on validation: z_limit={best['z_limit']}, sigma_rel_floor={best['sigma_rel_floor']} "
          f"({best['diff vs current']:+.3f} vs current, 95% CI [{best['CI low']:+.3f}, {best['CI high']:+.3f}])")
    print("Decision rule (gain >= 0.10 and CI excludes 0):", "ADOPT the new setting" if adopt
          else "KEEP the current setting (3.0, 0.25)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, choices=Z_GRID)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        analyse()
    elif a.z is not None:
        tune_one_z(a.z)
    else:
        ap.error("give --z VALUE or --analyse")
