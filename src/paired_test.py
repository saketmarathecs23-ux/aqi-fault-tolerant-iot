"""More seeds and a paired test for the filter comparison (filter_comparison.py used only 5 seeds).

The same fault pattern is replayed through every method (same seed = same injected faults), so for each seed
we can subtract one method's RMSE from another's. Those per-seed differences are tested, not the two means:
a paired design removes the large seed-to-seed variation that the unpaired std values in the other tables hide.

Planned comparisons (fixed before running; our edge against each rival), two fault rates each:
  A. mixed faults where spikes hit AQI only (the original mixed table)
       Edge vs Hampel (calibrated);  Edge vs Hampel (t=3)
  B. mixed faults where spikes hit AQI or PM2.5
       Edge vs Hampel (calibrated) + cross-check;  Edge vs Hampel (calibrated);  Edge vs Hampel (t=3);
       Edge vs Edge without the cross-check (what does the cross-check add?)
For each: mean RMSE difference (negative = edge better), 95% confidence interval, paired t-test, Wilcoxon
signed-rank test, and in how many seeds the edge was better. p-values are also Holm-corrected across all
comparisons, because testing 12 pairs would otherwise produce false "wins" by chance.

What this does NOT cover: only the injected faults vary between seeds. The model, the city and the test period
are fixed, so the result says nothing about other cities or other years.

Run:  python -m src.paired_test              (runs missing seeds, resumable; about 40 minutes for 20 seeds)
      python -m src.paired_test --stats-only (recompute the statistics from the saved per-seed results)
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.cloud_predictor import Predictor
from src.fault_injector import KINDS
from src.filter_comparison import methods
from src.robustness_experiment import setup
from src.severity_experiment import run

N_SEEDS = 20
PAIRED_SEEDS = list(range(1, N_SEEDS + 1))          # includes the 5 seeds used elsewhere (1 to 5)
RATES = [0.10, 0.20]
SCENARIOS = {"A: spikes on AQI": None, "B: spikes on AQI or PM2.5": ["AQI", "PM2.5"]}
EDGE = "Edge (ours)"
COMPARISONS = [("A: spikes on AQI", EDGE, "Hampel (calibrated)"),
               ("A: spikes on AQI", EDGE, "Hampel (t=3)"),
               ("B: spikes on AQI or PM2.5", EDGE, "Hampel (cal.) + cross-check"),
               ("B: spikes on AQI or PM2.5", EDGE, "Hampel (calibrated)"),
               ("B: spikes on AQI or PM2.5", EDGE, "Hampel (t=3)"),
               ("B: spikes on AQI or PM2.5", EDGE, "Edge, ratio rule only")]
PER_SEED_CSV = config.ASSETS_DIR / "paired_seed_rmse.csv"
STATS_CSV = config.ASSETS_DIR / "paired_tests.csv"


def paired_stats(a, b):
    """Paired comparison of two equal-length RMSE lists. Difference = a - b (negative: a is better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    p_t = float(stats.ttest_rel(a, b).pvalue) if sd > 0 else 1.0
    p_w = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n seeds": n, "mean diff": mean, "CI low": mean - half, "CI high": mean + half,
            "p (paired t)": p_t, "p (Wilcoxon)": p_w, "a better in seeds": int((d < 0).sum())}


def holm(pvalues):
    """Holm step-down adjustment: sort p ascending, multiply by (m - rank), keep the running maximum, cap at 1."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m, adj, running = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def needed_methods():
    return sorted({m for _, a, b in COMPARISONS for m in (a, b)})


def collect(all_methods, replay_rows, truth, predictor):
    """Run every (scenario, rate, method, seed) not yet in the per-seed CSV; save after each cell."""
    done = pd.read_csv(PER_SEED_CSV) if PER_SEED_CSV.exists() else pd.DataFrame(
        columns=["Scenario", "Fault rate", "Method", "Seed", "RMSE"])
    have = set(zip(done["Scenario"], done["Fault rate"], done["Method"], done["Seed"]))
    for scenario, fields in SCENARIOS.items():
        wanted = {m for s, a, b in COMPARISONS if s == scenario for m in (a, b)}
        for rate in RATES:
            for name in sorted(wanted):
                new = []
                for seed in PAIRED_SEEDS:
                    if (scenario, f"{rate:.0%}", name, seed) in have:
                        continue
                    settings = {"spike_fields": fields} if fields else {}
                    r = run(replay_rows, truth, predictor, True, seed, KINDS, make_edge=all_methods[name],
                            rate=rate, **settings)["RMSE"]
                    new.append({"Scenario": scenario, "Fault rate": f"{rate:.0%}", "Method": name, "Seed": seed, "RMSE": r})
                if new:
                    done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                    done.round(4).to_csv(PER_SEED_CSV, index=False)
                print(f"  {scenario:<27} {rate:.0%}  {name:<28} {len(PAIRED_SEEDS)} seeds ready", flush=True)
    return done


def analyse(per_seed):
    rows = []
    for scenario, a, b in COMPARISONS:
        for rate in RATES:
            sel = per_seed[(per_seed["Scenario"] == scenario) & (per_seed["Fault rate"] == f"{rate:.0%}")]
            wa = sel[sel["Method"] == a].set_index("Seed")["RMSE"]
            wb = sel[sel["Method"] == b].set_index("Seed")["RMSE"]
            seeds = sorted(set(wa.index) & set(wb.index))
            res = paired_stats(wa.loc[seeds], wb.loc[seeds])
            rows.append({"Scenario": scenario, "Fault rate": f"{rate:.0%}", "Edge vs": b,
                         "Edge RMSE": wa.loc[seeds].mean(), "Rival RMSE": wb.loc[seeds].mean(), **res})
    out = pd.DataFrame(rows)
    out["p Holm (paired t)"] = holm(out["p (paired t)"])
    out["p Holm (Wilcoxon)"] = holm(out["p (Wilcoxon)"])
    return out


def main(stats_only=False):
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if stats_only:
        per_seed = pd.read_csv(PER_SEED_CSV)
    else:
        replay_rows, truth, _ = setup()
        thr = pd.read_csv(config.ASSETS_DIR / "filter_hampel_thresholds.csv", index_col=0).loc["chosen"]
        all_methods = methods(thr.astype(float).to_dict())
        print(f"Running {N_SEEDS} seeds for {needed_methods()}", flush=True)
        per_seed = collect(all_methods, replay_rows, truth, Predictor())
    result = analyse(per_seed)
    result.round(4).to_csv(STATS_CSV, index=False)
    show = result.copy()
    show["mean diff [95% CI]"] = [f"{r['mean diff']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]" for _, r in result.iterrows()]
    show["edge better in"] = [f"{r['a better in seeds']}/{r['n seeds']}" for _, r in result.iterrows()]
    cols = ["Scenario", "Fault rate", "Edge vs", "Edge RMSE", "Rival RMSE", "mean diff [95% CI]", "edge better in",
            "p (paired t)", "p Holm (paired t)", "p (Wilcoxon)", "p Holm (Wilcoxon)"]
    print("\nPaired comparison, difference = Edge RMSE - rival RMSE (negative: edge better)")
    print(show[cols].round(4).to_string(index=False))
    print("\nSaved paired_seed_rmse.csv and paired_tests.csv to report/assets/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true")
    main(stats_only=ap.parse_args().stats_only)
