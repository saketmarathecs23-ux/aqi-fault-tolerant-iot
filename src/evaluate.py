"""Rigorous evaluation: walk-forward CV, horizons, seasons, COVID, prediction range, categories.
Every number is on Bengaluru test rows only. Plots go to report/assets/.
Run:  python -m src.evaluate
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config
from src.baselines import persistence_predict, regression_metrics
from src.data_prep import build_features, load_clean
from src.features import CPCB_BANDS, cpcb_category
from src.train_model import TARGET, feature_cols, load_data, make_rf, purge_before, split_by_date

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
           6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
LOCKDOWN = pd.Timestamp("2020-03-25")
CATEGORIES = [name for _, name in CPCB_BANDS]


def blr_only(df):
    return df[df["City"] == config.CITY]


def walk_forward(df):
    """Rolling origin: each half-year of 2017-2020 is a test fold, trained on everything earlier."""
    starts = pd.date_range("2017-01-01", "2020-01-01", freq="6MS")
    ends = list(starts[1:]) + [df["Date"].max() + pd.Timedelta(days=1)]
    cols, rows = feature_cols(df), []
    for s, e in zip(starts, ends):
        fold = blr_only(df[(df["Date"] >= s) & (df["Date"] < e)])
        train = purge_before(df, s, 1)
        model = make_rf().fit(train[cols], train[TARGET])
        rf = regression_metrics(fold[TARGET], model.predict(fold[cols]))
        ps = regression_metrics(fold[TARGET], persistence_predict(fold))
        rows.append({"Fold": f"{s.date()} to {(e - pd.Timedelta(days=1)).date()}", "Train rows": len(train),
                     "Bengaluru test rows": len(fold), "RF RMSE": rf["RMSE"], "RF MAE": rf["MAE"],
                     "Persistence RMSE": ps["RMSE"], "Persistence MAE": ps["MAE"]})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(config.ASSETS_DIR / "walk_forward.csv", index=False)
    x = np.arange(len(out))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, out["Persistence RMSE"], 0.4, label="Persistence")
    ax.bar(x + 0.2, out["RF RMSE"], 0.4, label="Random Forest")
    ax.set_xticks(x, [f.split(" to ")[0] for f in out["Fold"]], rotation=30)
    ax.set_ylabel("Bengaluru RMSE"); ax.set_title("Walk-forward CV (each bar = a 6-month test fold)")
    ax.legend(); plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "walk_forward.png", dpi=150); plt.close()
    return out


def horizons(clean, cutoff):
    """Re-target at 1, 3 and 7 days ahead; train pooled RF each time, score on Bengaluru."""
    rows = []
    for h in (1, 3, 7):
        d = build_features(clean, horizon=h)
        train, test = purge_before(d, cutoff, h), d[d["Date"] >= cutoff]
        t_blr, cols = blr_only(test), feature_cols(d)
        model = make_rf().fit(train[cols], train[TARGET])
        rf = regression_metrics(t_blr[TARGET], model.predict(t_blr[cols]))
        ps = regression_metrics(t_blr[TARGET], persistence_predict(t_blr))
        rows.append({"Horizon (days)": h, "Bengaluru test rows": len(t_blr), "RF MAE": rf["MAE"], "RF RMSE": rf["RMSE"],
                     "RF R2": rf["R2"], "Persistence MAE": ps["MAE"], "Persistence RMSE": ps["RMSE"], "Persistence R2": ps["R2"]})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(config.ASSETS_DIR / "horizons.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(out["Horizon (days)"], out["Persistence RMSE"], "o-", label="Persistence")
    ax.plot(out["Horizon (days)"], out["RF RMSE"], "o-", label="Random Forest")
    ax.set_xticks([1, 3, 7]); ax.set_xlabel("Days ahead"); ax.set_ylabel("Bengaluru RMSE")
    ax.set_title("Error grows with forecast horizon"); ax.legend(); plt.tight_layout()
    plt.savefig(config.ASSETS_DIR / "horizons.png", dpi=150); plt.close()
    return out


def score_table(groups):
    """groups: {label: dataframe with y, rf, persist columns} -> table of metrics."""
    rows = []
    for label, g in groups.items():
        if len(g) < 2:
            continue
        rf, ps = regression_metrics(g["y"], g["rf"]), regression_metrics(g["y"], g["persist"])
        rows.append({"Subset": label, "Rows": len(g), "RF RMSE": rf["RMSE"], "RF MAE": rf["MAE"],
                     "Persistence RMSE": ps["RMSE"], "Persistence MAE": ps["MAE"]})
    return pd.DataFrame(rows)


def main():
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    _, test, cutoff = split_by_date(df)
    bundle = joblib.load(config.MODEL_DIR / "rf_pooled.pkl")
    model, cols, q10, q90 = bundle["model"], bundle["feature_cols"], bundle["resid_q10"], bundle["resid_q90"]

    t = blr_only(test).copy()
    t["y"], t["rf"], t["persist"] = t[TARGET], model.predict(t[cols]), persistence_predict(t)
    print(f"Test period starts {cutoff.date()}; Bengaluru test rows: {len(t)}\n")

    print("1) Walk-forward CV (train on everything before each fold):")
    print(walk_forward(df).round(2).to_string(index=False))

    print("\n2) Prediction horizons (RF pooled, purged training):")
    print(horizons(load_clean(), cutoff).round(2).to_string(index=False))

    print("\n3) Seasonal breakdown on the test set:")
    t["Season"] = t["Date"].dt.month.map(SEASONS)
    seasons = score_table({s: g for s, g in t.groupby("Season")})
    print(seasons.round(2).to_string(index=False))
    seasons.round(3).to_csv(config.ASSETS_DIR / "seasonal.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(seasons))
    ax.bar(x - 0.2, seasons["Persistence RMSE"], 0.4, label="Persistence")
    ax.bar(x + 0.2, seasons["RF RMSE"], 0.4, label="Random Forest")
    ax.set_xticks(x, seasons["Subset"]); ax.set_ylabel("RMSE"); ax.set_title("Error by season (test set)")
    ax.legend(); plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "seasonal.png", dpi=150); plt.close()

    print("\n4) COVID-19 analysis:")
    covid = score_table({"Full test set": t, "Excluding 2020": t[t["Date"].dt.year < 2020],
                         "2020 only": t[t["Date"].dt.year == 2020], "From lockdown (25 Mar 2020)": t[t["Date"] >= LOCKDOWN]})
    print(covid.round(2).to_string(index=False))
    covid.round(3).to_csv(config.ASSETS_DIR / "covid.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t["Date"], t["y"], lw=1, label="Actual")
    ax.plot(t["Date"], t["rf"], lw=1, label="RF prediction")
    ax.axvline(LOCKDOWN, color="red", ls="--", label="lockdown")
    ax.set_ylabel("Next-day AQI"); ax.set_title("Bengaluru test period: actual vs predicted"); ax.legend()
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "test_actual_vs_pred.png", dpi=150); plt.close()

    print("\n5) Prediction range (pred + [q10, q90] from validation residuals):")
    lo, hi = t["rf"] + q10, t["rf"] + q90
    inside = ((t["y"] >= lo) & (t["y"] <= hi))
    print(f"   q10={q10:.2f}, q90={q90:.2f}; coverage on Bengaluru test = {inside.mean() * 100:.1f}% (target ~80%)")
    for label, mask in (("excluding 2020", t["Date"].dt.year < 2020), ("2020 only", t["Date"].dt.year == 2020)):
        print(f"   coverage {label}: {inside[mask].mean() * 100:.1f}% ({mask.sum()} rows)")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(t["Date"], lo, hi, alpha=0.3, label="80% range")
    ax.plot(t["Date"], t["y"], lw=1, color="k", label="Actual")
    ax.plot(t["Date"], t["rf"], lw=1, label="RF prediction")
    ax.set_ylabel("Next-day AQI"); ax.set_title(f"Prediction range, coverage {inside.mean() * 100:.0f}%"); ax.legend()
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "prediction_range.png", dpi=150); plt.close()

    print("\n6) Health-category accuracy (six CPCB bands):")
    actual_cat = t["y"].map(cpcb_category)
    rf_cat, ps_cat = t["rf"].map(cpcb_category), t["persist"].map(cpcb_category)
    print(f"   RF accuracy: {(rf_cat == actual_cat).mean() * 100:.1f}%   "
          f"Persistence accuracy: {(ps_cat == actual_cat).mean() * 100:.1f}%")
    cm = confusion_matrix(actual_cat, rf_cat, labels=CATEGORIES)
    print(pd.DataFrame(cm, index=[f"actual {c}" for c in CATEGORIES], columns=CATEGORIES).to_string())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6), CATEGORIES, rotation=40, ha="right"); ax.set_yticks(range(6), CATEGORIES)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Health category confusion matrix (RF)")
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "category_confusion.png", dpi=150); plt.close()
    print(f"\nPlots and CSVs saved to report/assets/")


if __name__ == "__main__":
    main()
