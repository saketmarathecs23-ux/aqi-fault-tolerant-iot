"""SHAP explanations for the pooled Random Forest, on Bengaluru test rows.
Run:  python -m src.explain
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config
from src.train_model import TARGET, load_data, split_by_date

SAMPLE_SIZE = 300   # SHAP on every row is slow and unnecessary


def main():
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(config.MODEL_DIR / "rf_pooled.pkl")
    pipe, cols = bundle["model"], bundle["feature_cols"]
    imputer, rf = pipe.named_steps["imp"], pipe.named_steps["rf"]

    _, test, _ = split_by_date(load_data())
    t = test[test["City"] == config.CITY].reset_index(drop=True)

    # Worked example: the highest-pollution day in the test set (by actual next-day AQI).
    worst = int(t[TARGET].idxmax())
    sample_idx = set(np.random.RandomState(config.RANDOM_STATE).choice(len(t), min(SAMPLE_SIZE, len(t)), replace=False))
    sample_idx.add(worst)
    t_s = t.loc[sorted(sample_idx)]

    # The forest sits behind an imputer, so explain the imputed values the forest actually sees.
    X = pd.DataFrame(imputer.transform(t_s[cols]), columns=cols, index=t_s.index)
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(X)
    base = float(np.ravel(explainer.expected_value)[0])

    # 1) Global picture: which features matter overall.
    shap.summary_plot(sv, X, max_display=15, show=False)
    plt.title("SHAP summary: Bengaluru test sample")
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "shap_summary.png", dpi=150); plt.close()
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    print("Top 8 features by mean |SHAP| (AQI points):")
    print(mean_abs.head(8).round(2).to_string())

    # 2) One worked day.
    row = t.loc[worst]
    pos = list(X.index).index(worst)
    contrib = pd.Series(sv[pos], index=cols)
    pred = base + contrib.sum()
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color=["tab:red" if v > 0 else "tab:blue" for v in top.values])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (AQI points pushed up / down)")
    ax.set_title(f"{row['Date'].date()}: predicted {pred:.0f} (average prediction {base:.0f})")
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "shap_worked_day.png", dpi=150); plt.close()

    print(f"\nWorked day {row['Date'].date()}: today's AQI {row['AQI']:.0f}, actual next-day AQI {row[TARGET]:.0f}, "
          f"model prediction {pred:.1f} (average prediction {base:.1f}).")
    ups = contrib[contrib > 0].sort_values(ascending=False).head(3)
    downs = contrib[contrib < 0].sort_values().head(2)
    sentence = "Pushing the prediction UP: " + ", ".join(f"{k} ({v:+.1f})" for k, v in ups.items())
    if len(downs):
        sentence += ". Pulling it DOWN: " + ", ".join(f"{k} ({v:+.1f})" for k, v in downs.items())
    print(sentence + ".")
    print(f"\nSaved shap_summary.png and shap_worked_day.png to report/assets/")


if __name__ == "__main__":
    main()
