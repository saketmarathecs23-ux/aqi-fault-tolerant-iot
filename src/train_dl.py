"""Optional: small neural networks compared with the Random Forest (same split, Bengaluru test rows only).

  LSTM : reads the last 7 daily readings (AQI + 9 pollutants + month as sin/cos) of a city, plus a
         one-hot City, and predicts next-day AQI.
  MLP  : a small feed-forward net on the SAME tabular features as the Random Forest.
Both are trained on all cities (pooled), with early stopping on a validation slice taken from the END
of the training dates. Imputing and scaling statistics come from training rows only.
Each model is trained with 3 seeds; we report mean +- std.

Run:  python -m src.train_dl
"""
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config
from src.baselines import regression_metrics
from src.data_prep import load_clean
from src.features import add_target
from src.train_model import TARGET, feature_cols, load_data, split_by_date

SEEDS = [1, 2, 3]
WINDOW = 7
MAX_EPOCHS, PATIENCE, BATCH, LR = 60, 8, 256, 1e-3
SEQ_FIELDS = ["AQI"] + config.POLLUTANTS


class LSTMReg(nn.Module):
    def __init__(self, n_in, n_city, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_city, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, seq, city):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], city], dim=1)).squeeze(1)


class MLPReg(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, _unused=None):
        return self.net(x).squeeze(1)


def build_sequences(clean):
    """One sample per (city, day t): the 7 rows ending at t, and the AQI of the next row (row-based,
    like the lag features). Returns arrays plus a frame describing each sample (City, Date, y)."""
    df = add_target(clean).reset_index(drop=True)
    month = df["Date"].dt.month.to_numpy()
    feats = np.column_stack([df[SEQ_FIELDS].to_numpy(float), np.sin(2 * np.pi * month / 12),
                             np.cos(2 * np.pi * month / 12)])
    cities = sorted(df["City"].unique())
    city_idx = df["City"].map({c: i for i, c in enumerate(cities)}).to_numpy()
    idx = []
    for c in range(len(cities)):
        rows = np.flatnonzero(city_idx == c)
        idx += [t for t in rows[WINDOW - 1:] if not np.isnan(df.at[t, TARGET])]
    idx = np.array(idx)
    X = feats[idx[:, None] + np.arange(-(WINDOW - 1), 1)]                  # (n, 7, 12)
    city_onehot = np.eye(len(cities), dtype=np.float32)[city_idx[idx]]
    info = pd.DataFrame({"City": df["City"].to_numpy()[idx], "Date": df["Date"].to_numpy()[idx],
                         "y": df[TARGET].to_numpy()[idx]})
    return X, city_onehot, info


def fit_predict(model, tr, va, te, seed):
    """Train with early stopping on val; return predictions for test (in original AQI units)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    (Xtr, Ctr, ytr), (Xva, Cva, yva), (Xte, Cte) = tr, va, te
    ym, ys = ytr.mean(), ytr.std()
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Xtr, Ctr, Xva, Cva, Xte, Cte = map(t, (Xtr, Ctr, Xva, Cva, Xte, Cte))
    ytr_t, yva_t = t((ytr - ym) / ys), t((yva - ym) / ys)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    best, best_state, bad = np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xtr[b], Ctr[b]), ytr_t[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(model(Xva, Cva), yva_t).item()
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(Xte, Cte).numpy() * ys + ym, epoch + 1


def lstm_data(val_start):
    X, C, info = build_sequences(load_clean())
    train_fit = (info["Date"] + pd.Timedelta(days=1) < val_start).to_numpy()
    # Fill missing pollutants with the TRAIN-FIT median, then standardise with train-fit mean/std.
    med = np.nanmedian(X[train_fit].reshape(-1, X.shape[2]), axis=0)
    X = np.where(np.isnan(X), med, X)
    flat = X[train_fit].reshape(-1, X.shape[2])
    mu, sd = flat.mean(axis=0), flat.std(axis=0) + 1e-6
    X = ((X - mu) / sd).astype(np.float32)
    return X, C, info


def tabular_data():
    df = load_data()
    cols = feature_cols(df)
    X = df[cols].to_numpy(float)
    info = df[["City", "Date"]].copy()
    info["y"] = df[TARGET].to_numpy()
    return X, np.zeros((len(df), 1), dtype=np.float32), info


def evaluate(name, make_model, X, C, info, cutoff, val_start, tabular):
    dates, target_date = info["Date"], info["Date"] + pd.Timedelta(days=1)
    # Purged boundaries: a row is used for training / validation only if its ANSWER is still in that period.
    tr = (target_date < val_start).to_numpy()
    va = ((dates >= val_start) & (target_date < cutoff)).to_numpy()
    te = ((dates >= cutoff) & (info["City"] == config.CITY)).to_numpy()
    if tabular:                                        # impute + scale from training rows only
        med = np.nanmedian(X[tr], axis=0)
        X = np.where(np.isnan(X), med, X)
        X = ((X - X[tr].mean(axis=0)) / (X[tr].std(axis=0) + 1e-6)).astype(np.float32)
    y = info["y"].to_numpy()
    rows = []
    for seed in SEEDS:
        t0 = time.time()
        pred, epochs = fit_predict(make_model(), (X[tr], C[tr], y[tr]), (X[va], C[va], y[va]), (X[te], C[te]), seed)
        m = regression_metrics(y[te], pred)
        rows.append({**m, "time": time.time() - t0})
        print(f"  {name} seed {seed}: epochs {epochs}, MAE {m['MAE']:.2f}, RMSE {m['RMSE']:.2f}, R2 {m['R2']:.3f}", flush=True)
    r = pd.DataFrame(rows)
    return {"Model": name, "Trained on": "pooled + City", "Bengaluru MAE": r["MAE"].mean(),
            "Bengaluru RMSE": r["RMSE"].mean(), "Bengaluru R2": r["R2"].mean(), "Train time (s)": r["time"].mean(),
            "RMSE std over seeds": r["RMSE"].std()}


def main():
    df = load_data()
    _, _, cutoff = split_by_date(df)
    dates = np.sort(df["Date"].unique())
    train_dates = dates[dates < np.datetime64(cutoff)]
    val_start = pd.Timestamp(train_dates[int(len(train_dates) * 0.85)])
    print(f"Split at {cutoff.date()}; validation (early stopping) from {val_start.date()}; "
          f"{len(SEEDS)} seeds per model\n")

    results = []
    X, C, info = lstm_data(val_start)
    results.append(evaluate("LSTM (7-day window)", lambda: LSTMReg(X.shape[2], C.shape[1]), X, C, info,
                            cutoff, val_start, tabular=False))
    X, C, info = tabular_data()
    results.append(evaluate("MLP (tabular features)", lambda: MLPReg(X.shape[1]), X, C, info,
                            cutoff, val_start, tabular=True))

    base = pd.read_csv(config.ASSETS_DIR / "results_table.csv", keep_default_na=False)
    combined = pd.concat([base, pd.DataFrame(results)], ignore_index=True)
    print("\nResults on Bengaluru test rows only:")
    print(combined.round(3).to_string(index=False))
    combined.round(4).to_csv(config.ASSETS_DIR / "results_table_with_dl.csv", index=False)
    print("\nSaved report/assets/results_table_with_dl.csv")   # relative path: a non-ASCII folder name crashes the Windows console


if __name__ == "__main__":
    main()
