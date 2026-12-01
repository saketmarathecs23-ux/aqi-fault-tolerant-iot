# BUILD_PLAN.md: AQI Prediction with a Fault-Tolerant Simulated IoT Pipeline

**Owner:** Saket Marathe (1RV23CS213)
**Spec:** `iotell.md` is the full design document. This file is the execution plan. If the two ever disagree, `iotell.md` wins.
**Hardware:** none. Everything is software (Python + an MQTT broker).

---

## 0. Ground rules for Claude Code

1. Work in the order of Section 3. Do not start a phase until the previous phase's acceptance checks pass.
2. **Never skip these four things:** the next-day target shift, the persistence baseline, the closed-loop MQTT pipeline, the fault-injection robustness table.
3. **No leakage, ever.** The target is `AQI_next` (AQI shifted by -1 *within each city*). All shift/rolling/fill operations are `groupby("City")`. Splits are chronological by date, never shuffled.
4. **One feature function.** Put all feature logic in `src/features.py`. Both `data_prep.py` (training) and `edge_node.py` (streaming) must import it. Do not duplicate it.
5. **Metrics are reported on Bengaluru test rows only**, even when the model is trained on all cities.
6. Keep code plain, commented and readable. The student must be able to explain every line in a viva.
7. After each phase, run it and show the real output. Do not claim a metric you have not computed.
8. If something is ambiguous, ask the user instead of guessing.

## 1. Inputs the user must provide

| Item | Status | Notes |
|---|---|---|
| `data/raw/city_day.csv` | user downloads | Kaggle "Air Quality Data in India (2015-2020)" by rohanrao. Needs a Kaggle login. |
| Mosquitto broker | user installs locally | Used for the final demo. For development and tests, a pure-Python broker (e.g. `amqtt`) is fine. |
| aqicn.org API token | user gets one (free) | https://aqicn.org/api/ . Store it in env var `AQICN_TOKEN`, never in code or git. |

## 2. Repository layout

```
aqi-iot-prediction/
├── data/
│   ├── raw/city_day.csv
│   └── processed/{all_cities_features.csv, bengaluru_features.csv}
├── src/
│   ├── features.py               # SHARED feature logic (training + streaming)
│   ├── data_prep.py              # clean + target + features, per city
│   ├── baselines.py              # persistence baseline
│   ├── train_model.py            # LR, RF pooled, RF Bengaluru-only, walk-forward CV
│   ├── evaluate.py               # metrics, plots, seasonal + COVID analysis, ranges, categories
│   ├── explain.py                # SHAP
│   ├── fault_injector.py         # dropout / stuck / spike / delay / duplicate
│   ├── mqtt_publisher.py         # virtual sensor (CSV replay + faults)
│   ├── edge_node.py              # validate, repair, dedupe, buffer, features
│   ├── cloud_predictor.py        # load model, predict + range + category
│   ├── robustness_experiment.py  # accuracy vs fault rate, repair ON/OFF
│   ├── live_input.py             # aqicn.org reading
│   └── dashboard.py              # Streamlit (optional)
├── models/
├── notebooks/exploration.ipynb
├── report/assets/
├── requirements.txt
└── README.md
```

Dependencies: `pandas numpy scikit-learn paho-mqtt requests matplotlib shap joblib streamlit` (optional: `xgboost`, and `amqtt` for broker-free testing).

## 3. Phases (in order)

### Phase 1: Data and target
**Build:** `features.py`, `data_prep.py`, `notebooks/exploration.ipynb`.

- Load `city_day.csv`, parse `Date`, sort by `City, Date`.
- Drop rows with missing `AQI`. Forward-fill pollutant columns **within each city** with `limit=3`. Report Bengaluru's missing-value percentage. Drop pollutant columns that are mostly empty (Benzene, Toluene, Xylene are usually sparse) and justify it in a comment.
- Target: `df["AQI_next"] = df.groupby("City")["AQI"].shift(-1)`, then drop rows with NaN target.
- Features (in `features.py`): `AQI_lag1/2/3`, `AQI_roll3`, `AQI_roll7`, `month`, `dayofweek`. `AQI` (today) stays as a feature.
- One-hot encode `City` but **keep the original `City` column** for filtering.
- Drop warm-up NaN rows. Save both processed CSVs.
- EDA notebook: missing values, Bengaluru AQI over time, visible COVID dip in 2020.

**Acceptance checks:**
- [ ] A unit check proves no row's target equals a same-day value by construction (e.g. `AQI_next` for the last date of each city is dropped, and no cross-city bleed: the first row of each city has NaN lags before being dropped).
- [ ] Bengaluru row count and date range printed.
- [ ] `features.py` is importable with no dependency on training code.

### Phase 2: Baselines and models
**Build:** `baselines.py`, `train_model.py`.

- Chronological global split by date: train on the earliest ~80%, final holdout is the most recent ~20%. No shuffling.
- Models: persistence (`AQI_next = AQI`), Linear Regression (pooled), Random Forest (`n_estimators=200, random_state=42`, pooled + City), Random Forest (Bengaluru-only).
- Metrics: MAE, RMSE, R² on **Bengaluru test rows only**.
- Save the main RF to `models/rf_pooled.pkl` with joblib.

**Acceptance checks:**
- [ ] Results table printed (Persistence / LR / RF pooled / RF Bengaluru-only).
- [ ] RF beats persistence, or the result is reported honestly if it doesn't.
- [ ] Any scaler/imputer is fit on train data only.

### Phase 3: Rigorous evaluation
**Build:** `evaluate.py`.

- Walk-forward (rolling-origin) CV split by date. Show per-fold metrics.
- Prediction horizons 1, 3 and 7 days (shift -1/-3/-7). Plot error vs horizon.
- Seasonal breakdown (winter / summer / monsoon).
- COVID analysis: metrics with and without 2020.
- Prediction range: 10th/90th percentile of validation residuals, reported as `pred + [lo, hi]` (~80%). Check coverage on the test set.
- Health-category accuracy: map AQI to the six CPCB bands (0-50, 51-100, 101-200, 201-300, 301-400, 401-500), report accuracy and a confusion matrix.
- Save every plot to `report/assets/`.

**Acceptance checks:**
- [ ] Coverage figure reported (target ≈ 80%).
- [ ] All plots saved.

### Phase 4: Explainability and live input
**Build:** `explain.py`, `live_input.py`.

- SHAP: `TreeExplainer` on the RF, summary plot, and one worked high-pollution day.
- `live_input.py`: call `https://api.waqi.info/feed/bengaluru/?token=$AQICN_TOKEN`, save the raw JSON with timestamp, station name and source.
- **Gotcha:** aqicn's headline AQI is US EPA scale, not CPCB. Compare the **PM2.5 µg/m³** value to the dataset's Bengaluru PM2.5 range. The live reading is 2026 and the training data ends 2020, so this is a plausibility check, not an accuracy test. State this in the output and the report.

**Acceptance checks:**
- [ ] SHAP plot saved.
- [ ] Live reading saved with timestamp/station/source.

### Phase 5: IoT closed loop (no faults first)
**Build:** `mqtt_publisher.py`, `edge_node.py`, `cloud_predictor.py`.

Topics:
| Topic | Direction | Content |
|---|---|---|
| `aqi/<city>/raw` | sensor to edge | one day's reading (JSON) |
| `aqi/<city>/features` | edge to cloud | cleaned reading plus lags/rolling |
| `aqi/<city>/prediction` | cloud to dashboard | next-day AQI, range, category |
| `aqi/<city>/status` | sensor to all | online/offline via MQTT Last Will |

- Publisher: replay Bengaluru rows chronologically (1-2 s apart, configurable), set a Last Will on the status topic, use QoS 1.
- Edge node: validate (numeric, 0-500) → detect anomalies (z-score > 3, stuck values) → repair (last valid value / linear interpolation) → dedupe and reorder by timestamp → keep a ~7-day rolling buffer → compute features via `features.py` → publish.
- Cloud predictor: `joblib.load` the RF, subscribe to features, publish prediction + range + health category.
- **Debug order:** publisher → broker → one subscriber printing messages. Then the edge node. Then the cloud model.

**Acceptance checks:**
- [ ] One command (or a short README sequence) runs the full loop end to end.
- [ ] Streaming-computed features match `data_prep.py` features for the same days (assert this in a test).

### Phase 6: Faults and robustness (the headline IoT result)
**Build:** `fault_injector.py`, `robustness_experiment.py`, optional `dashboard.py`.

- Faults, each with a tunable rate: dropout, stuck sensor, spike/noise, delay/out-of-order, duplicate. Fault rate is a parameter (0%, 5%, 10%, 20%).
- `robustness_experiment.py`: run the pipeline over the test period for each fault rate with edge repair ON and OFF. Output this table:

| Fault rate | Edge repair OFF (RMSE) | Edge repair ON (RMSE) |
|---|---|---|
| 0% | | |
| 5% | | |
| 10% | | |
| 20% | | |

- Optional: QoS 0 vs 1 under simulated packet loss (count lost messages).
- Optional: Streamlit dashboard showing the live stream, tomorrow's prediction with range and category colour, and the live aqicn PM2.5 beside the dataset range.

**Acceptance checks:**
- [ ] Robustness table filled with real numbers, plus a plot.
- [ ] Results are reproducible (seeded faults).

### Phase 7: Docs
**Build:** `README.md` with exact run commands, plus a `report/assets/` of final plots.

- README: setup, how to run each phase, how to run the demo, how to reproduce the tables.
- Checklist from the end of `iotell.md` must be fully ticked before declaring done.

## 4. If time runs short, cut in this order
LSTM, XGBoost, dashboard, QoS experiment, prediction horizons.

**Never cut:** the target shift, persistence baseline, closed-loop MQTT, fault-injection table.

## 5. Final definition of done
- [ ] Target is `AQI_next` (per-city shift), no leakage
- [ ] All lag/rolling/fill ops grouped by `City`
- [ ] Chronological split, no shuffle
- [ ] Persistence baseline reported
- [ ] Metrics on Bengaluru test rows only
- [ ] Pooled vs Bengaluru-only table filled
- [ ] Training and streaming share the same feature code
- [ ] Closed-loop MQTT demo works with no faults
- [ ] Robustness table filled
- [ ] COVID with/without 2020 analysis done
- [ ] Live aqicn reading saved with timestamp, station and source; scale difference noted
- [ ] README with reproducible run commands
