# AI-Based Air Quality Prediction with a Fault-Tolerant Simulated IoT Pipeline

**USN:** 1RV23CS213
**Domain:** Artificial Intelligence and Machine Learning → Predictive Analytics (IoT-integrated)

> **How to use this document:** Part 1 explains the project in plain language so you truly understand it. Part 2 is the technical design. Part 3 is the day-by-day build plan. Part 4 is for the report, PPT and viva. Read Part 1 twice before touching any code.

---

# PART 1: UNDERSTANDING THE PROJECT

## 1.1 The one-paragraph version

We use five years of daily air-quality records from Indian cities to teach a machine-learning model to **predict tomorrow's AQI**. To make it an IoT project, we pretend each monitoring station is an IoT sensor that sends readings over a messaging network (MQTT). The readings are cleaned and prepared near the "edge", a model makes predictions in the "cloud", and a dashboard shows the result. We deliberately **break the sensors** (dropped, stuck and noisy readings) to see how well the system copes.

## 1.2 Key concepts

### What is AQI?
The **Air Quality Index** is a single number (0-500 in India's CPCB system) that summarises how polluted the air is. It's calculated from pollutant concentrations such as PM2.5, PM10, NO2, SO2, CO and O3. Higher means worse.

| AQI range | Category | Meaning |
|---|---|---|
| 0-50 | Good | Minimal impact |
| 51-100 | Satisfactory | Minor discomfort to sensitive people |
| 101-200 | Moderate | Breathing discomfort for lungs/heart patients |
| 201-300 | Poor | Discomfort on prolonged exposure |
| 301-400 | Very Poor | Respiratory illness on prolonged exposure |
| 401-500 | Severe | Affects healthy people too |

### What is PM2.5?
Particles smaller than 2.5 micrometres. They are tiny enough to enter the bloodstream through the lungs, which makes them the most health-relevant pollutant and usually the biggest driver of AQI.

### What is a time series, and why is it special?
Data ordered by time. Today's value depends on yesterday's. That means you **cannot shuffle** the data when splitting it into train and test sets (see 1.4).

### What is a "lag feature"?
A lag feature is just *a past value used as an input*.

> To predict tomorrow's AQI, we give the model "AQI yesterday" (`lag1`), "AQI two days ago" (`lag2`), and so on.

Air quality has **inertia**. A polluted day is usually followed by another polluted day, so recent history is very informative.

### What is a Random Forest?
Imagine asking 200 different people to estimate tomorrow's AQI, where each person has seen a slightly different random slice of the data. You average their answers. Each "person" is a decision tree (a flowchart of yes/no questions like "Is PM2.5 > 80?"). Averaging many trees makes the result stable and accurate. It also tells you **which inputs mattered most**.

### What is MQTT?
A lightweight messaging system for IoT, built on **publish/subscribe**:

- A **broker** (Mosquitto) is like a post office.
- A **publisher** (a sensor) drops a message into a named **topic** (like `aqi/bengaluru/raw`).
- A **subscriber** (our program) signs up to that topic and receives every message.
- Sensors and receivers never talk directly. The broker decouples them, which is why MQTT suits thousands of small devices.

### What are "edge" and "cloud"?
- **Edge:** computing done close to the sensor, with limited resources. In our project: cleaning bad readings, filling gaps and computing features.
- **Cloud:** heavier computing done centrally. In our project: running the ML model.

Why split them? Sending only useful, cleaned data saves bandwidth, and the heavy model can be updated in one place.

### What is a "digital twin"?
A live software copy of something physical. Our dashboard is a small digital twin of a city's air quality: it mirrors readings as they arrive and shows what the model expects next.

## 1.3 The system in one picture

```
 ┌──────────────────┐    raw readings     ┌────────────────────┐
 │ VIRTUAL SENSORS  │ ──────────────────► │   MQTT BROKER      │
 │ (CSV replay +    │  topic:             │   (Mosquitto)      │
 │  fault injector) │  aqi/<city>/raw     └─────────┬──────────┘
 └──────────────────┘                               │
                                                    ▼
                                         ┌────────────────────┐
                                         │     EDGE NODE      │
                                         │ • validate reading │
                                         │ • fix gaps/spikes  │
                                         │ • build features   │
                                         └─────────┬──────────┘
                                                   │ topic: aqi/<city>/features
                                                   ▼
                                         ┌────────────────────┐
                                         │    CLOUD MODEL     │
                                         │ • predict next-day │
                                         │   AQI + range      │
                                         │ • health category  │
                                         └─────────┬──────────┘
                                                   │ topic: aqi/<city>/prediction
                                                   ▼
                                         ┌────────────────────┐
                                         │ DASHBOARD (twin)   │
                                         │ live vs predicted  │
                                         └────────────────────┘
```

This is a **closed loop**: sensor → network → edge → cloud → prediction → display. Everything happens through the broker, like a real IoT system.

## 1.4 The five ideas you MUST be able to explain

**Idea 1: We predict the NEXT day, not the same day.**
AQI is *calculated from* the pollutants. If you feed today's pollutants and ask for today's AQI, the model just reverses a formula and looks amazingly accurate. That's **target leakage**, which is cheating. So our target is **tomorrow's AQI** (`AQI_next`), built by shifting AQI up by one day *within each city*.

**Idea 2: Chronological split, never shuffled.**
If you shuffle, the model trains on days from 2019 to "predict" 2018. In real life you never know the future. We train on the past and test on the most recent period.

**Idea 3: Always compare against a dumb baseline.**
The simplest forecast is **persistence**: "tomorrow = today". Any model must beat this to be worth anything. If the Random Forest only barely beats it, that's an honest, interesting finding.

**Idea 4: Pooling cities (City-as-Feature).**
Training on all 26 cities gives about 20,000 rows instead of about 2,000, so the model learns general patterns. Including `City` as a feature lets it still learn that Bengaluru's baseline differs from Delhi's. We evaluate **only on Bengaluru** and compare with a Bengaluru-only model to prove whether pooling helped.

**Idea 5: The simulation is only realistic if it can fail.**
Real sensors drop out, get stuck and spike. CSV data is perfectly clean, so a pipeline that works on it proves little. **Fault injection** tests whether the system is robust.

## 1.5 What changed from the original plan

| Original | Revised | Why |
|---|---|---|
| Weather features considered | **Removed** | No suitable Kaggle weather dataset exists; `month` acts as a seasonal proxy |
| MQTT just replayed a CSV | **Closed-loop pipeline** (edge node → cloud model → prediction topic) | Makes the IoT part functional, not decorative |
| Clean simulated data | **Fault injection** | Tests robustness, which is great WP2 material |
| One 80/20 split | **Walk-forward validation** plus persistence baseline | More honest and rigorous |
| Single-number predictions | **Prediction range** plus **health category** | More useful and more impressive |
| Feature importance only | **SHAP** explanations | Explains individual predictions |
| No discussion of COVID | **Lockdown analysis** | Real distribution shift, a strong talking point |

---

# PART 2: TECHNICAL DESIGN

## 2.1 Dataset

**Primary:** Kaggle "Air Quality Data in India (2015-2020)" by rohanrao, file `city_day.csv`.

- 26 cities, about 20,000 daily rows, from CPCB (Central Pollution Control Board).
- Columns: `City, Date, PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI, AQI_Bucket`.
- No weather columns. Bengaluru is included (roughly 2,000 daily rows).

**Local live input:** one real reading from the aqicn.org API (free token at aqicn.org/api). The data has to be cited with timestamp and station.

> ⚠️ **Gotcha:** aqicn.org's headline AQI is typically on the **US EPA scale**, not India's CPCB scale, so the numbers aren't directly comparable. For your sanity check, compare the **PM2.5 concentration (µg/m³)** from the live feed against the dataset's PM2.5 range for Bengaluru, and state the scale difference in your report. Also note that the live reading is from 2026 while the training data ends in 2020, so this is a **plausibility check**, not an accuracy test.

## 2.2 Folder structure

```
aqi-iot-prediction/
├── data/
│   ├── raw/city_day.csv
│   └── processed/
│       ├── all_cities_features.csv
│       └── bengaluru_features.csv
├── src/
│   ├── data_prep.py            # clean + features + target (per city)
│   ├── baselines.py            # persistence baseline
│   ├── train_model.py          # LR, RF (+ optional XGBoost), walk-forward CV
│   ├── evaluate.py             # metrics, plots, seasonal + COVID analysis
│   ├── explain.py              # SHAP plots
│   ├── fault_injector.py       # drop / stuck / spike / delay faults
│   ├── mqtt_publisher.py       # virtual sensor (CSV replay + faults)
│   ├── edge_node.py            # subscribes to raw, cleans, builds features
│   ├── cloud_predictor.py      # subscribes to features, predicts, publishes
│   ├── robustness_experiment.py# accuracy vs fault rate
│   ├── live_input.py           # aqicn.org API reading
│   └── dashboard.py            # Streamlit (optional)
├── models/                     # saved models (.pkl)
├── notebooks/exploration.ipynb # EDA, report screenshots
├── report/assets/              # plots, diagrams
├── requirements.txt
└── README.md
```

Install: `pip install pandas numpy scikit-learn paho-mqtt requests streamlit matplotlib shap joblib` (add `xgboost` if you use it). Install Mosquitto locally.

## 2.3 Data preparation (`data_prep.py`)

**Everything is done per city.** Always `groupby('City')` before shifting, filling or rolling. Otherwise Delhi's last row leaks into Ahmedabad's first row.

**Step 1: Load and sort**
- Parse `Date`, sort by `City, Date`.

**Step 2: Missing values**
- Drop rows where `AQI` is missing (it's our target source).
- Forward-fill pollutant columns **within each city**, with a limit (e.g. 3 days) so you don't fill huge gaps with stale data.
- Check how much of Bengaluru is missing and **report it**.
- Drop pollutant columns that are mostly empty (Benzene, Toluene and Xylene are often very sparse). Justify your choice.

**Step 3: Build the target (the crucial line)**
```python
df["AQI_next"] = df.groupby("City")["AQI"].shift(-1)
df = df.dropna(subset=["AQI_next"])
```
Row *t* now holds today's features and **tomorrow's** AQI as the answer.

**Step 4: Features**
```python
g = df.groupby("City")["AQI"]
df["AQI_lag1"] = g.shift(1)
df["AQI_lag2"] = g.shift(2)
df["AQI_lag3"] = g.shift(3)
df["AQI_roll3"] = g.transform(lambda s: s.rolling(3).mean())
df["AQI_roll7"] = g.transform(lambda s: s.rolling(7).mean())
df["month"] = df["Date"].dt.month
df["dayofweek"] = df["Date"].dt.dayofweek
```
(`AQI` itself is today's value and stays as a feature, so lag1 is *yesterday*.)

**Step 5: Encode City**
One-hot encode `City` (`pd.get_dummies`). **Keep the original `City` column too**, so you can filter to Bengaluru at evaluation time.

**Step 6: Drop warm-up rows** with NaN from lags and rolling windows, and save to `data/processed/`.

## 2.4 Models and evaluation

### Models
1. **Persistence baseline:** predict `AQI_next = AQI` (today).
2. **Linear Regression:** simple, interpretable baseline.
3. **Random Forest** (`n_estimators=200, random_state=42`): the main model.
4. *(Optional)* **XGBoost/LightGBM:** often slightly better; adds a comparison point.
5. *(Optional, only if time remains)* LSTM. With about 2,000 Bengaluru rows it probably won't beat Random Forest, and saying so is a valid conclusion.

### Validation: walk-forward (rolling origin)
Instead of a single split, evaluate repeatedly as time moves forward:

```
Fold 1: train 2015-2016          → test 2017 H1
Fold 2: train 2015-2017 H1       → test 2017 H2
Fold 3: train 2015-2017          → test 2018 H1
... and so on
```
Split by **date**, globally across all cities (simple and defensible). This shows whether performance is stable over time, not a lucky single split.

Also keep a **final holdout**: the most recent ~20% by date for the headline test numbers.

### Metrics (know the formulas)
Let *yᵢ* be the actual AQI, *ŷᵢ* the predicted AQI, *n* the number of test rows.

- **MAE** = (1/n) Σ |yᵢ − ŷᵢ| → average miss, in AQI units.
- **RMSE** = √[(1/n) Σ (yᵢ − ŷᵢ)²] → like MAE but punishes big misses more.
- **R²** = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² → share of variation explained (1 = perfect, 0 = no better than predicting the mean).

**Always report on Bengaluru rows of the test set**, not on all cities.

### The main results table to produce

| Model | Trained on | Bengaluru MAE | Bengaluru RMSE | Bengaluru R² |
|---|---|---|---|---|
| Persistence | n/a | | | |
| Linear Regression | pooled | | | |
| Random Forest | pooled + City | | | |
| Random Forest | Bengaluru-only | | | |
| *(XGBoost)* | pooled + City | | | |

Fill it in after running. Add training time as a column if you compare several models.

### Extra analysis that will impress the panel

**a) Prediction horizons:** repeat for 1, 3 and 7 days ahead (shift by -1, -3 and -7). Plot error vs horizon. It shows forecasts get worse the further out you go.

**b) Seasonal breakdown:** report RMSE separately for winter, summer and monsoon. Expect the worst errors during winter pollution spikes.

**c) COVID-19 lockdown (March 2020 onwards):** the final 20% of data includes the lockdown, when pollution dropped sharply and unnaturally. Report metrics **with and without 2020** and explain that the model has never seen anything like this, which is a *distribution shift*.

**d) Prediction ranges (uncertainty):** a single number is overconfident. A simple, explainable method:
1. On a validation set, compute residuals = actual − predicted.
2. Take the 10th and 90th percentiles of the residuals (say −18 and +22).
3. For each new prediction, report `prediction + [−18, +22]` as an ~80% range.
4. Check **coverage**: in the test set, did about 80% of actual values fall inside the range?

**e) Health category accuracy:** convert predicted and actual AQI into the six CPCB categories and report accuracy plus a confusion matrix. Users care more about "will it be Poor?" than "will it be 213?".

**f) SHAP explanations** (`explain.py`):
```python
import shap
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test_sample)
shap.summary_plot(shap_values, X_test_sample)
```
SHAP shows how much each feature pushed a specific prediction up or down. Pick one high-pollution day and explain it in a sentence ("lag1 AQI and PM2.5 pushed the prediction up by 40 points").

## 2.5 The IoT pipeline

### Topic design
| Topic | Direction | Content |
|---|---|---|
| `aqi/<city>/raw` | sensor → edge | One day's reading (JSON) |
| `aqi/<city>/features` | edge → cloud | Cleaned reading plus computed lags/rolling features |
| `aqi/<city>/prediction` | cloud → dashboard | Next-day AQI, range, category |
| `aqi/<city>/status` | sensor → everyone | Online/offline (uses MQTT Last Will) |

### `mqtt_publisher.py` (virtual sensor)
- Reads Bengaluru's rows chronologically and publishes each as JSON, one every 1-2 seconds.
- Passes each message through `fault_injector.py` before sending.
- Sets a **Last Will and Testament** message on `aqi/<city>/status`, so the broker announces "offline" if the sensor dies unexpectedly.

### `fault_injector.py`: the failure modes
| Fault | What it simulates | How |
|---|---|---|
| **Dropout** | Network or power loss | Skip publishing with probability *p* |
| **Stuck sensor** | Frozen sensor | Repeat the previous value for *k* readings |
| **Spike/noise** | Electrical interference or a miscalibrated sensor | Multiply the value by a random large factor, or add noise |
| **Delay/out-of-order** | Network latency | Hold some messages and send them later |
| **Duplicate** | Retransmission | Send the same message twice |

Make the fault rate a parameter (0%, 5%, 10%, 20%).

### `edge_node.py` (edge layer)
Subscribes to `aqi/<city>/raw` and for each message:
1. **Validate:** is the AQI in a plausible range (0-500)? Is it a number?
2. **Detect anomalies:** flag values far from the recent mean (z-score > 3) or identical for many days (stuck).
3. **Repair:** fill a missing/invalid value using the last valid value or linear interpolation.
4. **Deduplicate / reorder** using timestamps.
5. **Maintain a rolling buffer** of the last ~7 days.
6. **Compute features** (lag1-3, roll3, roll7, month, dayofweek) from the buffer.
7. Publish the feature vector to `aqi/<city>/features`.

> The edge node uses **identical feature logic** to `data_prep.py`. A common bug is computing features differently in training and in streaming. Put the feature function in one shared module and import it in both places.

### `cloud_predictor.py` (cloud layer)
- Loads the saved Random Forest (`joblib.load`).
- Subscribes to `aqi/<city>/features`, predicts next-day AQI, adds the ±range and the health category.
- Publishes to `aqi/<city>/prediction`.

### MQTT QoS levels (a likely viva question)
| QoS | Meaning | Use case |
|---|---|---|
| 0 | At most once ("fire and forget") | Frequent readings where one loss is fine |
| 1 | At least once (may duplicate) | Our choice for sensor readings, balancing reliability and overhead |
| 2 | Exactly once (heaviest) | Critical commands |

**Experiment (optional):** run with QoS 0 vs 1 under packet loss and count lost messages.

### `robustness_experiment.py`: the headline IoT result
Run the whole pipeline over the test period for each combination:

| Fault rate | Edge repair OFF (RMSE) | Edge repair ON (RMSE) |
|---|---|---|
| 0% | | |
| 5% | | |
| 10% | | |
| 20% | | |

Expected story: without repair, error rises quickly with faults. With edge repair, it degrades gracefully. This single table justifies the whole edge-layer design.

### `live_input.py`
```python
import requests
r = requests.get("https://api.waqi.info/feed/bengaluru/?token=YOUR_TOKEN")
data = r.json()["data"]
# record: station name, time, pm25 value (from data["iaqi"]["pm25"]["v"]), AQI
```
Save the response with its timestamp. Cite it as "Source: aqicn.org (CPCB station feed), retrieved &lt;date/time&gt;".

### `dashboard.py` (optional)
Streamlit app showing: the live stream of readings, tomorrow's prediction with its range and health-colour badge, and the live aqicn.org PM2.5 reading beside the dataset's Bengaluru range.

---

# PART 3: BUILD PLAN (7 DAYS)

| Day | Goal | Deliverables |
|---|---|---|
| **1** | Setup + data | Repo, install tools, download dataset, EDA notebook (missing values, Bengaluru plots, COVID dip). Write `data_prep.py` with the target shift. |
| **2** | Baselines + models | `baselines.py`, `train_model.py` (LR + RF, pooled), first metrics on Bengaluru. Verify there's **no leakage**. |
| **3** | Rigorous evaluation | Walk-forward CV, Bengaluru-only vs pooled comparison, horizons (1/3/7), seasonal and COVID analysis, prediction ranges, health-category accuracy. |
| **4** | Explainability + live input | `explain.py` (SHAP), `live_input.py` with aqicn token, finalise result tables and plots. |
| **5** | IoT pipeline | Install Mosquitto. Write `mqtt_publisher.py`, `edge_node.py`, `cloud_predictor.py`. Get the closed loop running with **no faults** first. |
| **6** | Faults + robustness | `fault_injector.py`, `robustness_experiment.py`, QoS experiment (optional), Streamlit dashboard (optional). |
| **7** | Write-up + viva prep | Report, PPT, rehearse viva questions, README, final run-through of the demo. |

**If you run short on time, cut in this order:** LSTM, XGBoost, dashboard, QoS experiment, horizons. **Never cut:** the target shift, persistence baseline, closed-loop MQTT and fault-injection table.

**Debugging order for the pipeline:** get publisher → broker → one subscriber printing messages first. Add the edge node. Then add the cloud model. Add faults last.

---

# PART 4: REPORT, PPT AND VIVA

## 4.1 Assumptions to state explicitly
1. CPCB data is treated as ground truth.
2. Each station or city is treated as a virtual sensor node.
3. Predictions are for next day (1 day ahead) unless stated.
4. Missing values are filled by forward-fill within each city (with a limit).
5. A global chronological split by date is used.

## 4.2 Limitations (write all of these, since honesty scores well)
- **Simulated sensors:** data is replayed historical CSV, not live hardware. Faults are synthetic approximations of real failures.
- **No meteorological data:** wind, rain and humidity strongly affect AQI. Month acts as a seasonal proxy only. Adding weather is future work.
- **Data ends in 2020:** the model hasn't seen recent years. The 2026 live reading is only a plausibility check.
- **COVID-19 distribution shift:** the lockdown period behaves unlike the training data.
- **Scale mismatch:** aqicn.org uses a different AQI scale from CPCB.
- **Small Bengaluru sample:** about 2,000 rows limits what complex models can learn.
- **Aggregation:** city-level AQI hides differences between neighbourhoods.

## 4.3 Trade-offs for WP2 (technical and non-technical)
- **Pooled vs local model:** more data and general patterns vs local specificity.
- **Linear vs Random Forest vs deep learning:** interpretability and data needs vs accuracy.
- **Edge vs cloud:** edge saves bandwidth and gives low latency but has limited compute; cloud is powerful but depends on connectivity.
- **QoS 0 vs 1 vs 2:** reliability vs overhead and battery.
- **Cost and calibration:** a real deployment needs low-cost PM sensors (cheap but drift and need calibration) vs reference-grade monitors (accurate but expensive).
- **Equity and ethics:** monitors are unevenly distributed, so some neighbourhoods are invisible to the system. Predictions could influence property prices, public advisories and school closures, so false alarms and misses both have costs. Prediction ranges help communicate uncertainty honestly.
- **Privacy and security:** air data isn't personal, but real IoT deployments need authenticated MQTT (TLS and credentials), because spoofed readings could trigger false public warnings.

## 4.4 Rubric mapping

| Rubric item | Where it's covered |
|---|---|
| Problem formulation and assumptions | Sections 2.1, 4.1; the next-day target |
| First-principles derivation (WP1) | Metric formulas, lag/rolling-feature derivation, leakage argument, residual-based range |
| Alternatives and trade-offs (WP2) | Model comparison, pooled vs local, edge vs cloud, QoS, section 4.3 |
| Original design with justified recommendation (WP3) | Closed-loop edge/cloud MQTT architecture, fault-injection robustness table, SHAP-backed insights |
| Viva readiness | Section 4.5 |

## 4.5 Viva questions with answer outlines

**Q: Why not shuffle the train/test split?**
Because it's time-ordered. Shuffling lets the model learn from future data to predict the past, which inflates scores. In deployment we only ever know the past.

**Q: How did you avoid data leakage?**
Three ways: (1) the target is *next-day* AQI, because same-day AQI is computed from the pollutants; (2) lags and rolling windows are computed within each city; (3) the split is chronological, and the scaler or imputer (if any) is fit on training data only.

**Q: Why do lag features help?**
Air quality is autocorrelated. Pollutants linger and emission patterns change slowly, so yesterday's AQI is a strong predictor of tomorrow's.

**Q: Why Random Forest over Linear Regression?**
Relationships between pollutants and AQI aren't purely linear, and a forest captures interactions without manual feature design. It's robust to outliers, needs little tuning and gives feature importance. We still kept Linear Regression and persistence as baselines to show the improvement is real.

**Q: Why not deep learning?**
Small dataset (about 2,000 Bengaluru rows, 20,000 pooled). Deep models need more data, are harder to explain and are likely to overfit. Tree models are the better engineering choice here. LSTM is listed as future work.

**Q: Why train on all 26 cities?**
More data lets the model learn general pollution dynamics. `City` as a feature preserves local baselines. We tested this against a Bengaluru-only model rather than assuming it helps.

**Q: What does your feature-importance/SHAP plot tell you?**
Answer with *your* results, but expect `AQI`, `lag1` and the rolling means to dominate (persistence in the air), then PM2.5/PM10, then season. Say what that means: tomorrow's air quality is mostly today's air quality plus the underlying particulate load.

**Q: What would change with real IoT hardware?**
Sensor calibration and drift, noise, missed readings, power and connectivity limits, secure MQTT (TLS and authentication), device management and OTA updates, and timestamp synchronisation. Our fault injector approximates a few of these.

**Q: What is the point of the edge layer if the model is in the cloud?**
It cleans and validates data *before* it reaches the model and reduces traffic. Our robustness table shows the model's error stays much lower with edge repair than without it.

**Q: What does QoS mean and which did you use?**
QoS is MQTT's delivery guarantee: 0 = at most once, 1 = at least once, 2 = exactly once. We use QoS 1 for readings because losing a reading hurts, while the edge node already handles duplicates.

**Q: How does the model handle the COVID-19 period?**
It doesn't handle it well, because it never saw such a drop in training. We report metrics with and without 2020 to show this honestly. A real system would need retraining or drift detection.

**Q: How would you scale this to real-time, many cities?**
One topic per city (`aqi/<city>/...`) with wildcard subscriptions (`aqi/+/raw`), a managed or clustered broker, and periodic model retraining on fresh data.

**Q: Your accuracy is only slightly better than persistence. Isn't that a failure?**
No. It's an honest finding that a lot of next-day AQI is already captured by today's value. The extra gain comes from pollutant levels and seasonality, and the model's real value is in the prediction ranges, the category forecast and the robustness of the pipeline.

## 4.6 PPT outline

1. Title
2. Problem and motivation (health impact, Bengaluru context)
3. Objectives and assumptions
4. Dataset (Kaggle, CPCB, columns, Bengaluru subset, what's missing)
5. System architecture (the diagram in 1.3)
6. IoT design: MQTT topics, edge vs cloud, QoS
7. Fault injection and edge repair
8. ML methodology: target shift, features, chronological/walk-forward validation
9. Results table (persistence vs LR vs RF vs Bengaluru-only)
10. Robustness result (accuracy vs fault rate, with/without repair)
11. Explainability (SHAP) and seasonal/COVID analysis
12. Prediction ranges and health-category accuracy
13. Local live input (aqicn.org) and the sanity check
14. Trade-offs and limitations (technical and non-technical)
15. Conclusion and future work (weather, real hardware, LSTM, more cities)
16. References (Kaggle dataset, CPCB, aqicn.org, scikit-learn, Mosquitto/paho-mqtt, SHAP)

## 4.7 Future work to mention
- Add meteorological features (wind, rainfall, humidity).
- Deploy on real low-cost sensors (e.g. ESP32 with a PM sensor).
- Use LSTM/Transformer models with more data.
- Station-level (not just city-level) prediction.
- Automatic drift detection and model retraining.

---

# QUICK CHECKLIST BEFORE SUBMISSION

- [ ] Target is `AQI_next` (shifted per city), with no same-day leakage
- [ ] All lag/rolling/fill operations are grouped by `City`
- [ ] Split is chronological (no shuffle)
- [ ] Persistence baseline reported
- [ ] Metrics reported on **Bengaluru test rows only**
- [ ] Pooled vs Bengaluru-only table filled in
- [ ] Training and streaming use the *same* feature code
- [ ] Closed-loop MQTT demo works end to end with no faults
- [ ] Fault-injection robustness table filled in
- [ ] COVID with/without analysis done
- [ ] Live aqicn.org reading saved with timestamp, station and source, and the scale difference noted
- [ ] Limitations section written honestly
- [ ] You can explain every viva answer in your own words
