# AQI Prediction with a Fault-Tolerant Simulated IoT Pipeline

Predicts **tomorrow's AQI for Bengaluru** from five years of CPCB daily data, and wraps the model in a
closed-loop MQTT pipeline (virtual sensor, edge node, cloud predictor, dashboard). Faults are injected
into the sensor stream to measure how much the edge layer's repair protects accuracy.

Owner: Saket Marathe (1RV23CS213). Design spec: [iotell.md](iotell.md). Build order: [BUILD_PLAN.md](BUILD_PLAN.md).
Results, findings and limitations (for the report): [report/RESULTS.md](report/RESULTS.md).

## 1. Setup (Windows, PowerShell, from the project folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

* Put the Kaggle file **Air Quality Data in India (2015-2020)** at `data\raw\city_day.csv`.
* No MQTT install is needed: if nothing listens on `localhost:1883`, the demo starts a built-in
  pure-Python broker (`amqtt`). To use **Mosquitto** instead, install it from mosquitto.org and start it
  (default port 1883); the code uses whatever broker is on `localhost:1883`. (Only the built-in broker has been tested.)
* Live reading (optional): get a free token at https://aqicn.org/data-platform/token/ and set it for the session:
  `$env:AQICN_TOKEN = "your_token"`. Never put the token in code or git.

All commands below are run from the project folder with `.\.venv\Scripts\python.exe` (shortened to `python` here).
Writing plain `python` only works after activating the venv (`.\.venv\Scripts\Activate.ps1`); otherwise use the full path.

## 2. Run the project, phase by phase

| Phase | Command | What it does / produces |
|---|---|---|
| 1 Data | `python -m src.data_prep` | Cleans data, builds the next-day target and features per city. Writes `data/processed/*.csv`, prints missing-value report |
| 1 EDA | `python notebooks/make_notebook.py` then `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb` | EDA notebook with plots in `report/assets/eda_*.png` |
| 2 Models | `python -m src.baselines` | Persistence baseline |
| 2 Models | `python -m src.train_model` | LR, RF pooled, RF Bengaluru-only; results table; saves `models/rf_pooled.pkl` |
| 3 Evaluation | `python -m src.evaluate` | Walk-forward CV, horizons 1/3/7, seasons, COVID with/without 2020, 80% range coverage, health-category accuracy |
| 4 Explain | `python -m src.explain` | SHAP summary and one worked high-pollution day |
| 4 Live input | `python -m src.live_input` | One aqicn.org reading saved to `data/live/`. aqicn gives PM2.5 as a US-EPA sub-index, so it is converted back to ug/m3 and compared with the dataset range (needs `AQICN_TOKEN`) |
| 5 Demo | `python -m src.run_demo` | Closed loop end to end, live predictions printed (see section 3) |
| 6 Robustness | `python -m src.robustness_experiment` | The fault-rate x edge-repair table and plots (every test day scored; lost days use a persistence fallback) |
| 6 Severity | `python -m src.severity_experiment` | Where repair works and breaks: spike size x1.2-x8 on AQI and PM2.5, stuck length 3/7/14, detection rates, and the edge's false-flag rate on clean training-period data |
| 6 Filter comparison | `python -m src.filter_comparison` | Our edge vs no spike filter, rolling median, textbook Hampel, a calibrated Hampel filter, and the PM2.5-vs-AQI cross-check alone and added to Hampel (same pipeline, seeds and scoring), on clean data, mixed faults and spike sizes. About 30 minutes; `--add` runs just the two cross-check variants and `--mixed-pm25` the mixed-fault run with PM2.5 spikes |
| 6 Paired test | `python -m src.paired_test` | 20 seeds and a paired test (t-test, Wilcoxon, Holm correction) of our edge against the Hampel variants; resumable, about 30 minutes. `--stats-only` recomputes the statistics from the saved per-seed results |
| 6 Augmented training | `python -m src.augmented_training` | Edge repair vs a model trained on fault-corrupted data (and both together): paired test over 20 seeds, Holm-corrected, plus the accuracy cost on clean data. Resumable, about 40 minutes |
| 6 Generalisation | `python -m src.generalisation --setting Delhi` (also `Hyderabad`, `Sensitivity`, `Fold 2018-07` ...; then `--analyse`) | The edge in other cities and in rolling test years (model and edge recalibrated before each window), and the cross-check-tolerance sensitivity. One setting per process; run several in parallel (8 cores: about 40 minutes) |
| 6 Fault types | `python -m src.fault_types --build-cache`, then `--group 0` to `--group 3` in parallel, then `--analyse` | Every fault type of the sensor-fault taxonomy (spike, stuck, dropout, delay, duplicate, noise, drift, PM10 spikes, and a seven-kind mix) against the edge, Hampel + cross-check and the augmented model; paired tests |
| 6 Stuck + drift | `python -m src.calibrate_faults`, then `python -m src.stuck_drift --group 0` to `--group 3` in parallel, then `--analyse` | Opt-in edge extension: frozen-reading detection with a mean-reverting stand-in, and an AQI check against the AQI rebuilt from the pollutants (CPCB formula); paired tests against the default edge |
| 6 Stuck + drift elsewhere | `python -m src.stuck_drift_generalise --setting Delhi` (also `Hyderabad`, `"Fold 2018-07"`, `"Fold 2019-01"`, `"Fold 2019-07"`, `"Fold 2020-01"`; then `--analyse`) | The extension in other cities and rolling windows, settings recalibrated per setting, with a pooled paired test |
| 6 Edge tuning | `python -m src.tune_edge --z 2.5` (and `3.0`, `4.0`; then `--analyse`) | Chooses the z limit and sigma floor on a validation slice inside the training period, with a fixed decision rule |
| 6 Thresholds | `python -m src.calibrate_edge` | Picks each field's spike ratio and the PM2.5-vs-AQI cross-check tolerance (calibrated on 2018-2019 of the training period) from clean data (false-flag budget 1%) and checks they match `edge_node.py` |
| Optional | `python -m src.qos_experiment` | QoS 0 vs 1 under simulated packet loss (a model of the retry behaviour, not a network measurement) |
| Optional | `python -m src.train_dl` | LSTM and MLP compared with the Random Forest (needs `torch`) |

Every number and plot goes to `report/assets/` (CSVs next to the PNGs). Experiments are seeded, so they reproduce.

## 3. The closed-loop demo

```powershell
python -m src.run_demo                                   # 20 readings from 2020-05-15, 0.5 s apart
python -m src.run_demo --days 40 --interval 1 --start 2020-05-15
python -m src.run_demo --no-repair                       # naive edge node, for comparison
```

It starts the broker (if needed), the edge node and the cloud predictor, then replays Bengaluru readings
and prints each prediction. The first 6 readings give no prediction (the edge needs 7 days of history).
A typical line: `reading 2020-05-21  AQI today 70 -> tomorrow 68.8 (80% range 53-89, Satisfactory)`.
The sensor also announces `online` at the start and `offline` at the end (and via MQTT Last Will if it dies).

**Run the pieces yourself, one terminal each** (this is also the debugging order):

```powershell
python -m src.local_broker                               # 1. broker (skip if Mosquitto is running)
python -m src.edge_node                                  # 2. edge node   (--no-repair for the naive one)
python -m src.cloud_predictor                            # 3. cloud predictor
python -m src.mqtt_publisher --start 2020-05-15 --days 30 --interval 1.0   # 4. virtual sensor
```

**Dashboard** (Streamlit): run the demo with many readings, then in a second terminal open the page:

```powershell
python -m src.run_demo --days 200 --interval 1
python -m streamlit run src/dashboard.py
```

**Topics** (QoS 1): `aqi/bengaluru/raw` (sensor to edge), `.../features` (edge to cloud), `.../prediction`
(cloud to dashboard), `.../status` (online/offline, with Last Will).

**Hosted broker / "real cloud":** the cloud role is just a process that talks only through the broker. Point
everything at a hosted broker (e.g. HiveMQ or EMQX Cloud) with environment variables, no code changes:
`MQTT_HOST`, `MQTT_PORT`, `MQTT_TLS=1`, `MQTT_USER`, `MQTT_PASS`.

## 4. Tests

```powershell
python -m pytest            # 81 tests, about 1-2 minutes
```

Covers: no leakage in the target and features; streaming features equal training features; each repair
rule (spike, invalid, duplicate, out-of-order, stuck); each fault type; a real broker run matching the
in-process run, plus the Last Will; the QoS loss model; the dashboard page. The broker tests start their own
throw-away broker and skip themselves if `amqtt` is not installed.

## 5. How leakage is avoided

* The target is **`AQI_next`**, AQI shifted by -1 *within each city* (same-day AQI is computed from the pollutants, so using it would be cheating).
* Every shift, rolling window and forward-fill is `groupby("City")`, so one city never bleeds into the next.
* The split is **chronological by date** (latest 20% of dates is the test set), never shuffled. Imputers and scalers sit inside pipelines fit on training rows only.
* All metrics are on **Bengaluru test rows only**, even though the main model trains on all 26 cities.
* **One feature function** (`src/features.py`) is used by both training and the streaming edge node. A test proves they agree exactly.

## 6. Layout

```
data/raw/city_day.csv   data/processed/   data/live/        inputs, processed tables, aqicn snapshots
src/   features.py data_prep.py baselines.py train_model.py evaluate.py explain.py live_input.py
       edge_node.py cloud_predictor.py mqtt_publisher.py fault_injector.py robustness_experiment.py
       qos_experiment.py train_dl.py dashboard.py dashboard_data.py run_demo.py
       local_broker.py mqtt_util.py config.py
tests/   models/ (rf_pooled.pkl)   notebooks/   report/ (RESULTS.md, LITERATURE.md, assets/)
```
