# Code review: AQI prediction with a fault-tolerant simulated IoT pipeline

Reviewed 2026-11-25 against `iotell.md` (spec) and `BUILD_PLAN.md` (plan). The review itself changed no code. Every number below was produced in this review session unless marked "(saved CSV)", which means it was read from `report/assets/` and not re-run today. Scratch scripts used for the extra checks live outside the repo.

## Status after fixes (updated 2026-11-25)

The review below is kept as originally written. Fixes were applied afterwards, at the owner's request:

| Item | Status |
|---|---|
| B-1 live PM2.5 unit | **fixed** (about 50.1 µg/m³, not 137) |
| I-1 calendar-correct target | **fixed** |
| I-2 purge at the train/test boundary | **fixed** |
| I-3 score every test day | **fixed** (persistence fallback for missing days) |
| I-4 fault severity | **measured** (`src/severity_experiment.py`), then the pollutant threshold was **calibrated** (2026-11-28, `src/calibrate_edge.py`). A PM2.5-vs-AQI cross-check was then added. PM2.5 spikes ×5–8 are now caught 97% of the time (was 23%), ×3–5 84% (was 3%), ×2–3 42% (was 0%); below ×1.5 they remain mostly undetectable. AQI spikes below ×3 are still mostly missed |
| I-5 thresholds vs test period | **documented** (false flags on clean training-period data: 0.67% AQI, 0.33% pollutants) |
| I-6 edge differs from spec | **documented** in RESULTS.md section 4 |
| I-7 QoS is a model | **documented**; dead timeout fixed |
| I-8 weak forecasting result | **stated up front** in RESULTS.md |
| N-1 to N-9 | **fixed**; N-7 (git) done 2026-12-01 |

Tests: 44 pass (was 34). Current numbers are in section 7b. **Still open:**
- (done 2026-11-28: the pollutant spike threshold, set from training-period data only);
- (done 2026-11-29: the comparison against standard filters, see section 4c);
- (done 2026-11-29: model-side robustness, fault-augmented training; see section 4d);
- (done 2026-12-01: N-7, the git repository; local only, nothing pushed, the model file and `.venv` are not tracked).

## Summary (as originally found)

The core ML work is sound:
- The target is a true per-city next-row shift.
- Every shift, rolling window and forward-fill is grouped by City.
- The split is chronological with imputers and scalers fit on train only.
- Metrics are on Bengaluru test rows only.
- Training and streaming call the same feature function, and a test proves they match exactly.

All 34 tests pass, and the training numbers reproduce exactly.

**The one outright error** is in the live-input check. aqicn's `iaqi.pm25.v` is a US-EPA AQI sub-index, not µg/m³, so the reported "137 µg/m³, above the dataset 95th percentile" is wrong. It is roughly 50 µg/m³, which is unremarkable.

**For the paper, the biggest weakness** is the robustness result. It is real and reproducible, but it rests on large ×3–8 AQI spikes. At ×1.5–2.5 the edge catches about 1 spike in 40 and gives almost no benefit. Stuck sensors are never repaired. The RMSE metric also ignores missing days.

**The single most important fix before a paper** is a fault-severity sweep against standard filter baselines (see "Paper readiness").

## 1. Repo map vs BUILD_PLAN.md section 2

| File | Status |
|---|---|
| `data/raw/city_day.csv`, `data/processed/{all_cities_features,bengaluru_features}.csv` | present |
| `src/features.py` | present, complete |
| `src/data_prep.py` | present, complete |
| `src/baselines.py` | present, complete |
| `src/train_model.py` | present. Walk-forward CV lives in `evaluate.py`, not here (the plan lists it under `train_model.py`). This is a cosmetic deviation. |
| `src/evaluate.py` | present, complete |
| `src/explain.py` | present, complete |
| `src/fault_injector.py` | present, complete |
| `src/mqtt_publisher.py` | present, complete |
| `src/edge_node.py` | present. Linear interpolation is not implemented (it always holds the last value). Missing calendar days are not filled. See I-6. |
| `src/cloud_predictor.py` | present, complete |
| `src/robustness_experiment.py` | present, complete |
| `src/live_input.py` | present. Had a unit bug (B-1), now fixed |
| `src/dashboard.py` | present (optional). It showed the same mislabelled PM2.5, now fixed |
| `src/severity_experiment.py` | added after the review (I-4) |
| `models/rf_pooled.pkl` | present (270 MB, see N-1) |
| `notebooks/exploration.ipynb` | present, executed |
| `report/assets/` | 15 PNGs plus 10 CSVs |
| `requirements.txt`, `README.md` | present |
| Extras not in the plan | `config.py`, `mqtt_util.py`, `local_broker.py`, `run_demo.py`, `qos_experiment.py`, `train_dl.py`, `dashboard_data.py`, 6 test files, `pytest.ini`, `report/RESULTS.md` |
| Missing | none. XGBoost (optional) was not done. |

## 2. Blocking issues

**B-1. The live PM2.5 value is an AQI sub-index, not a concentration (FIXED 2026-11-25)**

> Fix applied:
> - `src/live_input.py` now has `us_aqi_to_pm25()` and `describe()`, and stores `pm25_us_aqi` (the sub-index) and `pm25_ugm3_est` (about 50.1 µg/m³) instead of `pm25_ugm3`.
> - The saved reading's derived fields were rebuilt from its untouched `raw_response`.
> - The dashboard label and warning now use the estimate.
> - RESULTS.md section 2 and its limitations were corrected.
> - `tests/test_live_input.py` adds 3 tests.
>
> The original finding follows.

The problem is in these places:
- `src/live_input.py:33` reads `pm25 = data["iaqi"]["pm25"]["v"]`.
- `src/live_input.py:39` then stores it as `"pm25_ugm3"`.
- `src/live_input.py:62` prints it as "ug/m3".
- `src/live_input.py:71-72` compares it with the dataset's µg/m³ range.

**Why this is wrong:** aqicn's `iaqi` values are per-pollutant US-EPA AQI values, not raw concentrations. The saved reading proves it: `aqi = 137`, `dominentpol = "pm25"` and `iaqi.pm25 = 137` (see `data/live/aqicn_bengaluru_20261121T112746Z.json`). The headline AQI is by definition the maximum sub-index, so PM2.5's sub-index equals it.

**Why it matters:** this is exactly the scale gotcha that `iotell.md` section 2.1 warns about, and the checklist item "scale difference noted" depends on it. Three places carry the wrong claim:
- `report/RESULTS.md:51` says "PM2.5 137 ug/m3 … above the 95th percentile".
- `src/dashboard.py:37` labels the metric "Live PM2.5 (ug/m3)".
- `src/dashboard.py:42-43` warns that the reading is above the 95th percentile.

A panel member who knows aqicn will catch this.

**How to fix it:** convert the sub-index back to a concentration with the US-EPA PM2.5 breakpoints (AQI 101–150 maps to 35.5–55.4 µg/m³). The formula is `C = C_lo + (AQI − I_lo)·(C_hi − C_lo)/(I_hi − I_lo)`. For 137 this gives about 50 µg/m³, which falls between the dataset median (30.9) and the 95th percentile (71.0). Rename the field to `pm25_us_aqi`, add `pm25_ugm3_est`, and fix RESULTS.md and the dashboard text. Explaining this conversion in the viva is itself a strong answer.

No other blocking issues were found. There is no target leakage, no shuffle, no cross-city bleed and no train/test contamination beyond the one-day boundary in I-2.

## 3. Correctness checks, in the requested priority order

1. **Target leakage: OK.**
   - `src/features.py:25` sets `AQI_next = groupby("City")["AQI"].shift(-horizon)`.
   - An independent check confirmed the processed `AQI_next` equals the next row's AQI for all 24,668 rows.
   - No feature column is derived from the target.
   - `AQI_Bucket` is dropped (`src/config.py:17-21`).
   - Same-day AQI and pollutants are inputs, which is allowed because the target is the next day.
   - One caveat, the "next row vs next day" issue, is covered in I-1.
2. **Per-city grouping: OK.**
   - `features.py:33-38` groups lags and rolls by City.
   - `data_prep.py:31` groups the forward-fill by City.
   - `features.py:25` groups the target by City.
   - The first processed row of every city is at or after its 7th clean row, so there is no bleed. This is also covered by `tests/test_features.py:33-39`.
3. **Chronological split: OK.**
   - `train_model.py:36-41` splits by date at 2019-05-27.
   - A grep found no `shuffle`, `train_test_split`, `KFold` or `.sample(` anywhere in `src/`.
   - Imputer and scaler sit inside pipelines (`train_model.py:44-52`) fit on train only.
   - The DL script computes its medians, means and standard deviations on train-fit rows only (`train_dl.py:112-116, 134-136`).
   - Minor point: there is no purge at the main cutoff (I-2).
4. **Evaluation scope: OK.** Every headline metric filters `City == "Bengaluru"` on test rows (`train_model.py:80`, `evaluate.py:103`, `robustness_experiment.py:38`).
5. **Shared feature code: OK.** Both `data_prep.py:8` and `edge_node.py:26` import `features.add_features`, with no duplicated logic. `tests/test_edge.py:38-49` asserts that streamed features equal training features for every Bengaluru day and every column (it passes).
6. **Persistence baseline: OK.** It is reported. RF pooled beats it with RMSE 10.10 vs 11.43 and MAE 7.36 vs 8.02. That is a 12% RMSE gain and modest; see I-8.
7. **MQTT loop: OK on amqtt.**
   - Topics are `aqi/<city>/{raw,features,prediction,status}` (`config.py:36-38`).
   - Everything uses QoS 1 (`config.py:33`).
   - The Last Will "offline" is retained on the status topic (`mqtt_util.py:18-19`, `mqtt_publisher.py:42`).
   - `tests/test_pipeline_mqtt.py` passed. It runs a real broker and gets predictions identical to the in-process run, and an abrupt socket close triggers the Last Will.
   - Your `run_demo` run on 2026-11-22 printed 14 predictions plus online and offline.
   - Mosquitto was never tested.
8. **Fault injection: implemented, with caveats.**
   - All five faults are present (`fault_injector.py:47-59`), seeded through `random.Random(seed)` (line 31), with rate as a parameter.
   - Edge handling per fault:
     - Duplicates: dropped.
     - Out-of-order: reordered by date.
     - Spikes: detected and held at the last value.
     - Invalid values: held.
     - Stuck: only flagged (`edge_node.py:103-104`).
     - Dropout: cannot be repaired, and the day gets no prediction.
   - Spikes corrupt AQI only (`fault_injector.py:53-54`), never the pollutant fields the model also uses.
9. **Robustness experiment: real numbers, fair pairing.**
   - Both modes use the same seeds, the same injected faults, the same test period and the same saved model.
   - The 0% row equals the offline RMSE of 10.10, which proves the streaming path is equivalent.
   - Re-running the sweep in this session reproduced the saved table exactly.
   - Scoring OFF and ON on the identical set of days gives the same conclusion (at 20% faults: OFF 19.7–23.6 vs ON 11.2–11.6 over 3 seeds).
   - Weaknesses are covered in I-3 and I-4.
10. **Extras: all present.**
    - Walk-forward CV, horizons, seasons, COVID with and without 2020, the 80% range plus coverage, CPCB category accuracy with a confusion matrix, and SHAP with a worked day are all in place.
    - The aqicn token is read from the `AQICN_TOKEN` environment variable (`live_input.py:52`). It is not hard-coded and not saved in the JSON.
    - The PM2.5 comparison is broken (B-1).

## 4. Important issues

> **I-1 to I-3 fixed 2026-11-25.**
> - `features.add_target` now labels only rows whose next reading is exactly `horizon` days later.
> - `train_model.purge_before` / `split_by_date` purge training rows whose answer is in the test period. The same purge is applied at the validation boundaries in `train_model.residual_quantiles` and `train_dl`.
> - `robustness_experiment.score_all_days` scores all 401 test days with a persistence fallback for missing ones, and `qos_experiment` uses the same scorer.
> - Data, model and all experiments were re-run, and `report/RESULTS.md` was updated.
> - New tests: the calendar target, the horizon target, the purge, and 3 scorer tests. 42 tests pass.
>
> New headline numbers:
> - Data: 24,198 pooled rows and 1,895 Bengaluru rows (still 401 test rows).
> - Model RMSE: RF pooled 10.10, RF Bengaluru-only 9.73, persistence 11.43. The LSTM is not stable: 3-seed means of 9.67, 9.63 and 10.05 in three runs (torch is not deterministic), so it is about equal to the Random Forest, not better.
> - Robustness, OFF vs ON: 15.05 vs 11.32 at 5%, 22.37 vs 11.18 at 10%, 28.41 vs 11.79 at 20%.
> - QoS 0 now degrades with loss: 11.42 RMSE at 20% loss, against 10.10 for QoS 1.
>
> The sections below describe the issues as originally found, and the "Actual results" section shows the pre-fix numbers.

**I-1. The "next-day" target is really the next row, and the gap can be up to 341 days in pooled training data**
- Where: `features.py:25` and `:34-38`, after `data_prep.py:24` drops rows with missing AQI.
- In the pooled training data:
  - 470 rows (1.9%) have their "tomorrow" 2 to 341 days later.
  - 471 rows have a `lag1` that is more than one day back.
- For Bengaluru:
  - 8 rows are affected, with a maximum gap of 8 days.
  - The test period has 0 such rows, so the headline metrics are unaffected.
- `evaluate.horizons` "3 and 7 days" are likewise 3 and 7 rows, not days.
- Why it matters: a viva or paper reviewer will ask whether the target is really the next day. Today the answer is "almost, and not for 1.9% of training labels".
- Fix: keep only rows where `next_date − date == horizon` (one line using `groupby("City")["Date"].shift(-h)`). Also keep the row-based lags (already defended in RESULTS.md) or reindex each city to a daily calendar.

**I-2. No purge at the main train/test boundary**
- Where: `train_model.py:41`.
- 19 training rows (1 for Bengaluru) have a target date inside the test period.
- `evaluate.py:29-32` already purges for walk-forward and horizons, so the code is inconsistent with itself.
- The effect is negligible, but fix it so the leakage answer is airtight. Use the same `train_before(df, cutoff, 1)` in `split_by_date`.

**I-3. The robustness and QoS metrics ignore missing days**
- Where: `robustness_experiment.py:53-55` and `qos_experiment.py:93-98`.
- RMSE is computed only over days that received a prediction, so losing data can look free or even helpful:
  - Dropout scores 10.14 against a clean 10.10.
  - QoS 0 at 10% loss scores RMSE 9.997, lower than no loss (saved CSV).
- A reviewer will spot this immediately.
- Fix: score every test day, and for missing days use a fallback forecast such as the last known AQI (persistence). Alternatively, report a single "error at fixed availability" number, keeping availability as its own column.

> **I-4 to I-8 addressed 2026-11-25.**
> - **I-4:** `FaultInjector` takes `spike_range`, `spike_fields` and `stuck_len` and logs every fault. With default settings its output is unchanged, so the main table is identical. The new `src/severity_experiment.py` sweeps AQI and PM2.5 spikes from x1.2 to x8 and stuck lengths of 3, 7 and 14, and reports detection rates. It confirms the limits and finds a new one: PM2.5 spikes are almost never caught (0–23%) and push RMSE up to about 32. This is now reported in RESULTS.md section 3. The detector itself was **not** changed: tightening the pollutant threshold is the next step, and it must be set on training-period data.
> - **I-5:** thresholds are documented as set on clean training-period data. False flags there are 0.67% of AQI readings and 0.33% of pollutant values; the held-out test period has 0%. See `edge_node.py` and `report/assets/edge_calibration.csv`.
> - **I-6:** the differences from the spec, with reasons, are in RESULTS.md section 4.
> - **I-7:** the QoS docstring states it is a model of retry behaviour, not a network measurement, and the 10 s limit in the wait loop is fixed.
> - **I-8:** RESULTS.md opens by saying what is and is not claimed.

**I-4. The spike benefit depends on large, easy spikes; mild faults and stuck sensors are untouched**
Measured in this review (10% rate, spike faults only, 5 seeds):

| Spike size | OFF | OFF + clip AQI to 0–500 | ON without spike detector (range check only) | ON full |
|---|---|---|---|---|
| ×3–8 (current) | 36.30 | 34.58 | n/a | 10.78 |
| ×1.5–2.5 | 13.94 | 13.94 | 13.94 | 13.62 (1 spike detected) |

With mixed faults at 10%, the comparison is:
- OFF: 18.79
- OFF + clip: 18.43
- ON range check only: 16.03
- ON full: 11.04

So the benefit is genuinely the spike detector (good: it is not a trivial range-check artefact). However, it only works when spikes are 3x or more. For ×3–8 spikes at 10%, 18 detections came from the 0–500 validity check and 20 from the spike rule.

Stuck sensors stay at 12.31 RMSE with or without repair. Pollutant fields are never faulted, even though PM2.5 is the 2nd SHAP feature.

Fix: run a fault-severity sweep (see "Paper readiness") and add pollutant-field faults.

**I-5. Edge thresholds were set while watching data that includes the test period**
- Where: `edge_node.py:30-43`.
- The constants were adjusted until clean-data false flags were low. `tests/test_edge.py:52-78` streams the whole Bengaluru series, test period included.
- Measured false flags on clean data:
  - Train period: 3.3% of messages carry a spike flag, mostly pollutant fields.
  - Test period: 0%.
- That clean-test behaviour flatters the ON column slightly.
- Fix for a paper: state that thresholds are frozen using train-period data only, and show the train-period false-positive rate.

**I-6. Edge steps differ from the spec**
- `iotell.md` section 2.5 says "z-score > 3 vs recent mean" and "last valid value / linear interpolation".
- The code uses:
  - Median/MAD z plus a ratio test (justified in comments, and better).
  - Last-value hold only, with no interpolation.
  - No filling of missing calendar days.
- This is fine, but it must be stated as a design change in the report, or the examiner will ask.

**I-7. The QoS experiment is a closed-form result run through a broker**
- Where: `qos_experiment.py:40-53`.
- Loss is decided by a random number generator on the sender, and the broker itself never drops anything. The outcome (QoS 1 loss ≈ loss^4) is fully determined by the loss model, and the broker adds nothing.
- Present it as a "simulation of retry behaviour", not a network measurement, or use a real lossy link (for example `tc netem` in WSL or Linux).
- Dead condition at line 80: the `< 10` overall timeout can never trigger because `stable_since` keeps resetting. A stream that keeps arriving would never time out.

**I-8. The forecasting result is weak; say so up front**
- RF pooled beats persistence by 12% RMSE.
- RF pooled vs Bengaluru-only is a tie: pooled wins on MAE 7.36 vs 7.44, Bengaluru-only wins on RMSE 9.89 vs 10.10.
- RF is worse than persistence in the 2017 walk-forward folds (saved CSV).
- R² at 7 rows ahead is −0.01.
- Coverage is 92% against an 80% target.
- Category accuracy is uninformative: there are no Poor-or-worse test days, and 338 of 401 days are Satisfactory.
- RESULTS.md already states all of this honestly. Keep it that way, and do not sell the ML as the contribution.

## 4b. PM2.5 detection improved (2026-11-28 / 29)

Two changes, both set from clean Bengaluru **training-period** data by a 1% false-flag rule, via `src/calibrate_edge.py`:
1. Per-field spike ratios (PM2.5 went from 8 to 5; AQI stays 3.0), calibrated on the whole training period.
2. A PM2.5-vs-AQI cross-check in `edge_node.py`. AQI is the highest pollutant sub-index, so the PM2.5 sub-index cannot exceed it. If it does by more than **50** points, PM2.5 is called a "mismatch" and replaced by the last good value. The tolerance is calibrated on **2018-01-01 to 2019-05-26** only.

PM2.5 spikes (RMSE OFF → ON, share detected):

| Spike size | Original (ratio 8) | Ratios only | + cross-check, tol 150 (all training years) | + cross-check, tol 50 (2018–2019, **adopted**) |
|---|---|---|---|---|
| ×1.2–1.5 | 11.51 → 11.51 (0%) | 11.51 → 11.51 (0%) | 11.51 → 11.51 (0%) | 11.51 → 10.71 (6%) |
| ×1.5–2 | 14.15 → 14.15 (0%) | 14.15 → 13.85 (0%) | 14.15 → 13.18 (3%) | 14.15 → 11.10 (20%) |
| ×2–3 | 21.19 → 21.19 (0%) | 21.19 → 19.43 (3%) | 21.19 → 14.58 (22%) | 21.19 → 11.36 (42%) |
| ×3–5 | 29.19 → 26.56 (3%) | 29.19 → 22.96 (22%) | 29.19 → 14.75 (51%) | 29.19 → 10.63 (84%) |
| ×5–8 | 31.80 → 24.78 (23%) | 31.80 → 16.47 (68%) | 31.80 → 10.78 (92%) | 31.80 → 10.38 (97%) |

No-fault RMSE is still 10.10, the main robustness table is unchanged (10.10 / 11.32 / 11.18 / 11.79), and AQI results did not change.

**Honest caveats**
- **The 2018–2019 window is a judgement call.** In 2015–2017 the source data is internally inconsistent (PM2.5 of 100–240 next to an AQI of 60–80), so fitting on all years gave a tolerance of 150, which is too loose. I chose the window after seeing that. It uses training data only and the test period was not used to choose it, but it is not a blind result.
- **Knife edge:** with the grid unchanged, a tolerance of 30 flags 5 of 498 window readings (1.004%) and just misses the 1% budget, so 50 (0.8%) is chosen. 498 readings is a small sample for a 1% budget.
- **Over-flagging on bad data:** clean-data flags are 12% of readings in 2015–2017, 1.8% in 2018–2019 and 0% in the test period (6.8% over the whole series; the test limit is below 8%). The edge is calibrated for recent-quality data.
- The check assumes the AQI is CPCB's. The aqicn live feed would need US-EPA breakpoints.

Tests: 47 pass (3 new: sub-index breakpoints, a spike only the cross-check catches, a consistent high reading left alone). One test limit was relaxed (clean readings flagged under 8%, was 4%) because of the per-field budget.

## 4c. Comparison with standard filters (2026-11-29)

`src/filter_comparison.py` runs six methods through the same pipeline, fault injector, seeds, model and scoring (full tables in RESULTS.md section 3 and `report/assets/filter_*.csv`; plot `filter_comparison.png`). They share duplicate removal, reordering and invalid-value handling, so only the spike filter differs. The Hampel threshold is also tested with a per-field value calibrated by the same 1% false-flag rule on training data.

RMSE under mixed faults (all types, 5 seeds):

| Method | 10% faults | 20% faults |
|---|---|---|
| No spike filter | 16.48 | 22.72 |
| Rolling median | 15.07 | 15.22 |
| Hampel (t=3) | 13.12 | 13.76 |
| Hampel (calibrated) | 11.85 | 13.26 |
| **Edge (ours)** | **11.18** | **11.79** |

What it means for the paper:
- **The edge is best on mixed faults, and with 20 seeds the lead is statistically clear** (see the paired test below). With the original 5 seeds it looked small (0.7 at 10%, 1.5 at 20% over a calibrated Hampel), which was too few seeds to tell.
- **For AQI alone, a calibrated Hampel filter is competitive:** better at x2-3 (14.22 vs 15.31), worse at x3-8. The textbook Hampel (t=3) changes 15% of good readings and costs 1.9 RMSE with no faults; the rolling median costs 4.3.
- **The real difference is on PM2.5:** a Hampel filter cannot catch PM2.5 spikes within the false-flag budget (28.07 vs 29.19 unfiltered at x3-5), while the PM2.5-vs-AQI cross-check takes it to 10.63. The contribution is the domain cross-check, not the outlier statistic.
- **This answers the "straw-man baseline" criticism:** repair OFF scored 22.37 at 10%; no spike filter (with the plumbing) scores 16.48; the spike filter brings it to 11.18.
- **Follow-up, run 2026-11-29: is the cross-check the whole story? Yes, for PM2.5.** "Cross-check only" (no spike filter) gives the same PM2.5 results as our full edge (10.4 to 11.4 RMSE at all sizes, no-fault 10.10), and a calibrated Hampel filter plus the cross-check gets 10.7 to 11.2. It changes only 0.29% of clean pollutant values (0% in the test period). So the cross-check is detector-agnostic and is the real contribution; our own spike rule is worth something only on AQI (better than calibrated Hampel at ×3 and above, worse at ×2–3).
- **The first mixed-fault table only spiked AQI, so it never exercised the cross-check. A second run, 2026-11-29 (`--mixed-pm25`; all five fault types, ×3–8 spikes hitting AQI or PM2.5 at random, 5 seeds), fixes that:**

| Method | 10% faults | 20% faults |
|---|---|---|
| Repair OFF (naive) | 17.41 | 21.66 |
| No spike filter | 15.88 | 19.78 |
| Hampel (calibrated) | 13.93 | 14.25 |
| Hampel (calibrated) + cross-check | 12.28 | 12.52 |
| **Edge (ours)** | **10.80** | **12.38** |

  The cross-check helps every filter (Hampel −1.7, our ratio rule −0.6 to −1.6, no filter −2.0 to −3.0). The edge is best, but its lead over Hampel + cross-check is about one standard deviation at 10% (10.80 ± 0.47 vs 12.28 ± 1.78) and a tie at 20% (12.38 vs 12.52). **5 seeds were too few: see the paired test below, which supersedes the "tie" reading.** Full table in RESULTS.md section 3 and `report/assets/filter_mixed_pm25.csv`.
- **Caveats:** the edge has more hand-set parts than Hampel (z limit, sigma floors, partly set looking at data that included the test period, see I-5); the cross-check assumes CPCB AQI and its tolerance came from a judgement-call window (4b); faults are synthetic; 5 seeds; no paired test.

- **Paired test, 20 seeds (2026-11-29, `python -m src.paired_test`).** Same-seed RMSE differences, 12 planned comparisons, Holm-corrected. **The edge beats every rival in all 12** (all Holm p < 0.004), including a calibrated Hampel + cross-check: −1.02 [−1.55, −0.50] at 10% faults and −1.41 [−2.13, −0.69] at 20%. The cross-check itself helps the edge by −0.61 (10%) and −1.18 (20%). **This corrects the 5-seed "tie at 20%"**: seeds 1 to 5 were kind to Hampel + cross-check (12.52 vs 13.09 over 20 seeds), so 5 seeds were too few to rank the methods. The 5-seed numbers are reproduced exactly by seeds 1 to 5.
- **Limits of the paired test:** only the injected faults vary between seeds. The model, city and test period are fixed, so nothing is shown about other cities or years. The fault model is synthetic, effect sizes are 1 to 3 RMSE points on a no-fault 10.10, and the edge has more hand-set parts than Hampel, so some of its advantage may be tuning effort and not method. Per-seed data: `report/assets/paired_seed_rmse.csv`; statistics: `paired_tests.csv`.

Tests: 60 pass (8 in `tests/test_filters.py`, 5 in `tests/test_paired.py`).

## 4d. Edge repair vs a model trained on faulty data (2026-11-29)

`src/augmented_training.py`. The Random Forest is trained on the clean rows plus corrupted copies of the training period (10% and 20% faults, seeds 1001+, features rebuilt with the same code, the TRUE next-day AQI as the answer), in two variants (spikes on AQI only, or on AQI or PM2.5), and each model is tested with repair OFF and with the edge ON over 20 seeds with paired tests (16 comparisons, Holm-corrected). Full tables: RESULTS.md section 3 and `report/assets/augmented_*.csv`.

RMSE, scenario B (spikes on AQI or PM2.5), 20 seeds:

| Model | Pipeline | 10% faults | 20% faults |
|---|---|---|---|
| Clean-trained | Repair OFF | 17.15 | 21.97 |
| Clean-trained | **Edge ON** | **10.77** | **11.69** |
| Augmented (matched) | Repair OFF | 11.46 | 13.09 |
| Augmented (matched) | Edge ON | 11.12 | 11.92 |
| Augmented (AQI only, mismatched) | Repair OFF | 14.62 | 17.80 |

- **Augmentation works:** −5.7 to −9.7 RMSE points without an edge, better in 20/20 seeds.
- **But it does not replace the edge.** Augmented-without-edge is worse than the edge by 0.7 (10%) and 1.4 (20%) when matched (edge better in 19/20 seeds), and by 3.9 and 6.1 when the fault model is mismatched (0/20 seeds).
- **Both together is no better than the edge alone:** −0.20 to +0.10 (not significant) for the AQI-only model, +0.23 to +0.35 (significantly worse) for the matched one, because augmentation costs accuracy on clean data (RMSE 10.10 → 10.25 and 10.56).
- **Answer to "why repair at the edge?":** the edge is better on faults, does not need the fault model in advance, and costs nothing on good data; a model trained on faulty data is a cheap fallback and second line of defence.
- **Caveats:** this is the best case for augmentation (it sees the same fault kinds, sizes and rates as the test); one model family and one recipe; the table mixes fault types (stuck sensors, which the edge cannot repair, may favour the augmented model; not shown); only injected faults vary between seeds. For scenario A the t-test is underpowered because augmented-without-edge is very spread out (std 4.6 and 9.0); the Wilcoxon test agrees with the direction.

Tests: 65 pass (5 new in `tests/test_augmented.py`: corrupted inputs always get the true answer, no purge leak, PM2.5 spikes only when allowed).

## 4e. The remaining pieces (2026-11-29)

Added after the verdict in section 8 listed what was missing. Full tables and caveats: RESULTS.md section 3 and 5b.

| Piece | Result |
|---|---|
| Literature check | **Superseded by `report/LITERATURE.md` (2026-12-01; two papers read in full, two in large part; targeted, not systematic).** First pass: four searches (snippets only): the fault taxonomy (Ni et al. 2009) and Hampel-as-standard-cleaning were confirmed; cross-sensor checks across networks exist; the within-index rule was **not found, which does not show it is new**. A proper review is still needed. |
| Gaussian noise, drift, PM10 faults | Added to the injector (opt-in, defaults unchanged). The edge catches PM10 spikes (10.64 vs 13.57 naive) with no PM10 cross-check. Noise barely matters. **Gradual drift on AQI is not repaired by anything.** |
| Per fault type | The edge's large benefit is **only on spikes**. Stuck sensors and AQI drift are unfixed by all five setups; under a mix of all seven kinds the edge (14.25 at 10%), Hampel + cross-check (14.69) and the augmented model (14.53) are statistically indistinguishable. |
| Second cities | Hyderabad: the edge wins by wide margins, and Bengaluru settings transfer unchanged (recalibrating did not help). **Delhi: the edge costs about 2 RMSE on clean data and is not significantly better than doing nothing at 10% faults**; Hampel is worse than nothing there. |
| Rolling test years | Four windows, model and edge retrained/recalibrated before each: the edge is best in all four; pooled over windows it beats Hampel + cross-check by 0.68 (10%) and 1.86 (20%), p 0.017 / 0.039 (pooled comparison added after seeing per-window results; single windows are underpowered with 10 seeds). The Random Forest beats persistence in every window by 7 to 16%. |
| Cross-check tolerance sensitivity | The portable window rule gives 30, the adopted value is 50 (a knife edge: 5 of 500 vs 5 of 498 readings). 30 is better by 0.24 RMSE on the test period. Kept 50 (switching now would be test-informed); effect is 4 to 6 times smaller than the edge's lead over Hampel + cross-check. |
| Hand-set edge parameters (I-5) | Re-chosen on a validation slice inside the training period with a pre-fixed decision rule: the current values (z 3, floor 0.25) are on a flat plateau (six of nine settings tie to 0.001), so they **stay**. The I-5 criticism is answered: the values are not critical. |

**What this changes in the story.** The headline "edge repair protects the forecast" is true for **spike faults** and weaker than it looked for realistic fault mixes. The results point at a real open problem: stuck sensors and drift account for most of the error left after repair, and nothing tested fixes them.

**Not done, and cannot be done here:** real faulty sensor data (all faults are synthetic), a measured lossy network (the QoS experiment is a model), a hardware deployment.

Tests: all pass (see the README for the count).

## 4f. Stuck sensors and drift (2026-12-01)

The open problem named in section 4e. Full tables, rules and caveats: RESULTS.md section 3 ("Stuck sensors and drift: an extended edge").

| Piece | Result |
|---|---|
| What was added | Two opt-in edge options (`stuck_fix`, `recon_check`); the default edge and every earlier table are unchanged (reproduced to within 0.0004). New modules: `src/cpcb.py` (all seven CPCB sub-index tables), `src/calibrate_faults.py`, `src/stuck_drift.py`; 9 new tests. |
| Settings | From clean training data only (2018-01-01 to the cutoff) before any fault run: AQI offset 7.9, tolerance 50 (0.59% false flags; the portable window rule agrees); stuck weights 0.59 / 0.34 / 0.24 / 0.19 / 0.14 by lead. |
| AQI drift | **Helped clearly:** 17.10 to 13.28 (-3.81 [-4.23, -3.40], 10 of 10 seeds). Still above clean 10.10: only 22% of drifting readings flagged. |
| Stuck sensors | **Weak gain:** frozen-reading detection 64% to 95%, but RMSE 11.98 to 11.23 (3 readings; Wilcoxon significant, paired t not) and no significant change for 7 or 14 readings (14 readings: 15.99 vs 10.10 clean). A better guess, not a repair. |
| Not handled | Downward AQI drift; PM2.5 drift beyond the old cross-check; **AQI and PM2.5 drifting together** (5% flagged, RMSE 20.2). |
| Mixed faults | All seven kinds: 14.25 to 13.72 (10%) and 16.33 to 15.57 (20%), Holm p 0.039 / 0.001. Default five kinds: no significant change. No cost on clean data. |

**Other cities and years (same day).** Delhi, Hyderabad and four rolling Bengaluru windows, settings recalibrated per setting (`src/stuck_drift_generalise.py`, 10 seeds):

| Piece | Result |
|---|---|
| AQI drift | **Replicates in all six settings** and pooled (-4.05 [-4.37, -3.73], Holm p < 0.001); better in 10 of 10 seeds each time. |
| Seven-kind mix | Better everywhere; interval excludes zero in four of six settings and pooled (-0.60, Holm p 0.011), not Delhi or window 2018-07. |
| Stuck sensors | **Weak and unstable.** Significant only in Hyderabad and window 2020-01 (recalibrated); pooled -0.92, Holm p 0.12. The recalibrated weights hit their upper limit of 1.0 (no shrinkage) in windows 2018-07 and 2019-01. Transferred Bengaluru weights did better pooled (-1.41, p 0.003). |
| Cost on clean data | None when recalibrated. **Bengaluru settings applied to Delhi cost +0.47 RMSE**, above the +0.10 threshold: not safe without recalibration. |
| Settings stability | AQI-check tolerance 30 to 100 and offset -2.4 to 12.6 across settings: unstable, and neither recalibrating nor transferring wins consistently. |

**Weaknesses a reviewer would raise (all stated in RESULTS.md):** the AQI drift fault is artificial (a real node computes AQI from its sensors, so AQI drift means input drift, which the check cannot see); the check relies on the source AQI following the CPCB formula (true from 2018 in Bengaluru, not in 2016 to 2017); stuck weights were fitted in a noisier period than the test; 10 seeds; the AQI-spike improvement is unexplained; the stuck result depends on the weight table.

## 5. Nice to have

> **N-1 to N-9 addressed 2026-11-28.**
> - **N-1:** `rf_pooled.pkl` is saved with `joblib.dump(..., compress=3)`: 263 MB down to 49 MB. It is lossless; the model was re-trained and gives identical metrics.
> - **N-2:** `requirements.txt` pins the exact versions used (Python 3.13.0).
> - **N-3:** `train_dl.py` reads the table with `keep_default_na=False`, so Persistence's "Trained on" stays `n/a`.
> - **N-4:** the unused `cutoff` argument of `lstm_data` is gone, and `main()` loads the data once.
> - **N-5:** the comments in `data_prep.py` and `config.py` now say the limit counts readings (rows), not calendar days. The behaviour is unchanged.
> - **N-6:** the edge marks a reading older than the newest one received with `"late": true`; the cloud passes it through and the dashboard shows a "stale prediction" note. Late readings are still predicted, so every day can still be scored. Test added.
> - **N-7:** done on 2026-12-01 at the owner's request: local git repository, one commit, no remote. `models/rf_pooled.pkl` (47 MB) is ignored and regenerated by `python -m src.train_model`.
> - **N-8:** `__pycache__` folders and `.pytest_cache` deleted. They come back whenever the code runs, so delete them again just before zipping.
> - **N-9:** the README says plain `python` means the activated venv.
> - Found while doing this: `train_dl.py` crashed on its last `print` on the Windows console (non-ASCII folder name). Fixed.
> - Found while doing this: the LSTM results vary between runs (see 7b), so RESULTS.md no longer calls the LSTM the best model.

- **N-1. Model file size:** `models/rf_pooled.pkl` is 270 MB (`train_model.py:47`, 200 fully grown trees). It is too big for GitHub or e-mail submission. Use `joblib.dump(..., compress=3)` or `min_samples_leaf=5`, then re-check the metrics.
- **N-2. Unpinned requirements:** `requirements.txt` has no version pins, so results may drift with a future pandas or scikit-learn. Freeze the versions you actually used (`pip freeze`).
- **N-3. Blank "Trained on" cell:** in `report/assets/results_table_with_dl.csv`, Persistence's "Trained on" is blank because "n/a" was read back as NaN. Use `keep_default_na=False` in `train_dl.py:167`.
- **N-4. Dead parameter and repeated load in `train_dl.py`:** `lstm_data(cutoff, val_start)` never uses `cutoff` (`train_dl.py:108`), and `main()` calls `load_data()` twice (`train_dl.py:152-153`).
- **N-5. Forward-fill counts rows, not days:** `ffill(limit=3)` (`data_prep.py:31`) counts rows after AQI-missing rows are dropped, not calendar days. The comment says "3 days".
- **N-6. Late readings produce stale predictions:** a delayed reading still produces a prediction for its old date, after later days were already predicted (`edge_node.py:134-143`). This is fine for scoring, but say what a real system would do (discard or mark it stale).
- **N-7. Not under version control:** there is no git repository. A history would protect you and help any paper artifact.
- **N-8. Delete stale outputs:** `__pycache__` folders and the `.pytest_cache` are in the tree. Delete them before zipping.
- **N-9. README environment caveat:** the README is accurate. Every command in it ran or was verified. It says "python" while assuming the venv is activated, so add one line saying that.

## 6. Checklist status (BUILD_PLAN.md section 5)

| Item | Status | Reason (updated after fixes) |
|---|---|---|
| Target is `AQI_next` (per-city shift), no leakage | done | Verified independently. Now exactly one calendar day ahead (I-1 fixed). |
| All lag/rolling/fill ops grouped by City | done | `features.py`, `data_prep.py`; tests pass |
| Chronological split, no shuffle | done | Date cutoff 2019-05-27, no shuffle anywhere; boundary purge added (I-2 fixed) |
| Persistence baseline reported | done | RMSE 11.43 |
| Metrics on Bengaluru test rows only | done | 401 rows |
| Pooled vs Bengaluru-only table filled | done | 10.10 vs 9.73 RMSE (was 9.89 before the fixes) |
| Training and streaming share the same feature code | done | Same import; exact-match test passes |
| Closed-loop MQTT demo works with no faults | done | Broker test passes; demo ran 2026-11-22 (amqtt only) |
| Robustness table filled | done | Every test day is now scored (I-3 fixed); see 7b |
| COVID with/without 2020 analysis done | done | `covid.csv` (saved CSV) |
| Live aqicn reading saved with timestamp, station and source; scale difference noted | done (after the B-1 fix) | Was partial: the PM2.5 sub-index had been mislabelled as µg/m³ |
| README with reproducible run commands | done | Commands verified |

## 7. Actual results (this session, **before** the fixes)

These are the numbers as originally reviewed. The current numbers are in 7b.

**`python -m src.data_prep`**
- Missing values across all cities: PM2.5 15.6%, PM10 37.7%, NH3 35.0%, Xylene 61.3%, AQI 15.9%.
- Missing values for Bengaluru (2009 raw rows): AQI 4.9%, PM10 17.9%, NH3 10.1%, Benzene 13.2%, Xylene 100%.
- All cities: 24,668 rows, 26 cities.
- **Bengaluru: 1,903 rows, 2015-03-27 to 2020-06-30.**

**`python -m src.baselines`**
- Split date 2019-05-27, 401 Bengaluru test rows.
- Persistence: MAE 8.017, RMSE 11.429, R² 0.660.

**`python -m src.train_model`** (20 s wall time)
- Train: 15,904 rows up to 2019-05-26. Test: 8,764 rows (401 Bengaluru).

| Model | Trained on | MAE | RMSE | R² | Train time (s) |
|---|---|---|---|---|---|
| Persistence | n/a | 8.017 | 11.429 | 0.660 | 0 |
| Linear Regression | pooled | 8.388 | 10.996 | 0.685 | 0.7 |
| Random Forest | pooled + City | 7.359 | 10.102 | 0.735 | 8.9 |
| Random Forest | Bengaluru-only | 7.442 | 9.893 | 0.745 | 0.7 |

Validation residual quantiles: q10 = −15.71, q90 = +19.98.

**`python -m pytest`:** 34 passed in 58.7 s. This includes the real-broker closed loop and the Last Will test on amqtt.

**Robustness sweep** (re-run in this session with the project's classes, matching `robustness_table.csv` exactly):

| Fault rate | OFF | ON |
|---|---|---|
| 0% | 10.10 | 10.10 |
| 5% | 14.75 ± 1.83 | 11.21 ± 1.21 |
| 10% | 18.79 ± 1.92 | 11.04 ± 1.15 |
| 20% | 22.32 ± 2.88 | 11.64 ± 1.06 |

**Not re-run this session (saved CSVs, consistent with RESULTS.md):** `evaluate`, `explain`, `qos_experiment`, `train_dl` and `live_input`. `live_input` needs your token.

**Not runnable here:** Mosquitto (not installed).

## 7b. Results after the fixes (re-run 2026-11-25)

- **Data:** 24,198 pooled rows; Bengaluru 1,895 rows (401 test rows, unchanged).

| Model | Trained on | MAE | RMSE | R² |
|---|---|---|---|---|
| Persistence | n/a | 8.02 | 11.43 | 0.660 |
| Linear Regression | pooled | 8.67 | 11.21 | 0.673 |
| Random Forest | pooled + City | 7.29 | 10.10 | 0.735 |
| Random Forest | Bengaluru-only | 7.30 | 9.73 | 0.754 |
| LSTM (3 seeds, latest of 3 runs; means 9.67 / 9.63 / 10.05) | pooled + City | 7.37 | 10.05 ± 0.47 | 0.737 |

- **80% range:** [−16.3, +19.1], with 93.3% coverage. **Category accuracy:** 84.3%.
- **Robustness** (every test day scored; OFF vs ON RMSE):
  - 0%: 10.10 vs 10.10
  - 5%: 15.05 ± 1.79 vs 11.32 ± 1.01
  - 10%: 22.37 ± 7.47 vs 11.18 ± 1.07
  - 20%: 28.41 ± 10.23 vs 11.79 ± 1.24
- **Severity** (10% rate, 5 seeds; RMSE OFF → ON, with the share of spikes caught):

| Spike size | AQI | PM2.5 |
|---|---|---|
| ×1.5–2 | 12.59 → 12.44 (1%) | 14.15 → 14.15 (0%) |
| ×2–3 | 17.18 → 15.31 (17%) | 21.19 → 21.19 (0%) |
| ×3–5 | 27.97 → 12.27 (83%) | 29.19 → 26.56 (3%) |
| ×5–8 | 42.25 → 10.27 (98%) | 31.80 → 24.78 (23%) |

- **Stuck sensors** (lengths 3/7/14): 64/84/92% of frozen readings flagged, never repaired. RMSE is 12.37/14.30/15.77 with or without repair.
- **QoS 0** RMSE is 10.51/10.92/11.42 at 5/10/20% loss; QoS 1 stays at 10.10.
- **Tests:** 44 passed.

## 8. Paper readiness

> **Update 2026-11-29, after the remaining pieces (section 4e):** the main review items are done. Fixed or measured: B-1, I-1 to I-8, N-1 to N-9 (git added 2026-12-01), the PM2.5 detection gap, standard-filter and Hampel + cross-check comparisons, a 20-seed paired test, fault-augmented training, noise/drift/PM10 faults, a per-fault-type breakdown, two more cities, rolling test years and parameter tuning on validation data.
> Still missing: real faulty data and a *systematic* literature review (a targeted one is in `report/LITERATURE.md`: standard filters and the fault taxonomy confirmed, drift confirmed as the weak spot of every detector, and no source read checks a reported AQI against one rebuilt from the node's own pollutants).
>
> **Update 2026-12-01 (section 4f):** an opt-in extension of the edge was tried for the two faults nothing repaired. AQI drift improves clearly (17.10 to 13.28, clean 10.10, replicated in Delhi, Hyderabad and four rolling windows), stuck sensors only slightly (3 readings 11.98 to 11.23; longer freezes not significant), and AQI and PM2.5 drifting together, downward drift and real sensor drift remain unsolved or untested.
>
> **The picture is more honest and somewhat weaker than before:** the edge's big gains are on spike faults, and in a realistic seven-kind mix it is statistically tied with a Hampel filter plus the cross-check and with a model trained on faulty data.

**Verdict (original, before the later pieces; see the update above): not ready as the main contribution yet.** It is fine for the course report and viva. For a conference, a reviewer would have seen four problems:
- A synthetic fault model whose magnitudes the authors chose.
- A "repair OFF" baseline that does no validation at all, which is a straw man.
- A robust outlier filter (median/MAD, essentially a Hampel filter) with no comparison to standard filters.
- An error metric that ignores missing days.

The forecasting side (12% over persistence, single city, no weather) cannot carry the paper either.

**What a reviewer attacks first:**
1. **Baseline:** "Your baseline is a straw man." OFF has no range check, no median filter, nothing.
2. **Fault design:** "Your faults are easy by construction." ×3–8 spikes on AQI only. At ×1.5–2.5 the edge detects 1 spike in 40 and RMSE stays at 13.6 against a clean 10.1. Stuck sensors are never repaired.
3. **Metric:** "RMSE over surviving days rewards losing data" (I-3).
4. **Novelty:** "What is new beyond applying a Hampel filter in an MQTT pipeline?"

**Top 3 things to do before submitting** (all doable without hardware, in about a week):

1. **Fault-severity sweep against standard baselines.**
   - Sweep spike magnitude (×1.2 to ×8), stuck length (3 to 14 days), Gaussian noise σ, and faults on PM2.5/PM10 as well as AQI.
   - Compare: no repair, clip to a valid range, a rolling-median filter, a Hampel filter, and your edge.
   - Plot RMSE vs severity, plus detection precision and recall. You have ground truth for every injected fault, so this is cheap.
   - This turns "repair helps" into "here is where edge repair works and where it breaks", which is publishable.
2. **Fix the evaluation protocol.**
   - Score every test day, using a persistence fallback for missing days (I-3).
   - Freeze edge thresholds on train-period data only (I-5).
   - Use the calendar-correct target (I-1) and the boundary purge (I-2).
   - Report mean ± std over at least 10 seeds with a paired test (ON vs OFF on the same seeds).
3. **Add one model-side alternative.**
   - Train the RF on fault-augmented data (inject the same faults into the training stream) and compare edge repair, robust training, and both together.
   - This answers "why repair at the edge instead of making the model robust?", the real design question for an IoT paper. Report the cost too: edge latency per message is already tiny.

If time allows, add a second city, such as Delhi, which has high variance. This shows the thresholds are not tuned to Bengaluru's calm test period, and it is the cheapest generalisation evidence.

Do not submit until B-1 is fixed: a unit error on the one real-world data point undermines trust in everything else.
