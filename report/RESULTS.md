# Results, findings and limitations

Every number below was produced by the code in this repo (CSVs and plots are in `report/assets/`).
All accuracy numbers are **Bengaluru test rows only**. The test period is 2019-05-27 to 2020-06-30 (401 days).
Model trained on the earlier 80% of dates, across 26 cities. The target is AQI exactly one calendar day later: rows whose next reading is further away (data gaps; 1.9% of pooled rows, 8 Bengaluru rows, none in the test period) have no label and are dropped. Training rows whose answer falls in the test period are purged (the last training day is 2019-05-25).

**What this project claims (and what it does not).** The forecasting model is a modest, honest baseline. It beats "tomorrow = today" by about 12% RMSE at one day ahead, pooling cities did not help, and at 7 days it is no better than the average. The contribution is the **pipeline**: a closed MQTT loop where the training and streaming feature code is provably identical, plus a measured answer to "when does edge repair protect the forecast, and when does it not?" (section 3). Do not present the ML accuracy as the result. A later breakdown by fault type (section 3) shows that the edge's benefit is concentrated in spike faults: stuck sensors and gradual drift are not repaired by any defence tested, and under a mix of all seven fault kinds the edge, a Hampel filter with the cross-check and a model trained on faulty data are statistically indistinguishable.

## 1. Main results

| Model | Trained on | MAE | RMSE | R² |
|---|---|---|---|---|
| Persistence ("tomorrow = today") | n/a | 8.02 | 11.43 | 0.660 |
| Linear Regression | pooled | 8.67 | 11.21 | 0.673 |
| Random Forest | pooled + City | 7.29 | 10.10 | 0.735 |
| Random Forest | Bengaluru-only | 7.30 | 9.73 | 0.754 |
| LSTM, 7-day window (mean of 3 seeds, latest run) | pooled + City | 7.37 | 10.05 | 0.737 |
| MLP, tabular features (mean of 3 seeds, latest run) | pooled + City | 8.13 | 10.83 | 0.695 |

* The pooled Random Forest beats persistence on every metric, but only by about 12% RMSE (11.43 to 10.10). Most of tomorrow's AQI is already in today's AQI.
* **Pooling did not help.** The Bengaluru-only Random Forest is as good on MAE (7.30 vs 7.29) and better on RMSE (9.73 vs 10.10), and it trains 13x faster. The pooled model is kept for the pipeline because it is the design under test, not because it wins.
* Linear Regression is worse than persistence on MAE.
* **The LSTM is not a reliable improvement.** Three runs of the same script gave a 3-seed mean RMSE of 9.67, 9.63 and 10.05, and single seeds range from 9.48 to 10.60. Torch on CPU is not bit-for-bit reproducible even with fixed seeds, so the table shows the latest run. That range overlaps both Random Forests (10.10 and 9.73), so the honest statement is that the LSTM is about as good as the Random Forest, not better. The MLP (10.8) is barely better than persistence. A tree model is the better engineering choice at this data size: stable, fast, exactly reproducible and explainable with SHAP. Every other table in this report is exactly reproducible.

## 2. Evaluation findings

**Walk-forward CV** (train on everything before each half-year fold):

| Fold | RF RMSE | Persistence RMSE |
|---|---|---|
| 2017 H1 | 28.12 | 26.53 |
| 2017 H2 | 37.08 | 30.59 |
| 2018 H1 | 18.75 | 30.39 |
| 2018 H2 | 14.80 | 17.56 |
| 2019 H1 | 12.35 | 14.10 |
| 2019 H2 | 11.55 | 12.48 |
| 2020 H1 | 8.97 | 10.42 |

In 2017, with little training data and very volatile Bengaluru AQI, the RF was *worse* than persistence. From 2018 H1 on it is better in every fold. Performance is not stable over time, which is why a single split would have been misleading.

**Horizons** (RF RMSE / R²; the target is exactly h calendar days later): 1 day 10.10 / 0.73, 3 days 17.39 / 0.21, 7 days 19.87 / -0.03. At 7 days the model is no better than predicting the average. At 3 and 7 days RF barely beats persistence on RMSE and is worse on MAE.

**Seasons** (RF RMSE): post-monsoon 15.21, winter 10.06, monsoon 8.54, summer 8.16. RF beats persistence in every season.

**COVID-19 lockdown** (RF RMSE): full test 10.10, excluding 2020 11.07, 2020 only 8.78, from 25 March 2020 6.89. Error is *lower* during the lockdown, not higher. The model's bias there is near zero (+0.8 AQI); AQI was simply low and calm (standard deviation 10, against 20 before the lockdown). The distribution shift shows up as a lower, calmer level, not as worse predictions.

**Prediction range:** the 10th and 90th percentile of Bengaluru validation residuals give `prediction + [-16.3, +19.1]`. Coverage on the test set is **93.3%** against the ~80% target, so the range is too wide (conservative). Validation came from a noisier period than the test set. It was not re-tuned to hit 80%, because that would mean fitting to the test set.

**Health categories:** RF accuracy 84.3%, persistence 84.3% (identical). This metric says little here: the Bengaluru test set has no Poor, Very Poor or Severe days, and 338 of 401 days are Satisfactory.

**SHAP:** AQI (today) dominates (mean |SHAP| 69 AQI points), then PM2.5 (13), AQI_roll7 (8.1), CO (7.1), PM10 (5.8). SHAP is measured from the pooled average prediction (189.0), which is dominated by high-pollution cities, so Bengaluru's SHAP values for AQI are mostly negative. Worked day 2019-11-06: today's AQI 169, actual next-day 174, model 202.5; PM2.5 pushed the prediction up by +33.7, AQI_roll7 pulled it down by -18.3.

**Live reading (aqicn.org, 2026-11-21):** station Hombegowda Nagar (data providers CPCB and the World Air Quality Index Project). aqicn reports PM2.5 only as a **US-EPA sub-index (137)**, not as a concentration. It equals the headline AQI because PM2.5 was the dominant pollutant. Converting it back with the US-EPA PM2.5 breakpoints (sub-index 101-150 corresponds to 35.5-55.4 ug/m3) gives **about 50 ug/m3**. The dataset's Bengaluru range is 1.7 to 313.6 ug/m3 (median 30.9, 95th percentile 71.0), so the live reading is inside the range, above the median and below the 95th percentile. The headline AQI (137) is on the US EPA scale and is not comparable with CPCB AQI. This is a plausibility check only: the reading is from 2026, the training data ends in 2020, and the concentration is an estimate from the sub-index.

## 3. IoT pipeline results

**Robustness** (next-day RMSE over **all 401 test days**, mean +- std over 5 seeds; fault rate = share of messages that start a fault event). A day that gets no prediction (its reading was lost or could not be repaired) is scored with a fallback, "tomorrow = the last AQI the pipeline saw", so lost data costs accuracy instead of being silently skipped.

| Fault rate | Edge repair OFF | Edge repair ON |
|---|---|---|
| 0% | 10.10 | 10.10 |
| 5% | 15.05 +- 1.79 | 11.32 +- 1.01 |
| 10% | 22.37 +- 7.47 | 11.18 +- 1.07 |
| 20% | 28.41 +- 10.23 | 11.79 +- 1.24 |

The large spread with repair OFF comes from the fallback: the naive pipeline's "last AQI seen" is sometimes a spike (e.g. 509, 489 and 573 in one 20% run), so a lost day right after a spike gets a huge error. With repair ON the last value seen is the repaired one.

Per fault type, 10% rate, one type at a time (RMSE OFF to ON): spike 37.37 to 10.79 (almost all of the benefit), stuck 12.37 to 12.37 (flagged, not repairable), dropout 11.05 to 11.05 (only 90.4% of days get a model prediction; the rest use the fallback, which costs about 1 RMSE point), delay 10.07 to 10.08 and duplicate 10.10 to 10.10 (no real effect).

**Where edge repair works and where it breaks** (`python -m src.severity_experiment`; 10% of messages faulted, 5 seeds, RMSE over all test days, no-fault RMSE 10.10):

| Spike size | AQI spikes: OFF | AQI spikes: ON | AQI spikes detected | PM2.5 spikes: OFF | PM2.5 spikes: ON | PM2.5 spikes detected |
|---|---|---|---|---|---|---|
| x1.2-1.5 | 10.81 | 10.81 | 0% | 11.51 | 10.71 | 6% |
| x1.5-2 | 12.59 | 12.44 | 1% | 14.15 | 11.10 | 20% |
| x2-3 | 17.18 | 15.31 | 17% | 21.19 | 11.36 | 42% |
| x3-5 | 27.97 | 12.27 | 83% | 29.19 | 10.63 | 84% |
| x5-8 | 42.25 | 10.27 | 98% | 31.80 | 10.38 | 97% |

| Stuck length | OFF | ON | Stuck readings flagged |
|---|---|---|---|
| 3 readings | 12.37 | 12.37 | 64% |
| 7 readings | 14.30 | 14.30 | 84% |
| 14 readings | 15.77 | 15.81 | 92% |

What this shows:
* **Big AQI spikes (3x or more) are caught and almost fully repaired.** At x5-8 the error returns to 10.27, close to the no-fault 10.10.
* **Mid-size AQI spikes (x2-3) are mostly missed** (17% detected) and still raise RMSE from 10.10 to about 15. Below 2x the edge is blind, but those spikes also hurt less.
* **PM2.5 spikes were the weak spot; two rules now catch most of them.** With one pollutant threshold of 8x the median, PM2.5 spikes were almost never caught (x3-5: 3%, x5-8: 23%, RMSE 25 to 32). (1) The spike ratio is now set per field from clean training-period data (`python -m src.calibrate_edge`; the smallest ratio that falsely flags at most 1% of clean readings), which gives 5x for PM2.5. (2) A **PM2.5-vs-AQI cross-check**: CPCB defines AQI as the highest pollutant sub-index, so the PM2.5 sub-index can never exceed the AQI. If it does by more than 50 index points, the PM2.5 value is called a mismatch and replaced by the last good value. It catches spikes the ratio rule cannot, because it compares PM2.5 with a second value from the same sensor, not with PM2.5's own recent history. Detection rose from 23% to 97% at x5-8 and from 3% to 84% at x3-5, and RMSE is back to 10.4-10.6 (no-fault: 10.10). Even x2-3 spikes are caught 42% of the time (RMSE 21.2 to 11.4). Spikes below about x1.5 stay mostly invisible, but they also do little harm.
* **How the cross-check tolerance (50) was chosen, and a caveat.** The rule is the same 1% false-flag budget as the ratios, applied to **2018-01-01 to 2019-05-26** of the training period. I did not use 2015-2017 because there the source data is inconsistent (PM2.5 of 100-240 ug/m3 next to an AQI of 60-80, which cannot both be right). Fitted on all training years the same rule gives 150, which is too loose to be useful (51% at x3-5, 92% at x5-8, RMSE 14.8 and 10.8). **That window was chosen after I had seen the problem, so it is a judgement call, not a blind result.** What keeps it honest: it uses training data only, the test period was not used to choose it, and the grid and the 1% rule were not changed. It is also a knife edge: a tolerance of 30 flags 5 of 498 readings (1.004%) and just misses the budget, so 50 (0.8%) is chosen. With only 498 readings, the 1% budget itself is noisy. The test period gives 0 false flags, which is consistent with the check being right, but it is a check, not the reason for the choice.
* **The price on older data:** on the clean 2015-2017 readings the edge flags 12% of readings (2.4% from the cross-check), because that data really is inconsistent. In 2018-2019 it flags 1.8% and in the test period 0%. So the edge is calibrated for data like the recent years and would over-flag on data of 2016-2017 quality.
* **The cross-check only works where AQI is the CPCB index** built from the same PM2.5. It would need the US-EPA breakpoints (and its own tolerance) for the aqicn live feed.
* **Stuck sensors are flagged (64-92% of frozen readings), never repaired,** and the damage grows with the stuck length.
* **False flags on clean data** (ratios set on the training period only): 0.67% of AQI readings and 1.01% of pollutant values over the whole training period (higher than the 1% budget because 2015-2017 is inconsistent data, see below); 0% in the held-out test period. Over the whole series 6.8% of clean readings carry some flag (12% in 2015-2017, 1.8% in 2018-2019, 0% in the test period). This costs nothing measurable: the no-fault RMSE is still 10.10, and the main robustness table is unchanged to the second decimal.

**Is the edge filter better than standard outlier filters?** (`python -m src.filter_comparison`, plot `report/assets/filter_comparison.png`, tables `filter_*.csv`.) Eight methods run through the same pipeline, fault injector, seeds, model and scoring. They share the same duplicate removal, reordering and invalid-value handling, so only the spike filter differs:
* **No spike filter:** nothing else.
* **Rolling median:** every value is replaced by the median of the last 7 readings.
* **Hampel (t=3):** the textbook filter. A value is an outlier if it is more than 3 x 1.4826 x MAD from the 7-reading median, and is replaced by that median.
* **Hampel (calibrated):** the same filter with the threshold t chosen **per field from clean training-period data by the same 1% false-flag rule as our edge**. This is the fair comparison.
* **Edge, ratio rule only:** our edge without the PM2.5-vs-AQI cross-check.
* **Edge (ours):** the full edge node.
* **Cross-check only:** no spike filter, just the PM2.5-vs-AQI cross-check.
* **Hampel (calibrated) + cross-check:** the calibrated Hampel filter with the same cross-check added.

Cost on clean data (no faults; "changed" means the filter altered a good reading):

| Method | AQI changed (train) | Pollutants changed (train) | RMSE, no faults |
|---|---|---|---|
| No spike filter | 0% | 0% | 10.10 |
| Rolling median | 85% | 81% | 14.45 |
| Hampel (t=3) | 15% | 15% | 12.01 |
| Hampel (calibrated) | 0.9% | 1.1% | 10.10 |
| Edge, ratio rule only | 0.7% | 0.8% | 10.10 |
| Edge (ours) | 0.7% | 1.0% | 10.10 |

Mixed faults (all five types, default sizes; RMSE, mean +- std over 5 seeds):

| Method | 10% faults | 20% faults |
|---|---|---|
| No spike filter | 16.48 +- 2.78 | 22.72 +- 3.65 |
| Rolling median | 15.07 +- 0.55 | 15.22 +- 0.50 |
| Hampel (t=3) | 13.12 +- 0.50 | 13.76 +- 0.80 |
| Hampel (calibrated) | 11.85 +- 0.82 | 13.26 +- 1.32 |
| Edge (ours) (same as ratio rule only: these spikes are AQI only) | **11.18 +- 1.07** | **11.79 +- 1.24** |

Spike severity (10% of messages spiked; RMSE; no-fault RMSE 10.10):

| Field | Size | No filter | Rolling median | Hampel t=3 | Hampel calibrated | Edge, ratio only | Edge (ours) |
|---|---|---|---|---|---|---|---|
| AQI | x1.2-1.5 | 10.81 | 14.61 | 12.17 | 10.79 | 10.81 | 10.81 |
| AQI | x1.5-2 | 12.59 | 14.74 | 12.48 | 12.33 | 12.44 | 12.44 |
| AQI | x2-3 | 17.18 | 14.88 | 12.36 | 14.22 | 15.31 | 15.31 |
| AQI | x3-5 | 26.05 | 14.75 | 12.19 | 13.49 | 12.27 | 12.27 |
| AQI | x5-8 | 30.31 | 14.54 | 12.11 | 11.77 | 10.27 | 10.27 |
| PM2.5 | x1.2-1.5 | 11.51 | 14.52 | 12.40 | 11.50 | 11.51 | 10.71 |
| PM2.5 | x1.5-2 | 14.15 | 14.61 | 12.27 | 14.11 | 13.85 | 11.10 |
| PM2.5 | x2-3 | 21.19 | 14.90 | 12.40 | 21.12 | 19.43 | 11.36 |
| PM2.5 | x3-5 | 29.19 | 15.10 | 12.36 | 28.07 | 22.96 | 10.63 |
| PM2.5 | x5-8 | 31.80 | 15.52 | 11.51 | 25.79 | 16.47 | 10.38 |

What this shows:
* **On mixed faults our edge is the best of the six:** 11.18 vs 11.85 for a calibrated Hampel filter at 10% and 11.79 vs 13.26 at 20% with 5 seeds. The paired test with 20 seeds (below) confirms the lead is real (-0.96 and -1.94 RMSE points, Holm p of 0.003 and below 0.0001). Both clearly beat the textbook Hampel (13.1 and 13.8), the rolling median (about 15) and no spike filter (16.5 and 22.7).
* **The textbook Hampel filter pays for its robustness on every reading.** It changes 15% of good readings, which costs 1.9 RMSE points even with no faults (12.01 vs 10.10). Its error is flat at about 12.2 whatever the spike size, which beats our edge at AQI x2-3 (12.36 vs 15.31) but loses at x3 and above. The rolling median is worse still: it rewrites 85% of readings and costs 4.3 points on clean data.
* **A calibrated Hampel filter is a strong competitor on AQI.** It does better than our edge at x2-3 (14.22 vs 15.31) and worse at x3-8 (13.49 and 11.77 vs 12.27 and 10.27). So for AQI alone **the edge does not clearly beat a standard filter**; its ratio rule just sits at a different trade-off point.
* **The edge's clear advantage is on PM2.5, and it comes from the cross-check, not from better outlier statistics.** A calibrated Hampel filter needs t=30 on PM2.5 to stay within the false-flag budget, so it hardly catches anything (28.07 at x3-5, against 29.19 with no filter). Our ratio rule alone is only a little better (22.96). The PM2.5-vs-AQI cross-check takes it to 10.63. A pure outlier filter cannot use that information on its own (but see the extra table: it can be combined with one).
* **How much comes from where.** At 10% mixed faults the earlier "repair OFF" pipeline scored 22.37. About 6 points of the gain (to 16.48) come from duplicate removal, reordering and invalid-value handling, and about 5 more (to 11.18) from the spike filter. So repair OFF was a weak baseline, as the review said, and the spike filter alone is not the whole story.

**Is the cross-check the whole story? (the two extra methods)** RMSE, 10% of messages spiked, no-fault RMSE 10.10. In the AQI rows the cross-check cannot act (it only looks at PM2.5), so "Cross-check only" equals "No filter" and "Hampel + cross-check" equals "Hampel (calibrated)".

| Field | Size | Hampel (calibrated) | Hampel (calibrated) + cross-check | Cross-check only | Edge (ours) |
|---|---|---|---|---|---|
| AQI | x1.2-1.5 | 10.79 | 10.79 | 10.81 | 10.81 |
| AQI | x1.5-2 | 12.33 | 12.33 | 12.59 | 12.44 |
| AQI | x2-3 | 14.22 | 14.22 | 17.18 | 15.31 |
| AQI | x3-5 | 13.49 | 13.49 | 26.05 | 12.27 |
| AQI | x5-8 | 11.77 | 11.77 | 30.31 | 10.27 |
| PM2.5 | x1.2-1.5 | 11.50 | 10.72 | 10.71 | 10.71 |
| PM2.5 | x1.5-2 | 14.11 | 11.08 | 11.10 | 11.10 |
| PM2.5 | x2-3 | 21.12 | 11.20 | 11.36 | 11.36 |
| PM2.5 | x3-5 | 28.07 | 10.69 | 10.63 | 10.63 |
| PM2.5 | x5-8 | 25.79 | 10.77 | 10.38 | 10.38 |

* **The cross-check alone explains the entire PM2.5 result.** "Cross-check only" gives exactly the same PM2.5 numbers as our full edge, so the edge's own spike rule adds nothing on top of it for PM2.5.
* **It is detector-agnostic.** Adding it to a calibrated Hampel filter brings PM2.5 to the same level (10.7 to 11.2, against 10.4 to 11.4 for our edge). Hampel + cross-check is even slightly better than our edge at PM2.5 x2-3 and slightly worse at x5-8.
* **It costs almost nothing:** on clean data the cross-check alone changes 0.29% of pollutant values on the training period and 0% on the test period, and the no-fault RMSE stays 10.10.
* **So what is our own detector worth?** Only on AQI. There the edge wins at x3 and above (12.27 and 10.27 vs 13.49 and 11.77) and loses at x2-3 (15.31 vs 14.22). The honest summary: the **PM2.5-vs-AQI consistency check is the largest single contribution** (it alone explains the PM2.5 result), and any reasonable AQI spike filter can be paired with it. Our own AQI rule is not worthless: in the 20-seed paired test below it is still 1.0 to 1.4 RMSE points better than a calibrated Hampel filter with the same cross-check on mixed faults.
* **The first mixed-fault table did not exercise the cross-check.** Its default fault injector only spikes AQI, so there "Cross-check only" equals "No spike filter" (16.48 and 22.72) and "Hampel + cross-check" equals "Hampel (calibrated)" (11.85 and 13.26). The edge's lead in that table (11.18 and 11.79) is purely its AQI spike rule. The next table fixes that.

**Mixed faults with PM2.5 spikes too** (`python -m src.filter_comparison --mixed-pm25`). All five fault types, ×3-8 spikes, but each spike now hits AQI or PM2.5 (chosen at random). RMSE over all test days, mean +- std over 5 seeds. The faults differ from the first mixed table (the random sequence changes when a spike can hit two fields), so the two tables are not directly comparable.

| Method | 10% faults | 20% faults |
|---|---|---|
| Repair OFF (the naive pipeline of the main robustness table) | 17.41 +- 1.46 | 21.66 +- 2.23 |
| No spike filter | 15.88 +- 2.08 | 19.78 +- 1.63 |
| Rolling median | 15.16 +- 0.55 | 14.99 +- 0.60 |
| Hampel (t=3) | 13.57 +- 1.01 | 13.51 +- 0.44 |
| Hampel (calibrated) | 13.93 +- 1.70 | 14.25 +- 0.57 |
| Cross-check only | 13.87 +- 2.75 | 16.78 +- 1.17 |
| Edge, ratio rule only | 11.41 +- 0.99 | 13.95 +- 1.58 |
| Hampel (calibrated) + cross-check | 12.28 +- 1.78 | 12.52 +- 0.37 |
| **Edge (ours)** | **10.80 +- 0.47** | **12.38 +- 1.01** |

* **Both parts of the edge now matter.** The cross-check improves every spike filter: Hampel 13.93 to 12.28 at 10% and 14.25 to 12.52 at 20%; our ratio rule 11.41 to 10.80 and 13.95 to 12.38; and with no spike filter 15.88 to 13.87 and 19.78 to 16.78. The ratio/Hampel part handles the AQI spikes that the cross-check cannot see.
* **Our edge is best at both rates.** With the 5 seeds used here its lead over Hampel + cross-check looks small (10.80 vs 12.28 at 10%, 12.38 vs 12.52 at 20%), but that is a small-sample artefact: over 20 seeds with a paired test the edge is clearly better at both rates (see the paired test below).
* **A well-chosen combination is what works, not any one detector.** Cross-check alone (13.87 and 16.78) and a calibrated Hampel alone (13.93 and 14.25) are both clearly worse than either combined (about 11 to 12.5). The textbook Hampel (t=3) is surprisingly competitive here (13.5), but it still costs 1.9 RMSE points on clean data (12.01 vs 10.10), which this table does not show.
* **In this table the spike-detection percentage is not comparable across methods:** the rolling median "detects" 100% because it changes almost every value, and "No spike filter" shows 22% and 10% only because the range check catches impossible AQI values.
* **Overall pipeline effect, at 10% faults:** from 17.41 (naive) to 10.80 (our edge), against 10.10 with no faults.


**More seeds and a paired test** (`python -m src.paired_test`; per-seed results in `report/assets/paired_seed_rmse.csv`, statistics in `paired_tests.csv`). The tables above use 5 seeds. Here every method is replayed on the same 20 seeds (same seed = same injected faults), the per-seed RMSE differences are tested, and the 12 planned comparisons (our edge against each rival, fixed before running) get a Holm correction so that testing many pairs does not create false wins. The 5-seed numbers above are reproduced exactly by seeds 1 to 5 of this run.

Difference = Edge RMSE minus rival RMSE (negative: the edge is better), mean over 20 seeds with a 95% confidence interval:

| Faults | Rate | Edge vs | Edge | Rival | Difference [95% CI] | Edge better in | Holm p (paired t) |
|---|---|---|---|---|---|---|---|
| Spikes on AQI | 10% | Hampel (calibrated) | 10.98 | 11.94 | -0.96 [-1.51, -0.41] | 18/20 | 0.003 |
| Spikes on AQI | 20% | Hampel (calibrated) | 11.89 | 13.83 | -1.94 [-2.51, -1.37] | 19/20 | <0.0001 |
| Spikes on AQI | 10% | Hampel (t=3) | 10.98 | 13.37 | -2.39 [-2.80, -1.97] | 20/20 | <0.0001 |
| Spikes on AQI | 20% | Hampel (t=3) | 11.89 | 14.27 | -2.38 [-2.93, -1.83] | 18/20 | <0.0001 |
| AQI or PM2.5 | 10% | Hampel (cal.) + cross-check | 10.77 | 11.79 | -1.02 [-1.55, -0.50] | 19/20 | 0.003 |
| AQI or PM2.5 | 20% | Hampel (cal.) + cross-check | 11.69 | 13.09 | -1.41 [-2.13, -0.69] | 18/20 | 0.003 |
| AQI or PM2.5 | 10% | Hampel (calibrated) | 10.77 | 13.31 | -2.55 [-3.60, -1.49] | 20/20 | 0.0004 |
| AQI or PM2.5 | 20% | Hampel (calibrated) | 11.69 | 14.91 | -3.23 [-3.88, -2.57] | 20/20 | <0.0001 |
| AQI or PM2.5 | 10% | Hampel (t=3) | 10.77 | 12.98 | -2.21 [-2.62, -1.81] | 20/20 | <0.0001 |
| AQI or PM2.5 | 20% | Hampel (t=3) | 11.69 | 14.03 | -2.35 [-2.99, -1.71] | 19/20 | <0.0001 |
| AQI or PM2.5 | 10% | Edge without the cross-check | 10.77 | 11.38 | -0.61 [-0.99, -0.23] | 15/20 | 0.003 |
| AQI or PM2.5 | 20% | Edge without the cross-check | 11.69 | 12.87 | -1.18 [-1.72, -0.65] | 19/20 | 0.0009 |

* **With 20 seeds and pairing, the edge is better than every rival in all 12 comparisons**, including a calibrated Hampel filter with the same cross-check (about 1.0 RMSE points better at 10% faults and 1.4 at 20%). All 12 Holm-adjusted p-values are below 0.004, for both the paired t-test and the Wilcoxon test.
* **This corrects the 5-seed reading.** With 5 seeds I reported the edge's lead over Hampel + cross-check as "about one standard deviation" at 10% and "a tie" at 20% (12.38 vs 12.52). Over 20 seeds that rival averages 13.09, not 12.52, because seeds 1 to 5 happened to be kind to it (its per-seed std is 1.7). **Five seeds were too few to rank these methods.**
* **The cross-check helps the edge itself:** -0.61 at 10% and -1.18 at 20% against the edge without it, in 15/20 and 19/20 seeds.
* **Size of the effect:** 1 to 3 RMSE points on a no-fault level of 10.10, so the differences are real but modest in absolute terms.
* **What this does not show.** Only the injected faults vary between seeds. The model, the city and the test period are fixed, so the result says nothing about other cities or other years, and the fault model is still synthetic. The Hampel threshold grid was coarse, and the edge has more hand-set parts than Hampel (below), so part of the edge's advantage may be tuning effort and not method.

Caveats for this comparison:
* **The edge has more hand-set parts than Hampel.** Only its ratio (and the cross-check tolerance) are calibrated; the z limit and the sigma floors were set earlier, partly by looking at clean data that included the test period (REVIEW.md I-5). Hampel has one calibrated parameter per field and nothing else.
* **The Hampel threshold grid is coarse** (3 to 30) and the 1% budget forces t=30 on the noisier fields (PM2.5, NH3, CO, O3).
* **The cross-check relies on the AQI being the CPCB index built from the same PM2.5**, so it is domain knowledge about this dataset, not a general method. Its tolerance (50) was calibrated on 2018-2019 of the training period (section above), which was a judgement call.
* Faults are synthetic. The main tables use 5 seeds; the paired test uses 20 but only varies the injected faults (not the city, the year or the model).

**Edge repair or a model trained on faulty data?** (`python -m src.augmented_training`; per-seed results `report/assets/augmented_seed_rmse.csv`, statistics `augmented_tests.csv`, clean-data cost `augmented_clean.csv`.) The obvious alternative to repairing the stream at the edge is to make the model robust by training it on corrupted data. Here the training-period readings of all 26 cities are passed through the same fault injector (10% and 20% fault rates, seeds 1001 and up), features are rebuilt from the corrupted arrival-order stream with the same feature code, and the Random Forest is trained on the clean rows plus these corrupted copies with the **true** next-day AQI as the answer. Two variants: spikes on AQI only, and spikes on AQI or PM2.5. Each model is tested with repair OFF and with the edge ON, on the Bengaluru test period, with faults from seeds 1 to 20 (different from the training faults and from a later period). The 8 planned comparisons were fixed before running, tested paired as above with Holm correction over all 16 (8 x 2 rates). Same RF settings and clean rows as the main model.

Cost on good data (no faults):

| Model | RMSE, repair OFF | RMSE, edge ON |
|---|---|---|
| Clean-trained (the project's model) | 10.10 | 10.10 |
| Augmented, AQI spikes | 10.25 | 10.25 |
| Augmented, AQI + PM2.5 spikes | 10.56 | 10.56 |

Next-day RMSE over 20 seeds (mean +- std), all five fault types. Scenario A: spikes hit AQI. Scenario B: spikes hit AQI or PM2.5.

| Scenario | Model | Pipeline | 10% faults | 20% faults |
|---|---|---|---|---|
| A | Clean-trained | Repair OFF | 18.37 +- 4.49 | 27.65 +- 7.64 |
| A | Clean-trained | Edge ON | **10.98 +- 0.74** | 11.89 +- 0.89 |
| A | Augmented (AQI spikes) | Repair OFF | 12.30 +- 4.58 | 17.98 +- 9.04 |
| A | Augmented (AQI spikes) | Edge ON | 11.07 +- 0.73 | **11.69 +- 0.77** |
| B | Clean-trained | Repair OFF | 17.15 +- 2.92 | 21.97 +- 2.44 |
| B | Clean-trained | Edge ON | **10.77 +- 0.38** | **11.69 +- 0.92** |
| B | Augmented (AQI spikes), mismatched | Repair OFF | 14.62 +- 4.28 | 17.80 +- 3.26 |
| B | Augmented (AQI spikes), mismatched | Edge ON | 10.87 +- 0.38 | 11.77 +- 0.92 |
| B | Augmented (AQI + PM2.5 spikes), matched | Repair OFF | 11.46 +- 0.74 | 13.09 +- 1.81 |
| B | Augmented (AQI + PM2.5 spikes), matched | Edge ON | 11.12 +- 0.36 | 11.92 +- 0.84 |

Paired comparisons (difference = tested minus reference; negative means the tested setup is better; 20 seeds; Holm p-values over all 16; "tested better in" counts seeds):

| Sc. | Rate | Tested | Reference | Difference [95% CI] | Tested better in | Holm p (t / Wilcoxon) |
|---|---|---|---|---|---|---|
| A | 10% | Augmented + OFF | Clean + Edge | +1.32 [-0.85, +3.49] | 1/20 | 0.40 / 0.0006 |
| A | 20% | Augmented + OFF | Clean + Edge | +6.09 [+1.75, +10.42] | 1/20 | 0.051 / 0.001 |
| A | 10% | Augmented + Edge | Clean + Edge | +0.08 [+0.01, +0.16] | 7/20 | 0.15 / 0.09 |
| A | 20% | Augmented + Edge | Clean + Edge | -0.20 [-0.51, +0.11] | 12/20 | 0.40 / 0.26 |
| A | 10% | Augmented + OFF | Clean + OFF | -6.06 [-7.10, -5.03] | 20/20 | <0.0001 / <0.0001 |
| A | 20% | Augmented + OFF | Clean + OFF | -9.68 [-11.26, -8.09] | 20/20 | <0.0001 / <0.0001 |
| B | 10% | Aug (AQI+PM2.5) + OFF | Clean + Edge | +0.69 [+0.40, +0.98] | 1/20 | 0.0007 / <0.0001 |
| B | 20% | Aug (AQI+PM2.5) + OFF | Clean + Edge | +1.41 [+0.48, +2.33] | 1/20 | 0.035 / <0.0001 |
| B | 10% | Aug (AQI+PM2.5) + Edge | Clean + Edge | +0.35 [+0.28, +0.41] | 0/20 | <0.0001 / <0.0001 |
| B | 20% | Aug (AQI+PM2.5) + Edge | Clean + Edge | +0.23 [+0.11, +0.36] | 3/20 | 0.005 / 0.010 |
| B | 10% | Aug (AQI+PM2.5) + OFF | Clean + OFF | -5.68 [-6.93, -4.44] | 20/20 | <0.0001 / <0.0001 |
| B | 20% | Aug (AQI+PM2.5) + OFF | Clean + OFF | -8.88 [-10.12, -7.64] | 20/20 | <0.0001 / <0.0001 |
| B | 10% | Aug (AQI only) + OFF, mismatched | Clean + Edge | +3.85 [+1.94, +5.76] | 0/20 | 0.004 / <0.0001 |
| B | 20% | Aug (AQI only) + OFF, mismatched | Clean + Edge | +6.12 [+4.40, +7.84] | 0/20 | <0.0001 / <0.0001 |
| B | 10% | Aug (AQI only) + Edge | Clean + Edge | +0.10 [+0.02, +0.18] | 4/20 | 0.081 / 0.048 |
| B | 20% | Aug (AQI only) + Edge | Clean + Edge | +0.08 [-0.00, +0.17] | 5/20 | 0.17 / 0.080 |

What this shows:
* **Training on faulty data works, and it is a large effect.** With no edge, the augmented model cuts the naive pipeline's error by about 6 to 10 RMSE points (for example 17.15 to 11.46 at 10% faults with the matched model), better in all 20 seeds (p < 0.0001). The model really does learn to discount corrupted inputs.
* **It does not replace edge repair.** Augmented model without an edge versus the original model with the edge: worse by 0.7 (10% faults) and 1.4 (20%) when the augmentation matches the test faults, the edge being better in 19 of 20 seeds. In scenario A the gap is 1.3 and 6.1, but the augmented-without-edge results are very spread out (std 4.6 and 9.0), so the t-test is not significant at 10% and borderline at 20%, while the Wilcoxon test (edge better in 19/20 seeds) is. I read it as: the direction is consistent, the size is uncertain.
* **If the fault model is wrong, the model-side fix degrades but the edge does not.** The model trained without PM2.5 spikes, tested with them, scores 14.6 and 17.8 without an edge, 3.9 and 6.1 worse than the edge (0/20 seeds). Augmentation needs the fault model in advance, and the edge rules did not.
* **On top of the edge, augmentation adds nothing and slightly hurts.** Augmented model plus edge versus original model plus edge: no significant difference for the AQI-only model (+0.08, -0.20), and 0.23 to 0.35 RMSE points worse for the matched PM2.5 model (worse in 17 to 20 of 20 seeds, p < 0.01). The reason is the cost on good data above: the augmented models are 0.15 and 0.46 RMSE points worse with no faults, and once the edge has removed most corruption there is nothing left for the augmentation to fix.
* **So the answer to "why repair at the edge?"** In this setup: a model trained on faulty data is a cheap and effective fallback when there is no edge (and a useful second line of defence), but the edge is better on faults, does not need the fault model to be known, and does not cost accuracy on good data. Using both has no benefit over the edge alone.

Caveats:
* **This is the best case for augmentation.** The corrupted training data uses the same fault kinds, the same spike size range (x3-8) and the same rates as the test. A real deployment would not know them.
* **One model family and one augmentation recipe.** A Random Forest with whole-row augmentation. Other designs (features that are robust by construction, such as medians, or a different mix of corrupted and clean rows) were not tried and could do better.
* **Not split by fault type.** Stuck sensors are only flagged by the edge, never repaired, so an augmented model may do better than the edge on those; this table mixes all five types and does not show it.
* **Same limits as the paired test above:** only the injected faults vary between seeds (not the city or the year), the faults are synthetic, and the repair-OFF results have large spread. The reused clean-model-plus-edge runs reproduce the earlier paired test exactly (checked on a fresh run).

**Other cities and other test years** (`python -m src.generalisation`; per-seed results `report/assets/gen_*_seed_rmse.csv`, statistics `generalisation_tests.csv`, settings and calibrated values `gen_*_info.json`). Everything above is one city and one test period, so the key comparison was repeated elsewhere: Delhi (high AQI, mean 259) and Hyderabad (Bengaluru-like level) on the same test period, and four rolling test windows for Bengaluru (182 days each, starting 2018-07, 2019-01, 2019-07 and 2020-01, the last containing the COVID lockdown). For the rolling windows the Random Forest is **retrained** on data before the window, and the edge and the Hampel filter are **recalibrated** on data before it (cross-check tolerance from the portable "latest 500 readings" window). Faults: all five default types at 10% and 20%, spikes on AQI or PM2.5 (scenario B). 20 seeds for cities, 10 for windows.

Forecast skill and cost on good data (RMSE, no faults):

| Setting | Test days | "Tomorrow = today" | Naive pipeline | Edge (recalibrated) | Edge (Bengaluru settings) |
|---|---|---|---|---|---|
| Delhi | 401 | 45.00 | 33.25 | 35.33 | 35.60 |
| Hyderabad | 401 | 14.04 | 11.10 | 11.92 | 11.09 |
| Window 2018-07 | 182 | 17.65 | 14.88 | 14.88 | |
| Window 2019-01 | 182 | 14.06 | 12.33 | 12.33 | |
| Window 2019-07 | 182 | 12.49 | 11.56 | 10.96 | |
| Window 2020-01 | 182 | 10.42 | 8.97 | 8.97 | |

RMSE under faults (mean over seeds):

| Setting | Rate | Repair OFF | Hampel (cal.) | Hampel (cal.) + cross-check | Edge (recalibrated) | Edge (Bengaluru settings) |
|---|---|---|---|---|---|---|
| Delhi | 10% | 43.49 | 48.95 | 47.78 | 41.87 | 41.30 |
| Delhi | 20% | 53.22 | 55.17 | 53.62 | 44.14 | 44.48 |
| Hyderabad | 10% | 18.95 | 16.88 | 16.03 | 13.46 | 12.93 |
| Hyderabad | 20% | 24.97 | 20.92 | 18.80 | 14.51 | 14.22 |
| Window 2018-07 | 10% | 24.01 | 19.67 | 18.26 | 16.93 | |
| Window 2018-07 | 20% | 30.51 | 23.87 | 23.15 | 20.68 | |
| Window 2019-01 | 10% | 22.02 | 15.76 | 13.52 | 12.96 | |
| Window 2019-01 | 20% | 32.53 | 20.92 | 15.47 | 13.95 | |
| Window 2019-07 | 10% | 16.09 | 13.26 | 11.66 | 11.40 | |
| Window 2019-07 | 20% | 25.96 | 19.96 | 15.91 | 13.59 | |
| Window 2020-01 | 10% | 17.82 | 13.52 | 10.19 | 9.60 | |
| Window 2020-01 | 20% | 25.27 | 15.52 | 11.29 | 10.15 | |

Paired comparisons (difference = edge minus rival; negative: the edge is better; Holm over all comparisons of this experiment):

| Setting | Rate | Edge (recalibrated) vs | Difference [95% CI] | Edge better in | Holm p (t) |
|---|---|---|---|---|---|
| Delhi | 10% | Hampel + cross-check | -5.91 [-7.68, -4.14] | 20/20 | <0.0001 |
| Delhi | 20% | Hampel + cross-check | -9.48 [-11.06, -7.90] | 20/20 | <0.0001 |
| Delhi | 10% | Repair OFF | -1.62 [-3.33, +0.10] | 13/20 | 0.28 |
| Delhi | 20% | Repair OFF | -9.08 [-12.36, -5.80] | 20/20 | 0.0004 |
| Hyderabad | 10% | Hampel + cross-check | -2.56 [-3.07, -2.06] | 20/20 | <0.0001 |
| Hyderabad | 20% | Hampel + cross-check | -4.29 [-4.78, -3.81] | 20/20 | <0.0001 |
| Hyderabad | 10% | Repair OFF | -5.48 [-6.87, -4.10] | 20/20 | <0.0001 |
| Hyderabad | 20% | Repair OFF | -10.46 [-12.40, -8.52] | 20/20 | <0.0001 |
| All 4 windows, per-seed mean (added after seeing the per-window results) | 10% | Hampel + cross-check | -0.68 [-0.99, -0.37] | 10/10 | 0.017 |
| All 4 windows, per-seed mean | 20% | Hampel + cross-check | -1.86 [-2.84, -0.89] | 9/10 | 0.039 |
| All 4 windows, per-seed mean | 10% | Repair OFF | -7.26 [-9.67, -4.84] | 10/10 | 0.002 |
| All 4 windows, per-seed mean | 20% | Repair OFF | -13.97 [-16.97, -10.97] | 10/10 | 0.0001 |

* **The edge generalises, with one exception.** It is the best of the five methods in Hyderabad and in all four rolling windows, at both fault rates, and it clearly beats the naive pipeline at 20% faults everywhere (Delhi included). Averaged over the four windows (each seed's RMSE averaged over windows first) it beats Hampel + cross-check by 0.7 (10% faults) and 1.9 (20%) RMSE points, in 10/10 and 9/10 seeds. Within a single window the leads over Hampel + cross-check are smaller (0.25 to 2.5) and mostly not significant after correction, because 10 seeds per window is too few (with that many comparisons the smallest attainable Wilcoxon p-value after Holm is 0.055). That is a power limit, not evidence against the edge, and it is why the pooled comparison was added; the pooled comparison was added after seeing the per-window results.
* **Delhi is the hard case and the edge is not free there.** The model barely beats "tomorrow = today" even without faults (33.3 vs 45.0), the edge costs about 2 RMSE points on clean data (35.3 vs 33.3), and at 10% faults it is not significantly better than doing nothing (-1.62 [-3.33, +0.10]); Hampel is worse than doing nothing at 10% (48.9 vs 43.5). Most x3-8 AQI spikes in Delhi exceed the 500 cap, so a plain range check already catches them, which makes this a weaker test of spike detection than Bengaluru. The test period includes the March 2020 lockdown, when real AQI fell sharply; I did not check whether the edge's extra cost on clean data comes from flagging genuine drops as faults, which is a plausible but untested explanation.
* **Per-city recalibration did not help.** The Bengaluru settings, left unchanged, do as well as or better than settings recalibrated on the city's own training data: Hyderabad -0.53 [-0.70, -0.36] (Holm p 0.0001) at 10% faults and -0.29 (not significant) at 20%; Delhi not significant. The recalibrated edge also costs more on clean Hyderabad data (11.92 vs 11.09). The calibration rule is noisy: the chosen cross-check tolerance was 100 for Delhi, 15 for Hyderabad and 300, 200, 30 and 30 for the four windows (at the two earlier origins the window still contained the inconsistent 2016-2017 data, so the check was effectively off, and the edge still won through its ratio rule).
* **Forecast skill holds up across years.** The Random Forest beats "tomorrow = today" in all four windows, by 7 to 16% RMSE (14.88 vs 17.65, 12.33 vs 14.06, 11.56 vs 12.49, 8.97 vs 10.42), including the lockdown window, where the edge does not hurt (8.97 either way).
* **Sensitivity to the cross-check tolerance (Bengaluru, 20 seeds).** The portable window rule picks a tolerance of 30 at the main cutoff; the adopted value is 50 (30 flags 5 of 500 readings, 1.0%, in the window rule's window, and 5 of 498, 1.004%, in the original one: a knife edge). On the test period tolerance 30 is better by 0.24 [0.19, 0.29] RMSE at 10% faults (Holm p < 0.0001) and 0.22 [0.06, 0.37] at 20% (Wilcoxon 0.013, t-test Holm p 0.10), and by 0.25 with no faults (9.85 vs 10.10). I kept 50 because switching after seeing the test result would be test-informed tuning. The effect (0.2 to 0.25) is 4 to 6 times smaller than the edge's lead over Hampel + cross-check (1.0 to 1.4), so no conclusion depends on this choice.

Caveats: all settings come from one dataset of Indian CPCB data; only the injected faults vary between seeds; faults are synthetic (spikes x3-8); the model and calibration are retrained per window but the faults, thresholds' budgets and methods are the same.

**Which faults does each defence handle?** (`python -m src.fault_types`; `report/assets/fault_types_rmse.csv`, `fault_types_tests.csv`.) One fault type at a time, 10% of messages starting an event, 10 seeds, clean-trained model unless stated. The fault set follows the sensor-fault taxonomy of Ni et al. (outlier/spike, stuck-at, excess noise, calibration drift, data loss), plus the network faults (delay, duplicate), with spikes also on PM10. The augmented model is the AQI+PM2.5-spike variant of the previous section and **never saw noise, drift or PM10 spikes in training**. No-fault RMSE is 10.10.

| Fault | Naive | Edge | Hampel + cross-check | Augmented, no edge | Augmented + edge |
|---|---|---|---|---|---|
| Stuck, 3 readings | 11.98 | 11.98 | 14.58 | 12.37 | 12.36 |
| Stuck, 14 readings | 16.34 | 16.36 | 17.89 | 16.40 | 16.41 |
| Dropout | 10.98 | 10.98 | 10.96 | 11.39 | 11.39 |
| Delay | 10.07 | 10.07 | 10.02 | 10.58 | 10.57 |
| Duplicate | 10.11 | 10.10 | 10.10 | 10.60 | 10.56 |
| Spike x3-8 on AQI | 38.17 | **10.76** | 12.57 | 14.04 | 10.79 |
| Spike x3-8 on PM2.5 | 29.49 | **10.56** | 10.71 | 11.60 | 10.81 |
| Spike x3-8 on PM10 | 13.57 | **10.64** | 10.83 | 14.03 | 11.14 |
| Noise on AQI (sd 20%, 7 readings) | 10.88 | 10.87 | 10.88 | 11.32 | 11.34 |
| Noise on PM2.5 (sd 40%, 7 readings) | 12.15 | 11.06 | 11.12 | 11.29 | 11.05 |
| Drift on AQI (+5% per reading, 14 readings) | 17.10 | 17.10 | 17.05 | 16.85 | 16.85 |
| Drift on PM2.5 (+5% per reading, 14 readings) | 16.52 | 13.18 | 13.24 | 13.34 | 12.47 |
| All seven kinds, 10% | 17.15 | 14.25 | 14.69 | 14.53 | 14.24 |
| All seven kinds, 20% | 21.01 | 16.33 | 16.61 | 17.94 | 16.06 |

* **The edge's large benefit is concentrated in spike faults.** Spikes on AQI, PM2.5 or PM10 take the naive pipeline to 38.2, 29.5 and 13.6; the edge brings all three back to 10.6 to 10.8, close to the no-fault 10.10. The edge also catches PM10 spikes with no cross-check, because its PM10 ratio is tight (calibrated on clean data). A calibrated Hampel filter plus the cross-check is as good on PM2.5 and PM10 and slightly worse on AQI (12.57; the lead of 1.8 is not significant after correction).
* **Stuck sensors and gradual drift on AQI are not fixed by anything tested.** For stuck sensors every setup stays at 12.0 (3 readings) and 16.4 (14 readings): the edge flags them and cannot repair them, and the augmented model does not help either (so the idea that augmentation might beat the edge on stuck sensors is not supported). Hampel + cross-check is worse (14.6 and 17.9): after a run of identical values its MAD collapses to zero and normal readings then look like outliers. For AQI drift every setup is at 17.1 or slightly lower: a bias that grows 5% per reading never looks unusual from one day to the next.
* **Drift on PM2.5 is partly repaired** (16.52 to 13.18), because the cross-check fires once the bias is large enough. Augmentation on top of the edge may help here (12.47 vs 13.18, edge-alone worse by 0.71, Holm p 0.06): the only case where it did.
* **Mild noise barely matters, and nothing repairs it** (AQI noise: 10.88 unrepaired vs 10.10 clean). Dropout costs about 0.9 RMSE points (the fallback), and delay and duplicate cost nothing; none of these has anything to repair.
* **Under the full mix of all seven kinds the three serious defences are indistinguishable.** At 10% faults: naive 17.15, edge 14.25, Hampel + cross-check 14.69, augmented 14.53, augmented + edge 14.24. The edge beats the naive pipeline (-2.90 [-3.95, -1.85], Holm p 0.006), but its differences from Hampel + cross-check (-0.44) and from the augmented model (-0.28 and +0.02) are not significant; at 20% faults the edge's lead over the naive pipeline is -4.68 (not significant after Holm with 10 seeds). About 4 to 6 RMSE points remain, from stuck, drift and dropout, which none of the defences repairs.
* **So the earlier conclusions need this qualification.** The large margins in the main robustness and comparison tables come from spike-dominated fault mixes (the default injector's only value fault is a spike). With stuck sensors and drift in the mix, the edge's advantage over a well-built alternative mostly disappears. Stuck-sensor and drift handling was the open problem the results pointed to; the next subsection tries to address it (AQI drift improves clearly, stuck sensors only a little, joint drift not at all).

Caveats: 10 seeds, and Holm over 56 comparisons, so a Wilcoxon p-value cannot go below 0.11; I report the paired t-test and the number of seeds per comparison. Fault magnitudes (noise sd, drift rate and length) are my choices, taken from the taxonomy's fault names and not from real faulty data.

**Stuck sensors and drift: an extended edge** (`python -m src.calibrate_faults`, `python -m src.stuck_drift`; `report/assets/stuck_drift_rmse.csv`, `stuck_drift_detection.csv`, `stuck_drift_tests.csv`, `edge_recon_tolerance.csv`, `edge_stuck_weights.csv`.) The previous subsection found that nothing repaired stuck sensors or AQI drift. Two additions were built, both **opt-in** (`EdgeProcessor(stuck_fix=True, recon_check=True)`), so every table above is unchanged (the default edge reproduces the fault-type results to within 0.0004). Both settings were fixed from clean training-period data before any fault run (rules below were written into `src/stuck_drift.py` first).

* **AQI check (`recon_check`).** By CPCB's definition the AQI is the highest pollutant sub-index, so it can be rebuilt from the pollutants the same node reports (`src/cpcb.py`, all seven CPCB tables; PM2.5 and PM10 are the particulates). On clean Bengaluru data (2018-01-01 to the cutoff, 507 readings) the reported AQI sits a typical **7.9 above** the rebuilt one. An AQI above rebuilt + 7.9 by more than a tolerance is flagged and replaced by rebuilt + 7.9. Tolerance: the smallest on the grid with at most 1% false flags on that clean window, **50** (0.59% false flags; 40 would give 1.18%). The portable "latest 500 readings" rule also gives 50, so there is no knife edge this time. Only the upward direction is checked, because an AQI below its own pollutants is a different fault (the PM2.5 cross-check already covers PM2.5).
* **Stuck fix (`stuck_fix`).** A frozen sensor repeats the whole previous reading. A reading identical to one of the last 7 in every field (at least 3 non-missing fields, AQI among them) is called frozen. That never happened in clean Bengaluru data and once in 24,824 clean readings over all cities (a Visakhapatnam day in 2020), so detection needs no threshold. The frozen values are replaced by `w * last good value + (1 - w) * mean of the last 14 good values`, with `w` fitted by least squares on clean training data, one weight table for all fields (each scaled by its own mean): 0.59 at 1 day after the last good reading, 0.34, 0.24, 0.19 (4 to 7 days), 0.14 (8 to 14 days). On the training window the blend's AQI error against the true value, in-sample, is 20.1 / 22.8 / 23.9 / 24.2 / 25.0 against 22.5 / 27.3 / 30.1 / 30.4 / 31.8 for keeping the frozen value.

RMSE on the test period (10 seeds, 10% of messages start an event, clean-trained model; no-fault RMSE is 10.10 for all of them):

| Fault | Repair OFF | Edge | Edge + stuck fix | Edge + AQI check | Edge + both |
|---|---|---|---|---|---|
| Stuck, 3 readings | 11.98 | 11.98 | **11.23** | 11.98 | 11.23 |
| Stuck, 7 readings | 14.54 | 14.54 | 13.70 | 14.54 | 13.70 |
| Stuck, 14 readings | 16.34 | 16.36 | 15.93 | 16.43 | 15.99 |
| Drift on AQI (+5% per reading, 14 readings) | 17.10 | 17.10 | 17.10 | **13.28** | 13.28 |
| Drift on AQI, downward (-3% per reading) | 11.39 | 11.34 | 11.34 | 11.34 | 11.34 |
| Drift on PM2.5 (+5% per reading) | 16.52 | 13.18 | 13.18 | 13.18 | 13.18 |
| Drift on AQI and PM2.5 together | 22.32 | 21.57 | 21.57 | 20.21 | 20.21 |
| Spike x3-8 on AQI | 38.17 | 10.76 | 10.76 | 10.18 | 10.18 |
| Default five kinds, 10% / 20% | 17.85 / 22.01 | 10.95 / 11.83 | 10.74 / 11.88 | 10.95 / 11.77 | 10.74 / 11.82 |
| All seven kinds, 10% | 17.15 | 14.25 | 14.18 | 13.80 | 13.72 |
| All seven kinds, 20% | 21.01 | 16.33 | 16.32 | 15.59 | 15.57 |

Share of injected readings flagged (default edge, then with the addition): frozen readings 64% then 95% (3-reading freezes), 84% then 98% (7), 92% then 99% (14); drifting AQI readings 0% then 22.5%; AQI and PM2.5 drifting together 0.5% then 5.4%; PM2.5 drift stays at 4.8% (the existing cross-check).

Paired tests of the additions against the plain edge (Holm-corrected over 18 comparisons; difference negative = the addition helps):

* **AQI drift: clearly helped.** Edge + AQI check minus Edge is **-3.81 [-4.23, -3.40]**, better in 10 of 10 seeds (Holm p < 0.001 paired t, 0.035 Wilcoxon, the smallest value 10 seeds allow here). The error is still well above the clean 10.10: only 22% of drifting readings are flagged, because the bias has to exceed the tolerance of 50 AQI points and a 5%-per-reading drift gets there only late in a 14-reading episode.
* **Stuck sensors: a small gain, honestly weak.** 3 readings: -0.75 [-1.31, -0.19], better in 10 of 10 seeds, significant on the Wilcoxon test (Holm p 0.035) but **not on the paired t-test (Holm p 0.17)**. 7 readings: -0.84 [-1.71, +0.03] and 14 readings: -0.38 [-1.72, +0.97]: not significant. With 14 frozen readings the RMSE is still 15.99 against 10.10 clean. The fix is a better guess, not a repair: the true value of a frozen reading cannot be recovered from the node's own data. Detection of frozen readings rises from 64% to 95% (3 readings), which is a reliable result; the error gain is not.
* **Mixed faults.** All seven kinds: -0.53 [-0.82, -0.23] at 10% (Holm p 0.039) and -0.75 [-1.00, -0.51] at 20% (Holm p 0.001). The default five kinds: no significant change (-0.21 [-0.45, +0.04] at 10%, -0.01 at 20%).
* **No cost on clean data** (10.10 to 10.10, identical).
* **Not handled:** downward AQI drift (nothing changes; the check is one-sided), PM2.5 drift (the earlier cross-check does what it does, 13.18), and **AQI and PM2.5 drifting together** (-1.37 [-1.58, -1.15] but only 5% flagged and RMSE still 20.2): the AQI and its main input rise together, so no check inside one node can tell that from a real rise in pollution. That case would need a neighbouring sensor.
* **A result I did not expect:** the AQI check also improves AQI spikes (-0.58 [-0.87, -0.30], Holm p 0.018 paired t, 0.086 Wilcoxon). I have not confirmed why; a plausible reason is that it catches spikes below the ratio rule's 3x limit.

Caveats. (1) **The AQI drift fault is artificial.** The injector drifts the AQI field on its own while the pollutants stay correct. On a real node the AQI is computed from the pollutant sensors, so a drifting AQI would mean drifting inputs, which the check does not see (the "together" row). The check shows that a corrupted AQI field is detectable from the pollutants, not that real sensor drift is. (2) **It depends on the data's AQI being close to the CPCB formula.** That holds for Bengaluru from 2018 (rebuilt and reported AQI within about 50 for 99% of days) but not in 2016 to 2017 (the same source inconsistency as for the PM2.5 check). A feed whose AQI uses another formula or averaging would need the offset and tolerance recalibrated. (3) The stuck weights were fitted in a period with larger day-to-day swings than the test period (persistence RMSE about 22 on the training window against 11 on the test days), so they probably shrink more than the test period needs; this may be why the stuck gain is small, but I did not test it. (4) One drift rate and length, and a stuck episode that repeats the whole reading, with 10 seeds (other cities and windows: next subsection). (5) Holm over 18 comparisons with 10 seeds makes the Wilcoxon p-value at best 0.035.

Decision rules, fixed before running: the additions stay opt-in whatever the result (the default edge is not changed, so no earlier table needed re-running); an addition counts as helping on a fault only if the paired 95% interval excludes zero; a cost on no-fault data or AQI spikes above +0.10 RMSE would be reported. By those rules: the AQI check helps on AQI drift and AQI-and-PM2.5 drift and the mixed faults; the stuck fix helps only on 3-reading freezes (Wilcoxon) and its other intervals include zero; neither costs anything on clean data.

**Does the extension hold in other cities and years?** (`python -m src.stuck_drift_generalise`; `report/assets/stuck_drift_generalise_rmse.csv`, `stuck_drift_generalise_tests.csv`, `sdg_*_info.json`.) Delhi, Hyderabad and the four rolling Bengaluru windows of the generalisation section, 10 seeds, 10% of messages starting an event. For each setting the AQI-check offset and tolerance and the stuck weights were recalibrated from that city's clean data before the cutoff (rules fixed in the script before running: latest 500 clean readings for the AQI check, the 500 days before the cutoff for the stuck weights). "Transferred" means the Bengaluru settings (offset 7.9, tolerance 50, weights 0.59 to 0.14) used unchanged. The pooled comparison over the four windows (each seed's RMSE averaged over the windows) was planned before running this time. RMSE of the plain edge, then with both additions recalibrated; the interval is the paired difference.

| Setting | No faults | Stuck, 7 readings | AQI drift (+5% per reading) | All seven kinds, 10% |
|---|---|---|---|---|
| Delhi | 35.33 to 35.34 | 61.48 to 59.36 (-2.13 [-9.70, +5.45]) | 40.27 to 37.34 (**-2.93 [-3.68, -2.18]**) | 43.59 to 43.16 (-0.43 [-1.34, +0.48]) |
| Hyderabad | 11.92 to 11.80 | 19.92 to 18.71 (**-1.20 [-2.12, -0.29]**) | 16.43 to 12.41 (**-4.02 [-4.39, -3.65]**) | 17.13 to 16.10 (**-1.03 [-1.23, -0.84]**) |
| Window 2018-07 | 14.88 to 14.88 | 20.27 to 20.23 (-0.03 [-0.07, +0.01]) | 22.62 to 20.07 (**-2.55 [-3.27, -1.83]**) | 20.25 to 20.02 (-0.23 [-0.54, +0.08]) |
| Window 2019-01 | 12.33 to 12.33 | 16.66 to 16.66 (-0.01 [-0.01, 0.00]) | 20.28 to 14.84 (**-5.44 [-6.28, -4.61]**) | 19.68 to 18.84 (**-0.83 [-1.41, -0.25]**) |
| Window 2019-07 | 10.96 to 10.96 | 16.31 to 14.74 (-1.56 [-3.30, +0.17]) | 16.92 to 13.38 (**-3.55 [-3.89, -3.20]**) | 14.09 to 13.32 (**-0.77 [-1.19, -0.34]**) |
| Window 2020-01 | 8.97 to 8.97 | 13.23 to 11.13 (**-2.09 [-2.95, -1.24]**) | 16.67 to 12.00 (**-4.67 [-5.50, -3.83]**) | 14.60 to 14.03 (**-0.57 [-0.81, -0.34]**) |
| **Four windows pooled** | 11.78 to 11.78 | 16.62 to 15.69 (-0.92 [-1.46, -0.39], Holm p 0.12) | 19.12 to 15.07 (**-4.05 [-4.37, -3.73]**, Holm p < 0.001) | 17.15 to 16.55 (**-0.60 [-0.84, -0.36]**, Holm p 0.011) |

* **AQI drift: replicates everywhere.** The interval excludes zero in all six settings and in the pooled windows, better in 10 of 10 seeds each time, for the recalibrated settings (-2.6 to -5.4 per setting) and for the transferred Bengaluru settings (-1.8 to -6.2 across settings). Holm-corrected paired t-tests are significant throughout. The Wilcoxon test cannot show significance here: with 10 seeds and Holm over 56 comparisons its smallest possible p is 0.109.
* **All seven kinds mixed: mostly replicates.** Better in every setting; the interval excludes zero in Hyderabad, three of four windows and the pooled windows (Holm p 0.011), but not in Delhi (-0.43) or the 2018-07 window (-0.23).
* **Stuck sensors: weak again, and the recalibration is unstable.** Gains are -0.9 to -2.1 where they are significant (Hyderabad, window 2020-01, pooled with transferred settings: -1.41, Holm p 0.003), but about zero in windows 2018-07 and 2019-01 and not significant in Delhi (very wide interval: the stuck fault costs Delhi 26 RMSE points). Pooled with recalibrated settings the gain is not significant after Holm (p 0.12). **The recalibrated stuck weights reached their upper limit of 1.0 (no shrinkage, so the frozen value is kept) for every lead of 2 days or more in windows 2018-07 and 2019-01**, which explains those zeros. Those windows' calibration data come from 2016 to 2017, the period with inconsistent source data; I did not test that explanation. The transferred Bengaluru weights did better there (-0.67 and -1.28), so recalibrating the stuck weights per window is not an improvement over using one fixed table.
* **AQI-check settings vary a lot between settings:** offset 12.0 and tolerance 100 in Delhi, 1.9 and 30 in Hyderabad, and offsets -2.4 to 12.6 with tolerances 80, 60, 40, 40 in the four windows. Recalibrating beat the transferred settings on drift in Hyderabad and windows 2019-07 and 2020-01, and lost to them in Delhi and windows 2018-07 and 2019-01, so neither choice is clearly better. The unstable tolerance is the same pattern as the cross-check tolerance in the generalisation section.
* **Cost on clean data:** none with recalibrated settings (Delhi +0.01, Hyderabad -0.12, windows 0.00). **The Bengaluru settings transferred to Delhi cost +0.47 RMSE on clean data** (tolerance 50 is too tight for Delhi's AQI scale and falsely replaces good readings), which exceeds the 0.10 cost threshold set in advance. Transfer to Delhi is therefore not safe without recalibration.
* **By the rules set in advance** (the interval excludes zero in the same direction as in Bengaluru): the AQI check holds in all six settings; the mixed-fault gain holds in four of six (not Delhi, not window 2018-07); the stuck-fix gain holds in Hyderabad and window 2020-01 only (recalibrated), with the caveats above.

Caveats: the same artificial-fault limits as above; 10 seeds; Holm over 56 comparisons; the stuck result depends on the weight table used.

**Edge parameter tuning on validation data** (`python -m src.tune_edge`; `report/assets/tune_edge.csv`). The z-score limit (3) and relative sigma floor (0.25) were set by hand early on, partly while looking at clean data that included the test period (REVIEW.md I-5). They were re-chosen on a validation slice inside the training period (Bengaluru, 2018-09 to 2019-05, with the Random Forest fitted only on earlier data), with the per-field ratios re-calibrated for every setting under the same 1% false-flag budget. Score: mean validation RMSE over spikes on AQI and on AQI or PM2.5, 10% and 20% faults, 10 seeds (101 to 110, used nowhere else). The decision rule was fixed in advance: adopt a different setting only if it gains at least 0.10 and the paired interval excludes zero.

| z limit \ sigma floor | 0.10 | 0.25 | 0.50 |
|---|---|---|---|
| 2.5 | 19.02 | 19.02 | 17.75 |
| 3.0 | 19.02 | **17.75 (current)** | 17.75 |
| 4.0 | 17.75 | 17.75 | 17.75 |

* **Result: the current values stay.** Six of nine settings, including the current one, give the same validation RMSE (17.747 to three decimals; the best, z=4.0 with floor 0.10, is better by 0.001, interval [-0.004, +0.001]). Only the three most sensitive settings are worse (19.02, +1.28 [0.62, 1.93], worse in 9 of 10 seeds), because with a looser detector the 1% budget forces larger ratios and fewer spikes are caught.
* **What that means for the I-5 criticism.** The hand-set values are not critical: they sit on a flat plateau, so it does not matter that they were first chosen while looking at data that included the test period.
* Validation RMSE (17.7) is much higher than test RMSE (10 to 12) because that slice is noisier and the model there is fitted on less data; only the differences between settings are meaningful.

**QoS under simulated packet loss** (3 seeds):

| Packet loss | QoS 0 readings lost | QoS 1 readings lost | QoS 1 transmissions per reading | QoS 1 duplicates |
|---|---|---|---|---|
| 5% | 5.9% | 0% | 1.11 | 5.0% |
| 10% | 10.6% | 0% | 1.22 | 8.9% |
| 20% | 19.5% | 0.1% | 1.51 | 21.6% |

QoS 1 loses almost nothing but costs extra transmissions and duplicates, which the edge node removes. Scored over all test days (lost days use the fallback), QoS 1 stays at RMSE 10.10 while QoS 0 degrades: 10.51 at 5% loss, 10.92 at 10% and 11.42 at 20% (where only 80.5% of days get a model prediction). The packet loss is simulated on the sender (the broker itself never drops anything), so this shows the retry mechanism, not a measured network.

## 4. Design decisions to be ready to explain

* **Calendar target, row-based lags:** the target is AQI exactly one calendar day later (rows before a data gap get no label). The lags are row-based: `lag1` is the previous *available* reading, not strictly yesterday. Bengaluru has a few multi-day gaps (up to 8 days). Row-based lags match what a streaming buffer sees, so training and streaming agree.
* **Purge at the split:** the day before the test period has the first test day's AQI as its answer, so it is removed from training (and likewise at the validation boundaries). Otherwise a training label would come from the test period.
* **Scoring every day:** the robustness and QoS tables score all 401 test days. A day with no prediction gets a persistence fallback; scoring only predicted days made losing data look free.
* **Why the edge spike rule has two conditions:** a plain z-score above 3 falsely flagged about 6% of *clean* readings (real daily AQI is noisy). A reading is now a spike only if it passes the z-score test (using median and MAD, which one old spike cannot distort) **and** is far from the recent median (3x for AQI; 2.5x to 8x for each pollutant, chosen by `src/calibrate_edge.py` so that no field falsely flags more than 1% of clean training-period readings). On clean training data this flags 0.67% of AQI readings. An earlier version compared new values with its own repaired history and froze after a genuine level change; judging against raw history fixed that.
* **How the edge node differs from the spec (iotell.md section 2.5), and why:**
  * *Anomaly test:* the spec says "z-score > 3 against the recent mean". The edge uses median and MAD instead of mean and standard deviation, plus a ratio test (see above). One old spike inflates the mean and standard deviation so much that the next spike passes, but the median and MAD barely move.
  * *Repair:* the spec allows "last valid value or linear interpolation". The edge always uses the last valid value. Interpolating a reading needs the *next* reading, so the edge would have to hold every prediction back by a day. For a next-day forecast that delay costs more than the small accuracy gain.
  * *Missing days* are not filled in. The model's lags are row-based (the previous available reading), so inventing a reading for a lost day would make streaming disagree with training.
  * *Stuck sensors* are flagged, not repaired: a frozen value looks like a real calm day, and there is no way to know the true value.
* **Fault rate definition:** `rate` is the share of messages that start a fault event, with the type chosen from five at random. Applying each type independently at 20% would corrupt about two-thirds of messages.
* **Prediction range uses Bengaluru validation residuals only.** Pooled residuals (including Delhi) gave a useless range of about +-42.
* **Robustness experiment runs in-process** with the same classes the MQTT nodes use. One real-broker test confirms identical predictions at 0% faults.
* **Cloud:** there is no cloud platform. The cloud role is a separate process that only talks through the broker; connection settings come from environment variables, so a hosted broker needs no code change.

## 5. Limitations (state these honestly)

* **Simulated sensors:** replayed historical CSV, not hardware. Faults are synthetic approximations, and the packet loss in the QoS experiment is a model, not a measured network.
* **Edge repair works mainly for gross spike faults.** The default edge does not repair stuck sensors or drift. The opt-in extension (section 3) repairs AQI drift partly (17.10 to 13.28 against 10.10 clean), improves stuck sensors only slightly (3 readings 11.98 to 11.23; longer freezes not significantly), and cannot see downward drift or AQI and PM2.5 drifting together; in Delhi the edge costs about 2 RMSE points on clean data and is not significantly better than doing nothing at 10% faults.  Thresholds were set on clean training-period data, not on the faulty runs. AQI spikes below about 3x and PM2.5 spikes below about 1.5x mostly get through (see the severity table). Stuck sensors are flagged and, with the opt-in extension, replaced by an estimate, which is a better guess and not a repair. The main robustness table uses x3-8 AQI spikes, which is the regime where repair works best.
* **No weather data** (wind, rain, humidity); `month` is only a seasonal proxy.
* **Data ends in 2020:** the 2026 live reading is a plausibility check, not an accuracy test.
* **COVID-19 shift:** the lockdown period behaves unlike the training years (lower, calmer AQI).
* **Scale mismatch:** aqicn.org uses the US EPA AQI scale; CPCB differs. aqicn gives PM2.5 only as a sub-index, so the live concentration (about 50 ug/m3) is converted back and is an estimate.
* **Small Bengaluru sample** (1,895 usable rows) and city-level AQI hides neighbourhood differences.
* **Weak gain over persistence** (about 12% RMSE at 1 day, none useful at 7 days), a prediction range that is too wide (93% coverage), and a health-category metric that is uninformative because the test set contains no Poor-or-worse days.
* **DL models** were trained with early stopping on a slice of the training dates (so slightly less training data than the RF) and are seed-sensitive.
* **Only the built-in `amqtt` broker was tested;** Mosquitto should work (same protocol and port) but was not run here.

## 5b. Related work and novelty (search notes)

**Superseded by `report/LITERATURE.md` (2026-12-01)**, a targeted review in which two papers were read in full and two in large part. It confirms the points below and adds: sustained offset and drift are also the weak spot of every detector in a 2026 test on real low-cost CO stations (best recall about 27%); real fault prevalence ranges from under 0.01% to about 20% of samples; and no source read checks a reported AQI against one recomputed from the node's own pollutants. It is still not a systematic review. The notes below are the first, snippet-only pass.

Four web searches were made on 2026-11-29. **They returned snippets only, were not exhaustive, and the papers must be read in full before anything is cited from them.** What they did and did not show:

* **Fault taxonomy.** The standard reference is Ni et al., "Sensor Network Data Fault Types", ACM Transactions on Sensor Networks (2009): outlier/spike, stuck-at, excess noise, and calibration errors (offset, gain, drift). The fault injector's noise and drift kinds and the fault-type breakdown follow it. [Sensor Network Data Fault Types](https://www.academia.edu/70745981/Sensor_Network_Data_Fault_Types)
* **Hampel and similar filters are a standard cleaning step for IoT sensor data** and are described as cheap enough for edge nodes, which is why a calibrated Hampel filter is the baseline here. [Comparison of outlier detection approaches in a Smart Cities sensor data context](https://ouci.dntb.gov.ua/works/40Z5Vpo9), [2026 Electronics paper on interpretable outlier methods](https://repositorio.ensinolusofona.pt/bitstream/10437.1/14870/1/electronics-15-01840.pdf)
* **Consistency checks between sensors exist** for low-cost particulate networks (range, flat-line and spatio-temporal outlier tests). These compare sensors across a network, and a recent preprint (not peer reviewed) notes that telling real smoke events from faults is hard. [FILTER framework, EGU 2026 abstract](https://meetingorganizer.copernicus.org/EGU26/EGU26-9353.html?pdf), [2026 preprint on rule-based outlier detection in PM2.5 networks](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1273/)
* **What was not found.** No search result described the rule used here (a pollutant's sub-index cannot exceed the reported AQI, because the AQI is the maximum sub-index), and none tested an AQI forecaster under injected sensor faults inside an edge pipeline. Related AQI-forecasting work covers missing data, imputation and edge deployment of lightweight models. [AQFusionNet](https://arxiv.org/html/2509.00353v1), [Machine Learning for Urban Air Quality Analytics: A Survey](https://arxiv.org/pdf/2310.09620)
* **What that does and does not support.** Not finding a rule in four searches does not show it is new, since consistency checks within a derived index are a natural idea. The accurate claim is: "a within-index consistency check was effective here; we did not find it described in the sources we searched". A systematic review (Google Scholar, IEEE Xplore, Scopus, with Ni et al. 2009 read in full) is still needed before claiming novelty; a targeted one is in LITERATURE.md.

## 6. Final checklist (iotell.md / BUILD_PLAN.md section 5)

- [x] Target is `AQI_next` (per-city shift), no leakage (`tests/test_features.py`)
- [x] All lag/rolling/fill operations grouped by `City`
- [x] Chronological split, no shuffle
- [x] Persistence baseline reported
- [x] Metrics on Bengaluru test rows only
- [x] Pooled vs Bengaluru-only table filled
- [x] Training and streaming share the same feature code (exact-match test)
- [x] Closed-loop MQTT demo works with no faults (`python -m src.run_demo`, plus the broker test)
- [x] Robustness table filled (with plots; seeded and reproducible)
- [x] COVID with/without 2020 analysis done
- [x] Live aqicn reading saved with timestamp, station and source; scale difference noted
- [x] README with reproducible run commands
- [x] Limitations section written (section 5 above)
- [ ] **You can explain every viva answer in your own words.** This one is yours: section 4 is the list to rehearse.
