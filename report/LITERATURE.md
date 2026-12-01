# Literature review: fault-tolerant air-quality forecasting (working draft)

Prepared 2026-12-01. This replaces the snippet-only search notes of RESULTS.md section 5b. It is a **targeted review, not a systematic one**: nine web searches (generic topic queries; four earlier snippet-only ones and five for this draft) and four sources read in full or in large part. It has no access to IEEE Xplore, Scopus or Google Scholar, so it will miss paywalled and older work. Where I only saw a search snippet I say so, and nothing from a snippet-only source is relied on.

## 1. What was read, and how closely

| Source | How read |
|---|---|
| Beltran, Fernandez-Garcia, Santa (2026), *Outlier Detection in Low-Cost Air Quality Sensor Networks: Distinguishing Sensor Errors from Environmental Events*, DATA 2026 (15th Int. Conf. on Data Science, Technology and Applications) | **Full text** (12 pages) |
| Sharma, Golubchik, Govindan (2010), *Sensor Faults: Detection Methods and Prevalence in Real-World Datasets*, ACM Transactions on Sensor Networks | **Author preprint, 33 of 34 pages** (the journal header is a placeholder, so volume and pages are unverified) |
| Kim, Moon (2025), *Machine Learning-Based Quality Control for Low-Cost Air Quality Monitoring: A Comprehensive Review of the Past Decade*, Atmosphere 16(10):1136 | **First 100,000 of 122,718 characters** of the HTML page |
| Alvarado-Alcon, Asorey-Cacheda, Garcia-Haro, Garcia, Garcia-Sanchez (2026), *Citywide Air Quality Forecasting over Sparse Sensor Networks: Cross-Location Generalization and Deep Learning Reliability Under Missing Data*, J. Sensor and Actuator Networks 15(4):52 | **First 100,000 of 157,251 characters** of the HTML page |
| Ni, Ramanathan, Hajj Chehade, Balzano, Nair, Zahedi, Pottie, Hansen, Srivastava (2009), *Sensor Network Data Fault Types*, ACM Transactions on Sensor Networks 5(3) | **Not read** (the full-text pages returned 403 or empty). Authors and venue are confirmed from library records; the fault list below comes from secondary summaries and from Sharma et al., who build on it. |
| CurrentSense (Microsoft Research), AIrSense, PARAAD, CGLU-BNF, DeepSIP, a sensor-agnostic spatio-temporal forecasting framework, analytic-redundancy patents and dissertations | **Search snippets only.** Mentioned for context; not relied on. |

## 2. Fault types and how common they are

* **Taxonomy.** Ni et al. (2009) is the standard reference for data fault types (outlier, stuck-at, excess noise, calibration offset / gain / drift); the injector's kinds follow it. Sharma et al. (2010) study three of them on real deployments and name them **SHORT** (a sharp single-sample change), **NOISE** (raised variance over several samples) and **CONSTANT** (the sensor reports a constant value, "either very high or very low compared to the normal sensor readings").
* **Prevalence varies enormously.** In Sharma et al.'s four real datasets, "in a six months-long dataset, less than 0.01% of the samples are affected by faults, while in another 3-month long dataset, close to 20% of the samples are affected"; in one dataset 15 to 35% of samples were affected by NOISE and CONSTANT faults on different nodes, and SHORT faults occurred "once in about two days" in one dataset. Faults showed no spatial or temporal correlation.
* **What this means for this project.** The fault rates used here (5 to 20% of messages starting an event) are inside the range seen in real data, but they are my choices and the real range is far wider. Two differences matter: Sharma et al.'s CONSTANT fault is a constant *anomalous* value, whereas the injector's stuck fault repeats the last true reading, which is easier to detect and a kinder fault than theirs; and real faults are not independent draws at a fixed rate.

## 3. Detection methods

* **Four families** (Sharma et al.): rule-based, estimation (using correlations with other sensors), time-series, and learning-based. Their verdict: "rule-based methods can be highly accurate, but their accuracy depends critically on the choice of parameters"; time-series methods "incur more false positives". This project's edge is rule-based, and its parameter-sensitivity result (validation RMSE on a flat plateau for six of nine settings, RESULTS.md section 3) is consistent with, and a partial answer to, that warning, for the one dataset tested.
* **Hampel and simple statistics.** Beltran et al. (2026) test IQR, a modified z-score and the Hampel filter at four window sizes (plus Isolation Forest, LOF and Prophet-based methods) on 23 low-cost CO stations. Classical methods "flag 14 to 17% of morning peak data as outliers" (rush-hour pollution looks like a spike), except the shortest Hampel window. The calibrated Hampel baseline used here is therefore a fair standard filter, and that paper supports the concern behind the PM2.5 and AQI cross-checks: a spike test alone cannot separate a sensor error from a real pollution episode.
* **Sustained offset and drift are hard for everyone.** In Beltran et al.'s Monte Carlo test, "no method exceeds 52% sensor error recall without also flagging over 8% of environmental events", and "the best detectors (Hampel W=24 and PrCI-95) catch barely 27% of injected offsets", the shortest Hampel window just 1.1% because it absorbs the shift into its baseline. That agrees in kind with the results here (a calibrated Hampel filter does nothing for drift; the best check recovers 22% of drifting AQI readings), though the settings differ (hourly CO against daily AQI, a 4-hour offset against a 14-day ramp), so the percentages cannot be compared directly.
* **Cross-sensor checks.** The review of Kim and Moon (2025) describes correlation-based quality control, "inter-sensor correlation" monitored over sliding windows, "buddy checks" between neighbouring stations, and a persistency check "ensuring a minimum variability" as standard practice. All of these need either neighbours or a variability rule.

## 4. Redundancy inside one node

The checks added here compare a reported value with one derived from the node's own other readings: a PM2.5 sub-index cannot exceed the reported AQI, and the AQI can be rebuilt from the pollutants (CPCB formula).

* This is an instance of **analytic redundancy**, an old idea in control engineering (monitoring related signals instead of duplicating hardware; searched, snippet level). It is **not new as a concept**.
* In the air-quality literature actually read, I found **no** method that checks a reported AQI against one recomputed from the node's own pollutant readings. Kim and Moon's review says nothing about AQI computation, and their closest items are co-pollutant models used for calibration and a variational-autoencoder plus random-forest hybrid. Beltran et al. use single-pollutant data (CO only).
* What can be said honestly: "applying a within-index consistency check to a CPCB AQI feed was effective in this dataset; I did not find it described in the sources I read". That is a statement about my search, not about the field.
* A limit the idea inherits from analytic redundancy: it fails when the reported value and its inputs are corrupted together (the "AQI and PM2.5 drifting together" case), and it assumes the source computes the AQI with the same formula (true of this dataset from 2018, not in 2016 to 2017).

## 5. Forecasting with faulty or missing data

* Alvarado-Alcon et al. (2026) forecast pollutants in Madrid and Cali. Their key findings: imputation often hurt accuracy ("data quality is more critical than data quantity", up to a 74.3% RMSE rise for the worst case), a model trained across stations stayed fairly robust to randomly replaced inputs (about 0.6% RMSE per 10% of inputs in Madrid), and "the framework is robust to random missingness but not to structured outages". They **did not inject spikes, stuck values or drift**; they removed implausible values and excluded malfunction periods.
* Kim and Moon's review (portion read) reports no work that "evaluates how forecasting accuracy changes under injected sensor faults", and says "the scarcity of representative fault data and the reliance on synthetic anomalies raise concerns" about unanticipated failures. The same limitation applies to this project.
* Search snippets (not read) mention imputation-free Bayesian forecasters and a spatio-temporal framework that needs at least three working measurements. They are related but test missing data, not injected faults.
* **How this relates to my results.** The finding that imputation can hurt matches my small gain from the stuck-sensor stand-in. A forecaster that tolerates random missing inputs is a different thing from one fed corrupted-but-present values, which is the case this project tests.

## 6. Where this project sits

* **Not new:** fault taxonomies, Hampel filtering, injecting synthetic faults for evaluation (Beltran et al. use the same Monte Carlo idea), analytic redundancy, edge pre-processing.
* **What I did not find elsewhere** in the sources read: an end-to-end measurement of how an *AQI forecaster's error* changes under injected faults passing through an MQTT edge pipeline, with the edge compared against a standard filter and against fault-augmented training using paired tests over seeds; and the within-AQI consistency checks. This is a modest contribution. The limits are in RESULTS.md section 5: synthetic faults, one main city, no real faulty data, an unsystematic search.
* **Positioning that the evidence supports:** a careful case study, with negative results (stuck sensors and drift are largely unrepaired; the AQI forecast gains little over persistence), not a new method.

## 7. What this review does not do

* It is not systematic: no protocol, no database search, no screening count.
* Paywalled or unreachable sources were not read (Ni et al. 2009 in full; IEEE and Elsevier articles).
* Two of the four sources were read only in part (the unread parts are the later sections of long HTML pages).
* Quotes were checked against the extracted text of the two PDFs and the fetched pages, but figures and tables inside the PDFs were not inspected.
* Before any submission: search Google Scholar, IEEE Xplore and Scopus for "AQI forecasting + fault injection", "edge data validation + air quality", "CPCB AQI recomputation + quality control", and read Ni et al. 2009 in full.

## References

1. K. Ni et al., *Sensor Network Data Fault Types*, ACM Trans. Sensor Networks 5(3), 2009. [library record](https://escholarship.org/uc/item/1rb4285n), [DOI 10.1145/1525856.1525863 (as given by the search listing; not checked)](https://doi.org/10.1145/1525856.1525863)
2. A. B. Sharma, L. Golubchik, R. Govindan, *Sensor Faults: Detection Methods and Prevalence in Real-World Datasets*, ACM Trans. Sensor Networks, 2010. [author PDF](https://qed.usc.edu/papers/SharmaGG10.pdf)
3. V. Beltran, D. Fernandez-Garcia, J. Santa, *Outlier Detection in Low-Cost Air Quality Sensor Networks: Distinguishing Sensor Errors from Environmental Events*, DATA 2026. [PDF](https://www.scitepress.org/Papers/2026/150729/150729.pdf)
4. Y.-H. Kim, S.-H. Moon, *Machine Learning-Based Quality Control for Low-Cost Air Quality Monitoring: A Comprehensive Review of the Past Decade*, Atmosphere 16(10):1136, 2025. [link](https://www.mdpi.com/2073-4433/16/10/1136)
5. F.-J. Alvarado-Alcon et al., *Citywide Air Quality Forecasting over Sparse Sensor Networks: Cross-Location Generalization and Deep Learning Reliability Under Missing Data*, J. Sens. Actuator Netw. 15(4):52, 2026. [link](https://www.mdpi.com/2224-2708/15/4/52)
6. Snippet-level only: [CurrentSense, Microsoft Research](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/01/CurrentSense.pdf); [Bayesian forecasting with incomplete data, arXiv 2511.02175](https://arxiv.org/abs/2511.02175); [Machine Learning for Urban Air Quality Analytics: A Survey, arXiv 2310.09620](https://arxiv.org/abs/2310.09620); [probabilistic sensor validation, arXiv 1302.3585](https://arxiv.org/abs/1302.3585).
