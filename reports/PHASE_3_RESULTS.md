# Phase 3 Results — Feature Pipeline, Chronological Validation & Model Benchmarking

> **Scope:** Feature engineering, chronological validation, model/loss/target/schema benchmarking, and error analysis on `train-test.csv` (Jan–Oct 2025). Original CSVs were preserved untouched, no November–December data entered training, no missing December features were fabricated, and no final submission predictions were generated.

---

## 1. Feature Engineering Decisions

All preprocessing and feature generation steps are encapsulated in an `sklearn`-compatible `Pipeline` ([src/preprocessing.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/preprocessing.py), [src/feature_engineering.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/feature_engineering.py)), with every stateful transformation fitted strictly on the training partition:

- **Coordinate Lookup Imputation (`CityCoordinateLookupImputer`):** Learns a deterministic `city -> (lat, lon)` median lookup from the training partition only. Existing coordinates (including the 8 unseen validation cities in `validation.csv`) are preserved untouched, while missing coordinates (such as in `december-chart-inputs.csv` for `Lexington` and `Fort Wayne`) are populated deterministically from the training lookup.
- **Weight Cleaning & Imputation (`WeightCleanerImputer`):** Applies `abs(weight)` to correct the sign-flip artifact identified in Phase 2 (`weight < 0` in 0.608% of training loads), records `weight_is_missing` prior to imputation, and imputes missing values using the training-partition median grouped by `equipment`.
- **Core Features (42 encoded columns in Shared Schema):**
  - **Load & Distance:** `distance`, `log_distance` (`log(clip(distance, 1.0))`), `weight_abs`, `weight_is_missing`.
  - **Geospatial & Routing:** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `haversine_miles`, `circuity_ratio` (`distance / clip(haversine_miles, 1.0)`), `dist_diff` (`distance - haversine_miles`), `bearing_sin`, `bearing_cos`.
  - **Calendar & Cyclical:** `month`, `day_of_week`, `is_weekend`, `day_of_year`, plus sine/cosine pairs (`month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`).
  - **One-Hot Categoricals (`OneHotEncoder(handle_unknown="ignore")`):** `equipment` (3), `pickup_region` (7), `delivery_region` (7). Raw `pickup`/`delivery` city names and `load_id` are excluded so models generalize cleanly to unseen cities.
- **Conditional Market Features (45 encoded columns in Full Schema):** Adds `market_index` (median-imputed on train), `market_index_is_missing`, and `quote_signal`.
- **Cross-Dataset Verification:** Verified that the fitted `shared` pipeline produces identical 42-column feature matrices with `0` NaNs across `train-test.csv`, `validation.csv`, and `december-chart-inputs.csv`.

---

## 2. Validation Methodology

Implemented in [src/validation.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/validation.py) and [src/evaluate.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/evaluate.py):

- **Expanding-Window Chronological Splits:**
  - **Split A (`sep_2025`):** Train **Jan–Aug 2025** (38,477 rows) → Validate **Sep 2025** (4,670 rows). Tests robustness across the sharp late-summer `market_index` drop (`1.30` in May → `0.89` in Sep).
  - **Split B (`oct_2025`):** Train **Jan–Sep 2025** (43,147 rows) → Validate **Oct 2025** (4,853 rows). Tests 1-month-ahead forecasting in the low `market_index` regime (`0.96`) closest to Nov–Dec (`0.92–0.93`).
- **Leakage Guards:** Assertions enforce `max(train_date) < min(val_date)`, zero `load_id` overlap, and no Nov–Dec dates. Random splitting was avoided because it leaks same-week market regimes.
- **Canonical Metrics:** Every experiment computes **MAE, RMSE, MAPE, WAPE, and R²** identically on both `posted_rate` ($) and `rate_per_mile` ($/mi), plus `min_pred_rate` and `n_nonpositive_rate`. Because Spotter's official evaluation metric is undisclosed, local metrics are used solely for disciplined relative comparison rather than treated as the hidden test score.

---

## 3. Target Formulation Comparison

Three target formulations were benchmarked across identical splits (`posted_rate`, `rate_per_mile = posted_rate / distance`, and `log_rate_per_mile = log(posted_rate / distance)` inverted via `exp(pred) * distance`):

| Target Formulation | Mean Rate MAE (Shared, GBDT Avg by Loss) | Best Model + Loss (Shared) | Best Mean Rate MAE | Best Mean Rate RMSE | Best Mean Rate WAPE | Best Mean Rate R² | Min Pred Rate ($) |
|---|---|---|---:|---:|---:|---:|---:|
| `log_rate_per_mile` | L1: **$107.93** \| L2: **$157.41** | XGBoost + L1 | **$107.04** | **$631.18** | **4.475%** | **0.82883** | $186.22 |
| `rate_per_mile` | L1: **$107.82** \| L2: **$200.93** | XGBoost + L1 | **$107.25** | **$631.50** | **4.484%** | **0.82866** | $187.35 |
| `posted_rate` | L1: **$107.99** \| L2: **$208.50** | XGBoost + L1 | **$107.52** | **$631.59** | **4.494%** | **0.82861** | $185.35 |

- **Key Finding:** Under `squared_error`, `log_rate_per_mile` dramatically outperforms both `rate_per_mile` and `posted_rate` (`$157.41` vs `$200.93` and `$208.50` mean MAE), because the log transform compresses extreme right-tail rate spikes (`rpm > $5/mi`). Under `absolute_error`, all three converge tightly around **$107–$108 MAE**, with `log_rate_per_mile` achieving the best overall mean `rate_MAE` (**$107.04**), `rate_RMSE` (**$631.18**), `rate_WAPE` (**4.475%**), and `rate_R²` (**0.82883**).
- **Positivity Guarantee:** All 104 runs produced `0` non-positive predictions (`min_pred_rate >= $126.25`), and `log_rate_per_mile` **mathematically guarantees strictly positive predictions** (`exp(pred) * distance > 0`) for any unseen input without arbitrary post-hoc clipping.

---

## 4. Model Comparison

Evaluated `LightGBM`, `XGBoost`, `HistGradientBoosting`, and `RandomForest` (baseline). `CatBoost` was checked via `importlib.util.find_spec("catboost")` and found unavailable in this Python 3.13 environment.

Top configurations from [outputs/model_comparison.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/model_comparison.csv) (averaged across Sep & Oct 2025):

| Rank | Model | Target | Schema | Loss | Mean Rate MAE | Mean Rate RMSE | Mean Rate MAPE | Mean Rate WAPE | Mean Rate R² | Mean RPM MAE | Fit Time (s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **XGBoost** | `log_rate_per_mile` | `shared` | `absolute_error` | **$107.04** | **$631.18** | 4.682% | **4.475%** | **0.82883** | $0.1020 | 3.28 |
| 2 | **XGBoost** | `rate_per_mile` | `shared` | `absolute_error` | **$107.25** | $631.50 | 4.688% | 4.484% | 0.82866 | $0.1020 | 3.54 |
| 3 | **HistGradientBoosting** | `rate_per_mile` | `shared` | `absolute_error` | **$107.28** | $631.71 | **4.675%** | 4.485% | 0.82855 | **$0.1017** | 9.25 |
| 4 | **XGBoost** | `posted_rate` | `shared` | `absolute_error` | $107.52 | $631.59 | 4.783% | 4.494% | 0.82861 | $0.1046 | 3.52 |
| 5 | **HistGradientBoosting** | `log_rate_per_mile` | `shared` | `absolute_error` | $107.82 | $631.95 | 4.701% | 4.507% | 0.82842 | $0.1024 | 8.35 |
| 7 | **LightGBM** | `posted_rate` | `shared` | `absolute_error` | $108.60 | $631.85 | 4.832% | 4.540% | 0.82847 | $0.1056 | 3.38 |
| 9 | **LightGBM** | `log_rate_per_mile` | `shared` | `absolute_error` | $108.93 | $631.35 | 4.758% | 4.553% | 0.82875 | $0.1036 | 3.29 |
| 11 | **LightGBM** | `posted_rate` | `shared` | `huber` | $109.28 | $631.46 | 4.920% | 4.568% | 0.82868 | $0.1078 | 2.75 |
| 12 | **LightGBM** | `posted_rate` | `full` | `huber` | $109.61 | $632.65 | 4.721% | 4.581% | 0.82804 | $0.1026 | 2.54 |
| 32 | **RandomForest** (baseline) | `rate_per_mile` | `shared` | `squared_error` | $145.39 | $639.32 | 6.526% | 6.081% | 0.82436 | $0.1404 | 7.55 |

All three GBDT families with L1 loss outperform the `RandomForest` baseline by **~$38 MAE** (**26% reduction**) and train in **~3.3s** (`XGBoost`/`LightGBM`) vs **~7.5–9.2s** (`RandomForest`/`HistGradientBoosting`).

![Phase 3 Benchmark Summary](../outputs/phase3_benchmark_summary.png)

---

## 5. Shared Schema vs Full Schema Comparison

Every single one of the **top 11** overall models uses the **Shared Schema** (excluding `market_index` and `quote_signal`):

| Schema | Best Model Configuration | Sep 2025 MAE | Oct 2025 MAE | Mean MAE | Mean RMSE | Mean WAPE | Mean R² |
|---|---|---:|---:|---:|---:|---:|---:|
| **Shared** | `XGBoost \| log_rate_per_mile \| absolute_error` | **$103.50** | **$110.58** | **$107.04** | **$631.18** | **4.475%** | **0.82883** |
| **Full** | `LightGBM \| posted_rate \| huber` | $108.17 | $111.04 | $109.61 | $632.65 | 4.581% | 0.82804 |
| **Full** (same XGB L1) | `XGBoost \| log_rate_per_mile \| absolute_error` | $106.16 | $136.73 | $121.45 | $635.15 | 5.079% | 0.82665 |

- **Why Full Schema Underperforms Out-of-Time:** Feature importance inspection ([outputs/top_candidate_feature_importance.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/top_candidate_feature_importance.csv)) shows that `best_full` (`LightGBM`) splits heavily on `quote_signal` (**5,779 splits**, #1 overall) and `market_index` (**2,790 splits**, #4 overall), even though Phase 2 showed weak correlation (`r = 0.098` for `quote_signal`) and severe non-stationarity (`market_index` drops from `1.30` in May to `0.89` in Sep and `0.96` in Oct). Fitting trees to these noisy/regime-shifted signals degrades out-of-time generalization, particularly in October (`$136.73` vs `$110.58` for `XGBoost L1`).
- **Strategic Decision:** The **Shared Schema** simultaneously delivers **superior validation accuracy** on both chronological splits AND **100% schema compatibility** with `december-chart-inputs.csv` without fabricating or imputing missing market features.

---

## 6. Loss Function Comparison

Within the `shared` schema (averaging `LightGBM`, `XGBoost`, and `HistGradientBoosting` where supported):

- **`absolute_error` (L1):** Mean MAE **$107.82–$107.99**, Mean RMSE **$631.49–$631.74**, Mean R² **0.8285–0.8287**.
- **`huber` (LightGBM & XGBoost):** Mean MAE **$111.97–$113.64**, Mean RMSE **$631.40–$632.29**, Mean R² **0.8282–0.8287**.
- **`squared_error` (L2):** Mean MAE **$157.41** (`log_rate_per_mile`) / **$200.93** (`rate_per_mile`) / **$208.50** (`posted_rate`), Mean RMSE **$642.67–$671.24**, Mean R² **0.8062–0.8225**.

**Takeaway:** Standard squared-error loss severely overfits the ~1.5% extreme rate anomalies (`rpm > $5/mi` and `rpm < $1/mi`), inflating **both MAE (nearly 2×) and RMSE**. Robust losses (`absolute_error` and `huber`) shield tree leaf estimates from those isolated spikes, with `absolute_error` consistently leading on MAE, WAPE, and RMSE. *(Technical note: `XGBoost` `reg:pseudohubererror` initially diverged when using default `base_score=0.5`; initializing `base_score=median(y_train)` resolved the Hessian step instability cleanly.)*

---

## 7. Error Analysis (`XGBoost | log_rate_per_mile | shared | absolute_error`)

Detailed diagnostics saved in [outputs/error_analysis/best_shared_oct_2025/](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/error_analysis/best_shared_oct_2025/error_by_equipment.csv) and [outputs/error_analysis/best_shared_sep_2025/](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/error_analysis/best_shared_sep_2025/error_by_equipment.csv).

![Actual vs Predicted (Oct 2025)](../outputs/error_analysis/best_shared_oct_2025/01_actual_vs_predicted.png)
![Residual Distribution (Oct 2025)](../outputs/error_analysis/best_shared_oct_2025/02_residual_distribution.png)
![Error by Slices (Oct 2025)](../outputs/error_analysis/best_shared_oct_2025/03_error_by_slices.png)

- **Normal Loads vs Extreme Outliers (`error_by_rpm_bucket.csv`, Oct 2025):**
  - On the **98.37%** normal loads (`1.0 <= rpm <= 3.5`, 4,774 of 4,853 rows), accuracy is remarkably tight:
    - `1.0–2.0 $/mi` (1,103 rows): MAE **$71.43**, RMSE **$107.16**, MAPE **1.99%**, R² **0.9910**.
    - `2.0–2.5 $/mi` (3,036 rows): MAE **$48.98**, RMSE **$68.79**, MAPE **2.19%**, R² **0.9965**.
    - `2.5–3.5 $/mi` (635 rows): MAE **$18.96**, RMSE **$25.20**, MAPE **2.33%**, R² **0.9966**.
  - Nearly all squared error originates from **79 isolated outlier loads (1.63%)**:
    - `rpm < 1.0` (40 rows, 0.82%): actual mean **$592.56** vs pred mean **$2,215.62** (MAE **$1,623.06**, 100% overpredicted).
    - `rpm > 5.0` (38 rows, 0.78%): actual mean **$8,365.27** vs pred mean **$2,384.83** (MAE **$5,980.45**, RMSE **$6,944.94**, 100% underpredicted).
    - `3.5–5.0` (1 row): actual **$8,592.93** vs pred **$3,634.56** (error **-$4,958.37**).
  - Top-25 worst errors ([extreme_errors_top25.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/error_analysis/best_shared_oct_2025/extreme_errors_top25.csv)) are exclusively unexplainable `$4.06–$12.17/mi` spot anomalies (e.g., `TR-043540`: 1,893 mi Dry Van at `$17,514.11` = `$9.25/mi` vs predicted `$3,632.06` = `$1.92/mi`) with completely normal `weight`, `market_index`, and `quote_signal`.
- **Underprediction vs Overprediction Bias Shift:**
  - **Sep 2025:** **75.27%** underprediction (median bias `-$28.69` in `2.0–2.5` bucket), because Jan–Aug training includes lower Q1 rates.
  - **Oct 2025:** **62.60%** overprediction (median bias `+$15.14` in `2.0–2.5` bucket), driven by Q2 peak rates (`May–Jun`) sitting in the training window while Oct cooled slightly.
- **Equipment Breakdown (Oct 2025):** `Dry Van` MAE **$90.73** (WAPE **4.05%**, median bias `-$5.32`), `Reefer` MAE **$126.36** (WAPE **4.75%**, median bias `+$32.83`), `Flatbed` MAE **$149.50** (WAPE **6.15%**, median bias `+$71.10`).
- **Distance Breakdown (Oct 2025):** Dollar MAE scales smoothly with haul length (`<=250 mi`: **$27.08** → `>2000 mi`: **$219.90**), while relative WAPE stays stable between **4.45%** (`500–1000 mi`) and **5.71%** (`<=250 mi`).

---

## 8. Recommended Final Model

**Recommended Candidate:** **`XGBoost`** (`objective="reg:absoluteerror"`, `n_estimators=600`, `learning_rate=0.05`, `max_depth=7`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `seed=42`) trained on **`log_rate_per_mile`** (`log(posted_rate / distance)`) with the **Shared Schema** (42 features):

1. **Best Overall Chronological Performance:** Ranks #1 on mean Rate MAE (**$107.04**), mean Rate RMSE (**$631.18**), mean Rate WAPE (**4.475%**), and mean Rate R² (**0.82883**) across Sep & Oct 2025.
2. **Mathematically Guaranteed Positivity:** `exp(pred) * distance > 0` strictly for all finite inputs with zero post-hoc clipping.
3. **Outlier Resilience:** L1 loss in log-RPM space prevents the ~1.5% isolated target spikes from distorting predictions on the 98.4% normal market loads (where MAPE is ~2.0–2.3%).
4. **Unified Deployment Schema:** Identical 42-feature pipeline applies cleanly to `train-test.csv`, `validation.csv` (including all 8 unseen cities via geospatial features), and `december-chart-inputs.csv` without fabricating `market_index` or `quote_signal`.

*(Close runner-up / ensemble candidate for Phase 4 if desired: `HistGradientBoosting` or `LightGBM` with `shared` + `absolute_error` on `rate_per_mile` / `log_rate_per_mile`.)*

---

## 9. Known Limitations

1. **Single-Year Seasonality (Jan–Oct 2025):** Training data contains no prior Nov–Dec observations, so late-Q4 holiday demand dynamics (Thanksgiving / Christmas) cannot be directly learned by `month`/`day_of_year` features.
2. **Unpredictable Tail Anomalies (~1.6%):** Isolated loads with `rpm > $5/mi` or `rpm < $1/mi` lack distinguishing observed features and cap overall R² at ~0.83 and RMSE at ~$631 regardless of model family.
3. **Undisclosed Official Metric:** Spotter's hidden validation scoring metric is unknown; if the true metric heavily penalizes squared error on extreme spikes, L1-trained models still beat L2-trained models on RMSE locally (`$631.18` vs `$645–$681`), though training-only outlier sensitivity should be monitored.
4. **Temporal Drift in Equipment Premiums:** Slight seasonal bias shifts (`Flatbed` +$71 median bias in Oct vs -$58 in Sep) reflect non-stationary monthly spot cycles that static calendar features only partially capture.

---

**Next Step (Awaiting User Approval):** Proceed to Phase 4 to finalize training on Jan–Oct 2025 (plus optional hyperparameter/ensemble sanity checks without leaking validation labels), generate `validation_predictions.csv` and completed `december-chart-inputs.csv`, and validate with `score.py`.
