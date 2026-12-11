# Phase 4 Results — Final Model Training, External Predictions & December Chart

> **Scope:** Final model verification, full-development training (`Jan–Oct 2025`), external holdout predictions (`validation_predictions.csv`), December chart predictions (`data/december_chart_inputs.csv`), and official validation via `score.py`. All original CSVs were preserved unmodified, no November–December target information exists or entered training, and no missing market features were fabricated.

---

## 1. Final Model Configuration

Verified directly against [outputs/model_comparison.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/model_comparison.csv), [outputs/validation_metrics.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/validation_metrics.csv), and [src/benchmark.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/benchmark.py):

| Parameter | Selected Configuration |
|---|---|
| **Algorithm** | `XGBoost` (`xgboost.XGBRegressor`, `xgboost==3.4.1`) |
| **Objective / Loss** | `reg:absoluteerror` (L1 / MAE optimization) |
| **Target Formulation** | `log_rate_per_mile` = $\ln(\text{posted\_rate} / \text{distance})$ |
| **Inverse Transformation** | $\text{predicted\_rate} = \exp(\widehat{\text{log\_rate\_per\_mile}}) \times \text{distance}$ |
| **Feature Configuration** | `shared` (42 encoded features; excludes `market_index`, `quote_signal`, raw city names, and `load_id`) |
| **Random Seed** | `42` |

### Selected Hyperparameters (Verified Against `src/benchmark.py`)

| Hyperparameter | Value |
|---|---|
| `objective` | `"reg:absoluteerror"` |
| `n_estimators` | `600` |
| `learning_rate` | `0.05` |
| `max_depth` | `7` |
| `min_child_weight` | `10` |
| `subsample` | `0.8` |
| `colsample_bytree` | `0.8` |
| `tree_method` | `"hist"` |
| `random_state` | `42` |
| `n_jobs` | `-1` |

---

## 2. Training Dataset, Dates & Preprocessing Pipeline

- **Development Dataset:** [train-test.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/train-test.csv) (`48,000` rows, `2025-01-01` to `2025-10-31`, `304` unique dates).
- **Leakage Guards:** Programmatic assertions in [src/final_pipeline.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/final_pipeline.py) verify zero November–December 2025 dates in training, strictly positive `posted_rate` and `distance`, and unmodified SHA-256 checksums across all four original CSV files (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`).
- **Refitted Preprocessing Pipeline (`shared` schema, 42 columns):**
  1. `CityCoordinateLookupImputer`: Deterministic median `(lat, lon)` lookup across `64` cities fitted on all `48,000` Jan–Oct training rows (`Lexington`: `[36.99152, -84.99876]`, `Fort Wayne`: `[41.31561, -85.36206]`). Existing coordinates in `validation.csv` (including the 8 unseen cities) are preserved untouched.
  2. `WeightCleanerImputer`: Applies `abs(weight)` for negative sign-flip artifacts, creates `weight_is_missing`, and imputes missing weights with equipment-grouped training medians (`Dry Van`: `31,444.0`, `Flatbed`: `31,532.5`, `Reefer`: `31,577.0`; global median `31,496.0`).
  3. `FreightFeatureTransformer` + `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")`): Outputs `25` numeric/geospatial/cyclical features + `17` one-hot categorical columns (`equipment` [3], `pickup_region` [7], `delivery_region` [7]) = `42` features with `0` NaNs across `train-test.csv`, `validation.csv`, and `december-chart-inputs.csv`.
- **Final Training Time:** `2.658s` on all `48,000` rows.

### Saved Model Artifacts

| Artifact | Path | Purpose |
|---|---|---|
| Trained Model (joblib) | [models/final_model.joblib](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/final_model.joblib) | Serialized `XGBRegressor` |
| Trained Model (XGBoost JSON) | [models/final_xgb_model.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/final_xgb_model.json) | Portable native XGBoost artifact |
| Fitted Preprocessing Pipeline | [models/fitted_feature_pipeline.joblib](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/fitted_feature_pipeline.joblib) | Full `sklearn` pipeline refitted on Jan–Oct 2025 |
| Feature Configuration | [models/feature_config.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/feature_config.json) | 42-feature schema, coordinate lookup & medians |
| Model Metadata | [models/model_metadata.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/model_metadata.json) | Hyperparameters, library versions, SHA-256s |
| Training Summary | [models/training_summary.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/training_summary.json) | CV metrics, prediction stats, scorer output |

---

## 3. Validation Methodology & September / October Performance

- **Methodology:** Expanding-window chronological validation on `train-test.csv` without temporal leakage (`max(train_date) < min(val_date)`):
  - **Split A (`sep_2025`):** Train Jan–Aug 2025 (`38,477` rows) → Validate Sep 2025 (`4,670` rows).
  - **Split B (`oct_2025`):** Train Jan–Sep 2025 (`43,147` rows) → Validate Oct 2025 (`4,853` rows).
- **Per-Split & Mean Performance (from [outputs/validation_metrics.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/validation_metrics.csv)):**

| Split | Train Rows | Val Rows | Rate MAE ($) | Rate RMSE ($) | Rate MAPE (%) | Rate WAPE (%) | Rate R² | RPM MAE ($/mi) | RPM RMSE ($/mi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sep 2025** | 38,477 | 4,670 | $103.50 | $615.72 | 4.207% | 4.301% | 0.83662 | $0.0978 | $0.5076 |
| **Oct 2025** | 43,147 | 4,853 | $110.58 | $646.63 | 5.156% | 4.648% | 0.82104 | $0.1061 | $0.5630 |
| **Mean** | — | — | **$107.04** | **$631.18** | **4.682%** | **4.475%** | **0.82883** | **$0.1020** | **$0.5353** |

- **October & RMSE Gap Verification:**
  - Across **98.37%** of October loads (`1.0 <= rpm <= 3.5`, 4,774 of 4,853 rows, [error_by_rpm_bucket.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/error_analysis/best_shared_oct_2025/error_by_rpm_bucket.csv)), the model achieves `MAE = $18.96–$71.43`, `MAPE = 1.99%–2.33%`, and `R² = 0.9910–0.9966`.
  - The `$646.63` RMSE (vs `$615.72` in Sep) is driven by **79 extreme outlier loads (1.63% of Oct vs 1.39% in Sep)** with `rpm < $1.0/mi` (40 loads, `RMSE = $1,899.56`) or `rpm > $5.0/mi` (38 loads, `RMSE = $6,944.94`) plus 1 load at `$8,592.93` (`3.5–5.0/mi`), which lack distinguishing observed features.
  - Because `XGBoost + L1 + log_rate_per_mile` (`shared`) also achieves the **lowest RMSE** of all 52 benchmarked configurations (beating all L2-trained models on RMSE as well as MAE/WAPE/R²), October performance is verified acceptable with no critical anomalies requiring a model change.

---

## 4. Final External Validation Prediction Statistics (`validation_predictions.csv`)

Generated for all `12,000` rows in [validation.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/validation.csv) (`2025-11-01` to `2025-12-31`, preserving exact `load_id` values and row order from [validation-predictions-template.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/validation-predictions-template.csv)) using $\exp(\widehat{\text{log\_rpm}}) \times \text{distance}$ with zero clipping:

- **Output File:** [validation_predictions.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/validation_predictions.csv) (`12,000` rows, columns `load_id,predicted_rate`, `0` missing/NaN/infinite, `0` non-positive, `0` duplicate IDs).
- **Predicted `posted_rate` ($):**
  - Min: **$186.29** | 1st pct: **$342.49** | 5th pct: **$619.03** | 25th pct: **$1,274.21**
  - Median: **$2,035.04** | Mean: **$2,354.98** (std **$1,353.47**)
  - 75th pct: **$3,353.33** | 95th pct: **$4,903.30** | 99th pct: **$5,737.15** | Max: **$6,819.88**
- **Implied `rate_per_mile` ($/mi):**
  - Min: **$1.671/mi** | 25th pct: **$1.995/mi** | Median: **$2.146/mi** | Mean: **$2.186/mi** | 75th pct: **$2.330/mi** | Max: **$3.430/mi**
- **Alignment Check:** Predicted median (`$2,035.04`, `$2.146/mi`) closely matches the training distribution (`$2,030.76`, `$2.145/mi`) while smoothly avoiding extreme tail extrapolation (in-sample train predictions span `$182.23–$7,435.84`).

---

## 5. December Chart Prediction Statistics (`data/december_chart_inputs.csv`)

Generated for all `31` daily rows (`2025-12-01` to `2025-12-31`) on the fixed lane (`Lexington -> Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb) using deterministic training coordinate lookup and the shared 42-feature pipeline (without fabricating `market_index` or `quote_signal`):

- **Output File:** [data/december_chart_inputs.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/data/december_chart_inputs.csv) (original [december-chart-inputs.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/december-chart-inputs.csv) remains untouched).
- **Predicted `posted_rate` ($):**
  - Count: **31** (`0` non-finite, `0` non-positive)
  - Min: **$823.39** (Sun `2025-12-28`) | 25th pct: **$826.40** | Median: **$830.77** | Mean: **$833.07** (std **$6.47**) | 75th pct: **$838.88** | Max: **$843.02** (Thu `2025-12-04`)
- **Implied `rate_per_mile` ($/mi):** **$2.287/mi** to **$2.342/mi** (mean **$2.314/mi**).
- **Pattern:** Exhibits a consistent weekly freight cycle across all 5 weeks of December, peaking mid-week on Thursdays (`$842.70–$843.02`) and easing on Sundays (`$823.39–$825.26`).

![Candidate December 2025 Predicted Load Rate](../scorer_results/candidate_december.png)

---

## 6. Official Scoring Script Result & Reproducibility

- **Command Executed:**
  ```bash
  python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
  ```
- **Exit Code:** `0`
- **Observed Output:**
  ```text
  Validated 12,000 final predictions.
  Validated 31 fixed December predictions.
  Created chart: C:\CODE PLAYGROUND\PROJECTS\INTERNSHIP\ML INTERNSHIP\scorer_results\candidate_december.png
  Final validation metrics are calculated by Spotter after submission.
  ```
- **Chart Verification:** [scorer_results/candidate_december.png](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/scorer_results/candidate_december.png) (`95,598` bytes) displays all 31 daily points (`2025-12-01` through `2025-12-31`) with readable axes, title, and fixed-lane caption.
- **Note on Official Accuracy:** Spotter's ground-truth evaluation labels for `validation.csv` are withheld; therefore, no official external accuracy score is known or claimed prior to submission.
- **Single-Command End-to-End Reproducibility:**
  ```bash
  python -m src.final_pipeline
  ```
  Running this single command loads the unmodified original datasets, fits the shared 42-feature pipeline on `train-test.csv`, trains the `XGBoost` model (`seed=42`), saves all artifacts under `models/`, generates `validation_predictions.csv` and `data/december_chart_inputs.csv`, verifies input checksums remain unchanged, and executes `score.py`.

---

## 7. Remaining Limitations

1. **Single-Year Horizon (Jan–Oct 2025):** Because training spans only 10 months of 2025, year-end holiday effects (Thanksgiving/Christmas capacity surges or late-December slowdowns) are not directly observable in historical training targets; December predictions reflect learned day-of-week and baseline seasonal structure extrapolated smoothly from Jan–Oct 2025.
2. **Unexplainable Spot Outliers (~1.5%):** Isolated extreme loads (`rpm > $5/mi` or `< $1/mi`) lack predictive signals in available features and limit overall R² (~0.83) and RMSE (~$631) in local validation.
3. **Unseen Cities & Undisclosed Official Metric:** While geospatial coordinates generalize smoothly to the 8 unseen cities in `validation.csv`, local city-specific micro-effects for those 8 cities cannot be learned from Jan–Oct 2025 data. Spotter's final evaluation metric is calculated post-submission.
