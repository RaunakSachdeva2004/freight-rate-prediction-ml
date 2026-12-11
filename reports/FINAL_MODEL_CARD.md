# Model Card — Spotter Freight Rate Predictor (`XGBoost` v3.4.1, `log_rate_per_mile`)

## 1. Model Overview & Intended Use

- **Model Name:** Spotter Freight Load Rate Predictor (`XGBoost` + `log_rate_per_mile` + Shared 42-Feature Pipeline)
- **Artifacts:** [models/final_model.joblib](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/final_model.joblib), [models/final_xgb_model.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/final_xgb_model.json), [models/fitted_feature_pipeline.joblib](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/fitted_feature_pipeline.joblib)
- **Metadata & Config:** [models/model_metadata.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/model_metadata.json), [models/feature_config.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/feature_config.json), [models/training_summary.json](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/models/training_summary.json)
- **Intended Use:** Point-in-time prediction of US truckload freight `posted_rate` (USD) for standard `Dry Van`, `Reefer`, and `Flatbed` shipments given origin/destination coordinates (or known cities), haul `distance`, `weight`, `equipment`, and dispatch `date`. Built specifically for Spotter's out-of-time assessment (`validation.csv` and `december-chart-inputs.csv`).
- **Out-of-Scope Uses:** Not intended for predicting specialized/non-standard equipment outside `{Dry Van, Reefer, Flatbed}`, international lanes outside continental US coordinates, multi-year macroeconomic forecasting without periodic retraining, or detecting anomalous extreme spot spikes (`> $5/mi` or `< $1/mi`).

---

## 2. Model Architecture & Hyperparameters

- **Estimator:** `xgboost.XGBRegressor` (`xgboost==3.4.1`, Python `3.13.2`, `scikit-learn==1.9.0`)
- **Target Transformation:** $y = \ln(\text{posted\_rate} / \text{distance})$
- **Inverse Transformation:** $\widehat{\text{posted\_rate}} = \exp(\hat{y}) \times \text{distance}$ (strictly positive for all finite $\hat{y}$ and $\text{distance} > 0$, requiring zero post-hoc clipping)
- **Verified Hyperparameters:**
  - `objective`: `"reg:absoluteerror"` (L1 / MAE optimization)
  - `n_estimators`: `600`
  - `learning_rate`: `0.05`
  - `max_depth`: `7`
  - `min_child_weight`: `10`
  - `subsample`: `0.8`
  - `colsample_bytree`: `0.8`
  - `tree_method`: `"hist"`
  - `random_state`: `42`
  - `n_jobs`: `-1`
  - `enable_categorical`: `true`
- **Input Schema (`shared`, 42 encoded features):**
  - 25 numeric/geospatial/cyclical features (`distance`, `log_distance`, `weight_abs`, `weight_is_missing`, `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `haversine_miles`, `circuity_ratio`, `dist_diff`, `bearing_sin`, `bearing_cos`, `month`, `day_of_week`, `is_weekend`, `day_of_year`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`).
  - 17 one-hot encoded categorical columns (`equipment` [3], `pickup_region` [7], `delivery_region` [7]).
  - Excluded: `load_id`, raw `pickup`/`delivery` city names, `market_index`, `quote_signal`, `posted_rate`.

---

## 3. Training Data

- **Source:** [train-test.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/train-test.csv) (`48,000` rows, `2025-01-01` to `2025-10-31`, `304` unique dates, `64` cities).
- **Preprocessing Fitted Strictly on Training Data:**
  - Negative `weight` rows (`292` in train, `0.608%`) repaired via `abs(weight)`; `300` null weights (`0.625%`) flagged via `weight_is_missing` and imputed with equipment medians (`Dry Van`: `31,444.0`, `Flatbed`: `31,532.5`, `Reefer`: `31,577.0`; global fallback `31,496.0`).
  - Deterministic median `(lat, lon)` lookup across `64` training cities (preserving existing coordinates when already provided, e.g., for unseen validation cities).
- **Training Wall-Clock Time:** `2.658` seconds on full `48,000` rows.

---

## 4. Evaluation Methodology

- **Validation Protocol:** Two expanding-window chronological splits with strict temporal separation (`max(train_date) < min(val_date)`), zero `load_id` overlap, and fold-isolated pipeline fitting:
  1. `sep_2025`: Train Jan–Aug 2025 (`38,477` rows) → Validate Sep 2025 (`4,670` rows).
  2. `oct_2025`: Train Jan–Sep 2025 (`43,147` rows) → Validate Oct 2025 (`4,853` rows).
- **Selection Criterion:** Ranked #1 out of `52` model × target × schema × loss configurations (`104` total runs) on mean chronological `Rate MAE`, `Rate RMSE`, `Rate WAPE`, and `Rate R²`.
- **External Holdout Verification:** `validation.csv` (`12,000` rows, Nov–Dec 2025) has withheld ground-truth labels; verified `0` non-finite, `0` non-positive, exact `load_id` ordering (`TE-000001`..`TE-012000`), and `score.py` exit code `0`.

---

## 5. Performance Summary

### Chronological Validation Metrics (from `outputs/validation_metrics.csv` & `models/training_summary.json`)

| Split | Train Rows | Val Rows | Rate MAE ($) | Rate RMSE ($) | Rate MAPE (%) | Rate WAPE (%) | Rate R² | RPM MAE ($/mi) | RPM RMSE ($/mi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sep 2025** | 38,477 | 4,670 | $103.50 | $615.72 | 4.207% | 4.301% | 0.83662 | $0.0978 | $0.5076 |
| **Oct 2025** | 43,147 | 4,853 | $110.58 | $646.63 | 5.156% | 4.648% | 0.82104 | $0.1061 | $0.5630 |
| **Mean** | — | — | **$107.04** | **$631.18** | **4.682%** | **4.475%** | **0.82883** | **$0.1020** | **$0.5353** |

- **Normal-Market Precision (Oct 2025, `1.0 <= rpm <= 3.5`, 98.37% of loads):** `MAE = $18.96–$71.43`, `MAPE = 1.99%–2.33%`, `R² = 0.9910–0.9966`.
- **External Prediction Distribution (`validation_predictions.csv`, `n = 12,000`):** Min `$186.29`, Median `$2,035.04` (`$2.1459/mi`), Mean `$2,354.98` (`$2.1858/mi`), Max `$6,819.88` (`$3.4302/mi`).
- **December Fixed-Lane Chart (`data/december_chart_inputs.csv`, `n = 31`):** Min `$823.39` (Sun Dec 28), Median `$830.77`, Mean `$833.07`, Max `$843.02` (Thu Dec 04).

---

## 6. Limitations & Known Risks

1. **Single-Year Training Coverage (Jan–Oct 2025):** The model has never observed November–December historical targets, so late-Q4 holiday demand surges (Thanksgiving / Christmas) or year-end slowdowns cannot be directly learned from 2025 Jan–Oct data.
2. **Unpredictable Tail Anomalies (~1.5%–1.6%):** Isolated spot loads with `rpm > $5/mi` or `< $1/mi` lack distinguishing features in the input schema, driving nearly all squared error (`RMSE ~$631`) despite `R² > 0.99` on normal loads.
3. **Unseen Cities (`8` cities, `12.06%` of `validation.csv`):** Geospatial features (`lat/lon`, Haversine, bearing, US region) generalize smoothly without errors, though city-specific local micro-effects for those 8 cities cannot be learned from training data.
4. **Temporal Regime Drift:** Seasonal rate cycles cause mild directional bias shifts between expanding folds (Sep median bias `-$25.17` vs Oct median bias `+$11.99`).
5. **Hidden Official Evaluation Metric:** Spotter's post-submission validation metric is undisclosed; while L1 + `log_rate_per_mile` leads on MAE, WAPE, R², and RMSE locally, future metric changes (e.g., asymmetric margin penalties) may warrant objective re-tuning.
