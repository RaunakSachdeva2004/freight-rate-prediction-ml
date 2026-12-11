# Methodology — Spotter (Ena) Freight Rate Prediction Lifecycle

This document describes the complete end-to-end machine learning lifecycle implemented for the Spotter (Ena) freight-rate prediction assessment, covering data ingestion, exploratory diagnostics, cleaning, feature engineering, chronological validation, model benchmarking, final training, external inference, and reproducibility verification.

---

## 1. Problem Framing & Data Governance

- **Objective:** Predict continuous truckload freight rates (`posted_rate`, USD) for `12,000` future shipments in [validation.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/validation.csv) (`2025-11-01` to `2025-12-31`) and `31` daily fixed-lane scenarios in [december-chart-inputs.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/december-chart-inputs.csv) (`2025-12-01` to `2025-12-31`), trained strictly on `48,000` historical shipments in [train-test.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/train-test.csv) (`2025-01-01` to `2025-10-31`).
- **Immutability & Non-Fabrication Policy:** All four original CSV datasets remain unmodified on disk and are guarded by SHA-256 checksum verification inside [src/final_pipeline.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/final_pipeline.py). Missing market covariates (`market_index`, `quote_signal`) in `december-chart-inputs.csv` are never fabricated; instead, schema compatibility is achieved via a unified 42-feature pipeline.

---

## 2. Phase 1 — Repository Audit & Risk Identification

Implemented in [PROJECT_AUDIT.md](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/PROJECT_AUDIT.md):
- Inventoried dataset dimensions, column schemas, and path conventions (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv` in root; output chart written via [score.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/score.py)).
- Inspected [score.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/score.py) to confirm it validates format, row count (`12,000` / `31`), ID alignment (`TE-000001`..`TE-012000`), finiteness, and strict positivity (`> 0`), while Spotter computes final accuracy metrics post-submission using withheld ground-truth labels.
- Identified four primary modeling risks: out-of-time distribution shift (`market_index` drop), 8 unseen cities in `validation.csv`, data-quality anomalies (`weight < 0`, missingness, extreme `posted_rate / distance` spikes), and schema mismatch on `december-chart-inputs.csv`.

---

## 3. Phase 2 — Exploratory Data Analysis & Data Quality Diagnostics

Implemented in [src/eda.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/eda.py), [src/data_quality.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/data_quality.py), and [src/feature_analysis.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/feature_analysis.py):
1. **Unit-Economics Normalization:** `posted_rate` spans `$57.22` to `$25,533.00`, whereas `rate_per_mile = posted_rate / distance` clusters tightly around `$2.145/mi` (IQR `$1.987–$2.343/mi`) and exhibits strong negative distance decay (Spearman $\rho = -0.736$, dropping from `$2.745/mi` at $\le 250$ mi to `$1.912/mi` at $> 2,000$ mi).
2. **Equipment & Temporal Effects:** `Reefer` (`$2.312/mi`) and `Flatbed` (`$2.220/mi`) command consistent premiums over `Dry Van` (`$2.046/mi`), while mid-week loads (`Wed–Thu`, `$2.163–$2.171/mi`) price higher than `Sun–Mon` (`$2.126–$2.127/mi`).
3. **Negative Weights:** `292` training rows (`0.608%`) and `145` validation rows (`1.208%`) carry negative weights down to `-47,500 lb` whose absolute magnitudes match positive weights (`31,821.5` vs `31,493.5 lb` median) and identical RPM distributions (`$2.157` vs `$2.145/mi`), confirming a sign-flip artifact.
4. **Target Outliers:** `317` training rows (`0.660%`) exceed `$5/mi`, `49` (`0.102%`) exceed `$10/mi`, and `329` (`0.685%`) fall below `$1/mi`. Same-lane checks confirm all `> $10/mi` rows are isolated single-load spikes without distinguishing covariates.
5. **Unseen Cities & Coordinate Determinism:** All `72` cities across train and validation map deterministically (`0` inconsistencies) to `(lat, lon)`. `8` cities appear exclusively in `validation.csv` (`1,447` loads / `12.06%`).

---

## 4. Phase 3 — Preprocessing, Feature Engineering & Chronological Validation

### 4.1 Leak-Free `sklearn` Pipeline
Encapsulated in [src/preprocessing.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/preprocessing.py) and [src/feature_engineering.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/feature_engineering.py):
1. `CityCoordinateLookupImputer`: Fits median `(lat, lon)` per city on the training fold only; preserves existing coordinates in `validation.csv` (including unseen cities) and fills missing coordinates in `december-chart-inputs.csv`.
2. `WeightCleanerImputer`: Applies `abs(weight)`, emits `weight_is_missing` prior to imputation, and imputes missing weights using training-fold medians grouped by `equipment`.
3. `FreightFeatureTransformer` + `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")`): Generates **42 encoded features** in the `shared` schema:
   - **Load & Distance (4):** `distance`, `log_distance`, `weight_abs`, `weight_is_missing`.
   - **Geospatial & Routing (11):** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `haversine_miles`, `circuity_ratio`, `dist_diff`, `bearing_sin`, `bearing_cos`.
   - **Calendar & Cyclical (10):** `month`, `day_of_week`, `is_weekend`, `day_of_year`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`.
   - **Categorical One-Hot (17):** `equipment` (3), `pickup_region` (7), `delivery_region` (7).
   - **Excluded Columns:** `load_id`, raw `pickup`/`delivery` city names, `market_index`, `quote_signal`, and `posted_rate`.

### 4.2 Expanding-Window Chronological Validation
Implemented in [src/validation.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/validation.py) and [src/evaluate.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/evaluate.py):
- **Split A (`sep_2025`):** Train Jan–Aug 2025 (`38,477` rows) → Validate Sep 2025 (`4,670` rows).
- **Split B (`oct_2025`):** Train Jan–Sep 2025 (`43,147` rows) → Validate Oct 2025 (`4,853` rows).
- Programmatic assertions enforce `max(train_date) < min(val_date)`, zero `load_id` overlap, and zero Nov–Dec rows. All metrics (`MAE`, `RMSE`, `MAPE`, `WAPE`, `R²` on both `posted_rate` and `rate_per_mile`) are computed identically across all experiments.

### 4.3 Systematic Benchmarking
Implemented in [src/benchmark.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/benchmark.py), evaluating `52` configurations (`104` split runs, `SEED = 42`):
- **Model Families:** `XGBoost`, `LightGBM`, `HistGradientBoosting`, and `RandomForest` (baseline; `CatBoost` unavailable in Python 3.13).
- **Target Formulations:** `posted_rate`, `rate_per_mile`, and `log_rate_per_mile = ln(posted_rate / distance)`.
- **Schemas:** `shared` (42 features) vs `full` (45 features, adding `market_index`, `market_index_is_missing`, `quote_signal`).
- **Losses:** `absolute_error` (L1), `huber`, and `squared_error` (L2).
- **Result:** All top 11 configurations used the `shared` schema; L1 loss consistently beat Huber and L2 across both MAE and RMSE; `XGBoost` (`reg:absoluteerror`) on `log_rate_per_mile` with `shared` schema ranked #1 overall (`$107.04` mean MAE, `$631.18` mean RMSE, `4.475%` WAPE, `0.82883` R²).

---

## 5. Phase 4 — Final Refit, Inference & Scorer Validation

Implemented in [src/final_pipeline.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/src/final_pipeline.py):
1. Verifies benchmark winner integrity against [outputs/model_comparison.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/model_comparison.csv) and [outputs/validation_metrics.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/outputs/validation_metrics.csv).
2. Fits the 42-feature `shared` pipeline and trains `XGBRegressor` (`reg:absoluteerror`, `n_estimators=600`, `learning_rate=0.05`, `max_depth=7`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method=hist`, `random_state=42`) on all `48,000` Jan–Oct 2025 loads (`2.658s`).
3. Generates predictions via $\exp(\widehat{\text{log\_rate\_per\_mile}}) \times \text{distance}$ (mathematically guaranteed positive, zero post-hoc clipping) for [validation_predictions.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/validation_predictions.csv) (`12,000` rows) and [data/december_chart_inputs.csv](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/data/december_chart_inputs.csv) (`31` rows).
4. Serializes model, pipeline, configuration, metadata, and summary JSONs under `models/`, verifies SHA-256 hashes of original inputs, and runs [score.py](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/score.py) to produce [scorer_results/candidate_december.png](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/scorer_results/candidate_december.png) (exit code `0`).

---

## 6. Phase 5 — Reporting & Governance Documentation

Produces the executive technical report ([reports/Spotter_ML_Assessment_Report.pdf](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/reports/Spotter_ML_Assessment_Report.pdf)), this lifecycle document (`reports/METHODOLOGY.md`), and the model card ([reports/FINAL_MODEL_CARD.md](file:///c:/CODE%20PLAYGROUND/PROJECTS/INTERNSHIP/ML%20INTERNSHIP/reports/FINAL_MODEL_CARD.md)), with automated verification of metrics, metadata parity, and visual quality.
