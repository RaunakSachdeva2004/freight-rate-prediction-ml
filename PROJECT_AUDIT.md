# Project Audit — Spotter (Ena) Freight Rate Prediction Assessment

## 1. Project Overview

This repository contains the take-home Machine Learning Engineer assessment for **Spotter (Ena)**: predicting freight load rates (`posted_rate`) for historical and future truckload shipments.

### Repository Inventory (Observed in Workspace)

| File | Size (bytes) | Role |
|---|---:|---|
| `readme.md` | 1,037 | Setup, scoring command, and submission checklist |
| `requirements.txt` | 49 | Minimal Python dependencies required by `score.py` |
| `score.py` | 6,331 | Validation script for submission format and December chart generation |
| `freight-rate-ml-assessment-1-.pdf` | 118,409 | Official assessment instructions and deliverables |
| `train-test.csv` | 5,962,834 | Labelled development dataset (48,000 rows, Jan–Oct 2025) |
| `validation.csv` | 12,000 rows (1,393,399 B) | Unlabelled holdout test set (Nov–Dec 2025) |
| `validation-predictions-template.csv` | 132,023 | Output template with 12,000 `load_id` values and empty `predicted_rate` |
| `december-chart-inputs.csv` | 1,643 | Fixed-lane 31-day December 2025 input table for chart generation |

> **Path/Naming Discrepancy Note:** `readme.md` and `freight-rate-ml-assessment-1-.pdf` reference `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv`, `data/december_chart_inputs.csv`, and `Freight_Rate_ML_Assessment.pdf`. In the actual workspace root, all files sit in the root directory with hyphenated names (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`, `freight-rate-ml-assessment-1-.pdf`).

### Existing Dependencies

`requirements.txt` specifies only the scorer's runtime dependencies:
- `matplotlib>=3.8,<4`
- `numpy>=1.26,<3`
- `pandas>=2.0,<3`

The active Python environment already has `numpy 2.3.2`, `pandas 2.3.1`, `matplotlib 3.10.0`, `scipy 1.15.3`, `scikit-learn 1.9.0`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `seaborn 0.13.2`, and `torch 2.8.0+cpu` installed.

---

## 2. Assessment Requirements

From `readme.md` and `freight-rate-ml-assessment-1-.pdf`:

1. **Development Data:** Use `train-test.csv` as the labelled development dataset.
2. **Splitting & Validation:** Design and justify an appropriate train/validation split strategy.
3. **EDA, Cleaning & Feature Engineering:** Explore data quality, clean anomalies, and engineer relevant features.
4. **Modeling:** Train, compare, and evaluate suitable ML models.
5. **Holdout Predictions:** Predict `predicted_rate` for all **12,000** rows in `validation.csv`, preserving the exact `load_id` values from `validation-predictions-template.csv`, and save to `validation_predictions.csv` with exactly two columns: `load_id,predicted_rate`.
6. **December Chart Predictions:** Populate `predicted_rate` for all **31** rows in `december-chart-inputs.csv` (2025-12-01 through 2025-12-31) and run `score.py` to produce `scorer_results/candidate_december.png`.
7. **Deliverables:**
   - Accessible GitHub repository with reproducible code, dependencies, and run instructions.
   - `validation_predictions.csv` (`load_id,predicted_rate`).
   - PDF or DOCX technical report covering validation/split methodology and including `candidate_december.png`.
   - 2–3 minute Loom video (camera on) covering EDA findings, data-quality issues & fixes, model choice reasoning, split/validation strategy, and code walkthrough.

---

## 3. Dataset Descriptions

### 3.1 `train-test.csv`
- **Dimensions:** 48,000 rows × 14 columns.
- **Date Range:** `2025-01-01` to `2025-10-31` (304 unique dates; 10 months).
- **Target Column:** `posted_rate` (min: 57.22, median: 2,030.76, mean: 2,373.98, max: 25,533.00).
- **Unique Identifier:** `load_id` (`TR-000001` … `TR-048000`, 48,000 unique, 0 nulls).
- **Missing Values:** `weight` (300 nulls), `market_index` (374 nulls).
- **City Coverage:** 64 unique pickup cities and 64 unique delivery cities.

### 3.2 `validation.csv`
- **Dimensions:** 12,000 rows × 13 columns (identical schema to `train-test.csv` minus `posted_rate`).
- **Date Range:** `2025-11-01` to `2025-12-31` (61 unique dates; strictly **future / out-of-time** relative to `train-test.csv`).
- **Unique Identifier:** `load_id` (`TE-000001` … `TE-012000`, 12,000 unique, 0 nulls).
- **Missing Values:** `weight` (165 nulls), `market_index` (249 nulls).
- **City Coverage:** 72 unique pickup cities and 72 unique delivery cities — includes **8 unseen cities** not present in `train-test.csv` (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`).

### 3.3 `validation-predictions-template.csv`
- **Dimensions:** 12,000 rows × 2 columns (`load_id`, `predicted_rate`).
- **Order:** `load_id` matches `validation.csv` in exact row order (`TE-000001` … `TE-012000`).

### 3.4 `december-chart-inputs.csv`
- **Dimensions:** 31 rows × 7 columns (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`, `predicted_rate`).
- **Fixed Lane & Load Attributes:**
  - `pickup`: `Lexington` (all 31 rows)
  - `delivery`: `Fort Wayne` (all 31 rows)
  - `distance`: `360` (all 31 rows)
  - `equipment`: `Dry Van` (all 31 rows)
  - `weight`: `32000` (all 31 rows)
  - `date`: Daily from `2025-12-01` to `2025-12-31` (31 unique dates).
- **Important Schema Gap:** `december-chart-inputs.csv` does **not** contain `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, or `quote_signal`. (`Lexington` and `Fort Wayne` both appear in `train-test.csv`, with 32 historical `Lexington -> Fort Wayne` rows, so coordinates exist in the training data, whereas `market_index` and `quote_signal` are absent.)

---

## 4. Column-Level Understanding

| Column | Type | Role | Present In | Notes / Observed Stats |
|---|---|---|---|---|
| `load_id` | `object` | Unique ID | `train-test`, `validation`, `template` | `TR-000001`..`TR-048000` (train), `TE-000001`..`TE-012000` (val). Not a predictive feature. |
| `pickup` | `object` | Categorical | All 3 feature files | 64 unique in train, 72 in val (8 unseen cities). |
| `delivery` | `object` | Categorical | All 3 feature files | 64 unique in train, 72 in val (8 unseen cities). |
| `pickup_lat` | `float64` | Numerical (Geo) | `train-test`, `validation` | Train: [28.36, 44.30]; Val: [25.50, 44.30]. |
| `pickup_lon` | `float64` | Numerical (Geo) | `train-test`, `validation` | Train/Val: [-121.70, -69.50]. |
| `delivery_lat` | `float64` | Numerical (Geo) | `train-test`, `validation` | Train: [28.36, 44.30]; Val: [25.50, 44.30]. |
| `delivery_lon` | `float64` | Numerical (Geo) | `train-test`, `validation` | Train/Val: [-121.70, -69.50]. |
| `distance` | `float64` / `int64` | Numerical | All 3 feature files | Train: [70.0, 3439.8], median 953.3; Val: [70.0, 3325.7], median 953.6. Strongest linear driver (`r = 0.909` with `posted_rate`). |
| `equipment` | `object` | Categorical | All 3 feature files | 3 values: `Dry Van` (~56.7%), `Reefer` (~25.1%), `Flatbed` (~18.2%). |
| `weight` | `float64` / `int64` | Numerical | All 3 feature files | **Data quality issue:** min is `-47,500.0` (292 negative rows in train, 145 in val), max `47,500.0`; 300 nulls in train, 165 in val. |
| `date` | `object` (ISO date) | Date/Time | All 3 feature files | `YYYY-MM-DD`. Train: Jan–Oct 2025; Val: Nov–Dec 2025; Dec chart: Dec 2025. |
| `market_index` | `float64` | Numerical | `train-test`, `validation` | Train mean `1.083` [0.676, 1.468]; Val mean `0.927` [0.724, 1.099]. 374 nulls in train, 249 in val. Exhibits strong regime/seasonal shift. |
| `quote_signal` | `float64` | Numerical | `train-test`, `validation` | Train: [0.692, 3.610], mean 2.062; Val: [1.235, 2.896], mean 2.051. 0 nulls. |
| `posted_rate` | `float64` | **Target** | `train-test` only | Positive continuous freight rate ($). Median $2,030.76, max $25,533.00. Rate-per-mile (`posted_rate / distance`) median $2.15/mi, with 317 rows > $5/mi and 49 rows > $10/mi (up to $14.13/mi). |

---

## 5. Scoring Metric and Evaluation Logic (`score.py`)

### 5.1 What `score.py` Does
`score.py` is a **format and sanity validator + chart generator**, not an accuracy scorer:
1. **Validates `validation_predictions.csv`:**
   - Exact columns in order: `["load_id", "predicted_rate"]`.
   - Exact row count: `12,000`.
   - No missing or duplicate `load_id` values; exact ID set match with `TE-000001` through `TE-012000`.
   - `predicted_rate` must be finite numeric and strictly positive (`> 0`).
2. **Validates `december-chart-inputs.csv` (completed):**
   - Exact 7 columns in order: `["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]`.
   - Exact 31 unique dates covering `2025-12-01` to `2025-12-31`.
   - Fixed constants enforced: `Lexington`, `Fort Wayne`, `360.0`, `Dry Van`, `32000.0`.
   - `predicted_rate` must be finite numeric and strictly positive (`> 0`).
3. **Generates Chart:** Saves `scorer_results/candidate_december.png` plotting daily `predicted_rate` across December 2025.
4. **Final Metric Note:** Line 159 of `score.py` explicitly prints:
   > `Final validation metrics are calculated by Spotter after submission.`

### 5.2 Evaluation Metric Implications
- Neither `score.py`, `readme.md`, nor `freight-rate-ml-assessment-1-.pdf` discloses the exact hidden evaluation metric used by Spotter after submission.
- For continuous freight rate prediction ($), standard regression metrics are **RMSE**, **MAE**, and **MAPE / WAPE** (or RMSLE). Because `posted_rate` spans two orders of magnitude ($57 to $25,533) and exhibits heavy upper-tail outliers, we should track **MAE, RMSE, MAPE, and R²** on both raw `posted_rate` and `rate_per_mile` (`posted_rate / distance`) during local validation.

---

## 6. Potential Risks

1. **Strict Out-of-Time Generalization & Distribution Shift:**
   - `train-test.csv` covers Jan–Oct 2025, while `validation.csv` covers Nov–Dec 2025.
   - `market_index` drops noticeably from mean `1.083` (train) to `0.927` (validation). Random K-Fold CV would leak future/adjacent-day market regimes and overstate accuracy; **time-based validation** (e.g., expanding/rolling time splits or holding out Sept–Oct 2025) is essential.
2. **Unseen Cities in `validation.csv`:**
   - 8 cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) appear only in `validation.csv`. Models that rely on raw city-name one-hot or unregularized target encoding without fallback will fail or degrade on these loads. Using `pickup_lat`/`pickup_lon`/`delivery_lat`/`delivery_lon` (geospatial features, bearing, haversine distance, regional clusters) enables generalization to unseen cities.
3. **Data Quality Anomalies:**
   - **Negative weights:** 292 rows in `train-test.csv` and 145 rows in `validation.csv` have negative `weight` (down to `-47,500`). Need to investigate in EDA whether these are sign-flipped values (`abs(weight)`) or corrupted entries.
   - **Missing values:** `weight` and `market_index` have nulls in both `train-test.csv` and `validation.csv`.
   - **Target outliers:** `posted_rate / distance` has 317 rows > $5/mi (up to $14.13/mi) and a 0.1st percentile of $0.44/mi. Training with squared error on uncleaned extreme outliers could distort predictions; we must inspect these rows in EDA.
4. **Schema Mismatch for `december-chart-inputs.csv`:**
   - `december-chart-inputs.csv` lacks `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.
   - Coordinates for `Lexington` and `Fort Wayne` can be looked up deterministically from `train-test.csv` / `validation.csv`.
   - However, `market_index` and `quote_signal` are **unavailable** in `december-chart-inputs.csv`. If the main model depends heavily on `quote_signal` or `market_index`, we need either:
     - a clean, principled way to impute/estimate `market_index` for Dec 2025 (e.g., from `validation.csv` December rows, if appropriate, or a time-series/median estimate) and `quote_signal` (e.g., lane/equipment/distance-conditioned expectation), **OR**
     - a dedicated/consistent feature pipeline that handles missing `market_index`/`quote_signal` gracefully (or a secondary model trained without them for the December chart, though consistency with the main model is preferable and must be documented).
5. **Data Leakage Risks:**
   - Using `validation.csv` statistics (e.g., December `market_index` or city coordinates/frequencies) during training or imputation without care could constitute test-set leakage. All target-encoding, scaling, and imputation parameters must be fit strictly on the training fold.
   - `load_id` (`TR-xxxxxx` / `TE-xxxxxx`) may correlate with date/row order and must be excluded from features.

---

## 7. Proposed Implementation Architecture

```text
ML INTERNSHIP/
├── PROJECT_AUDIT.md
├── src/
│   ├── eda.py              # Comprehensive EDA & data-quality diagnostics
│   ├── features.py         # Cleaning (weights, outliers), geo & calendar features, imputation
│   ├── validation.py       # Time-based split & multi-metric evaluation (RMSE, MAE, MAPE, R²)
│   ├── train.py            # Baseline + GBDT models (LightGBM, XGBoost, Ridge/HistGB) & tuning
│   └── predict.py          # Generate validation_predictions.csv & december-chart-inputs.csv
├── notebooks/ or reports/  # EDA plots, validation tables, and PDF/DOCX report
├── validation_predictions.csv
└── scorer_results/
    └── candidate_december.png
```

Key design principles:
- **Target formulation:** Evaluate predicting `posted_rate` directly vs. predicting `rate_per_mile` (`posted_rate / distance`) and multiplying by `distance`.
- **Validation:** Use temporal validation (e.g., rolling/expanding window CV + a strict out-of-time holdout on the final 1–2 months of `train-test.csv`, Sept–Oct 2025) to mirror the Nov–Dec 2025 `validation.csv` horizon.
- **Reproducibility:** Deterministic random seeds, modular Python scripts, and a single documented CLI flow ending with `score.py`.

---

## 8. Recommended Next Steps (Phase 2)

1. **Deep Exploratory Data Analysis (`src/eda.py`):**
   - Inspect negative `weight` rows, `posted_rate` / `rate_per_mile` outliers, and missingness patterns in `weight` and `market_index`.
   - Analyze temporal trends (Jan–Oct 2025 seasonality, day-of-week effects, `market_index` trajectory) and December 2025 `validation.csv` context for `Lexington -> Fort Wayne`.
   - Check whether `quote_signal` is a noisy/lagged rate-per-mile proxy or an independent market feature.
2. **Design & Validate Cleaning + Feature Pipeline:**
   - Finalize handling of negative weights, outliers, unseen cities (via lat/lon + geo features), and `december-chart-inputs.csv` missing columns.
3. **Wait for User Approval** before proceeding to Phase 2.
