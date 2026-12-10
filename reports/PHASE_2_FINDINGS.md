# Phase 2 Findings — Deep EDA, Data Quality & Feature Design

> **Scope:** Investigation and feature design only. Original CSVs were not modified, no missing observations were fabricated, and no models were trained or tuned.

---

## 1. Important EDA Findings

### 1.1 Target (`posted_rate`) & Rate-Per-Mile (`rpm = posted_rate / distance`)
- **`posted_rate` (48,000 rows, Jan–Oct 2025):** Strongly right-skewed, spanning **$57.22** to **$25,533.00** (median **$2,030.76**, IQR **$1,251.56–$3,330.75**, 99th pct **$5,972.83**).
- **`rpm`:** Centered tightly around **$2.145/mi** (IQR **$1.987–$2.343/mi**, 1st–99th pct **$1.674–$3.177/mi**), with heavy tails at both ends (0.1st pct **$0.437/mi**, 99.9th pct **$10.069/mi**, max **$14.125/mi**).
- **Distance Economics:** Strong negative nonlinear relationship between `distance` and `rpm` (Spearman $\rho = -0.736$): median `rpm` drops from **$2.745/mi** ($\le 250$ mi) to **$2.423/mi** ($250$–$500$ mi), **$2.195/mi** ($500$–$1,000$ mi), **$2.075/mi** ($1,000$–$1,500$ mi), **$2.001/mi** ($1,500$–$2,000$ mi), and **$1.912/mi** ($2,000$–$4,000$ mi).
- **Equipment Premiums:** `Reefer` commands the highest median rate (**$2.312/mi**, $25.1\%$ of loads), followed by `Flatbed` (**$2.220/mi**, $18.2\%$), and `Dry Van` (**$2.046/mi**, $56.7\%$).
- **Day-of-Week Effect:** Mid-week loads (`Wednesday` **$2.163/mi**, `Thursday` **$2.171/mi**) price slightly higher than `Monday` (**$2.126/mi**) and `Sunday` (**$2.127/mi**).

![Target and RPM Distributions](../outputs/eda/01_target_and_rpm_distributions.png)
![Temporal Patterns](../outputs/eda/02_temporal_patterns.png)
![Distance and Equipment Relationship](../outputs/eda/03_distance_equipment_relationship.png)

---

## 2. Negative Weight Investigation

Both `train-test.csv` (292 rows, **0.608%**) and `validation.csv` (145 rows, **1.208%**) contain negative `weight` values down to **-47,500.0 lb**, alongside missing `weight` values (300 in train, 165 in val).

| Group (train-test) | Count | `abs(weight)` Mean / Median | `posted_rate` Mean / Median | `rpm` Mean / Median | `distance` Mean |
|---|---:|---:|---:|---:|---:|
| `weight > 0` | 47,408 | 31,415.4 / 31,493.5 | $2,374.03 / $2,031.44 | $2.215 / $2.145 | 1,135.9 mi |
| `weight < 0` | 292 | 31,724.2 / 31,821.5 | $2,389.79 / $1,994.96 | $2.267 / $2.157 | 1,120.9 mi |
| `weight is NaN` | 300 | — | $2,350.67 / $1,984.99 | $2.158 / $2.118 | 1,145.5 mi |

- **Equipment & Temporal Spread:** Negative weights appear across all 10 training months (15–40/month) and both validation months (76 in Nov, 69 in Dec), and across all equipment types (`Dry Van` 53.1%, `Flatbed` 24.0%, `Reefer` 22.9%).
- **Representation Comparison (A–D):**
  - `A (signed weight)`: Pearson $r = 0.0348$ (`posted_rate`), $r = 0.0745$ (`rpm`).
  - `B (abs(weight))`: Pearson $r = 0.0413$ (`posted_rate`), $r = 0.0928$ (`rpm`), Spearman $\rho = 0.1991$ (`rpm`).
  - `C (negative -> NaN)`: Pearson $r = 0.0417$ (`posted_rate`), $r = 0.0932$ (`rpm`), Spearman $\rho = 0.1993$ (`rpm`).
  - `D (is_negative indicator)`: Near-zero correlation ($r = 0.0008$ with `posted_rate`, $r = 0.0069$ with `rpm`).
- **Recommendation:** Use **`abs(weight)`** (`B`) paired with missing-weight imputation (median by `equipment`) and a `weight_was_negative` / `weight_is_missing` indicator if helpful. The magnitude distribution of `abs(weight < 0)` matches `weight > 0` almost identically, indicating a sign-flip data-entry artifact.

![Negative Weight Investigation](../outputs/eda/04_negative_weight_investigation.png)

---

## 3. Target Outlier Investigation (`rpm > $5/mi` and `rpm > $10/mi`)

| Group | Count | % of Train | Median Distance | Median `posted_rate` | `neg_weight_pct` |
|---|---:|---:|---:|---:|---:|
| `rpm < 1.0` | 329 | 0.685% | 855.0 mi | $551.31 | 1.216% |
| `1.0 <= rpm <= 5.0` | 47,354 | 98.654% | 954.1 mi | $2,032.96 | 0.602% |
| `rpm > 5.0` | 317 | 0.660% | 869.1 mi | $6,621.13 | 0.946% |
| `rpm > 10.0` | 49 | 0.102% | 457.0 mi | $5,308.96 | 2.041% |

- **Evidence of Injected/Corrupted Outliers:**
  - `rpm > 5.0` loads are uniformly distributed across all 10 months (25–38/month) and match overall equipment shares (`Dry Van` 56.5%, `Reefer` 24.9%, `Flatbed` 18.6%).
  - **Same-Lane Comparison (`outputs/eda/gt10_same_lane_comparison.csv`):** Every single one of the 49 `rpm > 10.0` rows is an isolated `count = 1` spike on a lane where all other loads price normally (e.g., `Greensboro -> Cincinnati`: 1 load at **$14.13/mi** vs. 21 normal loads at median **$2.63/mi**; `Oklahoma City -> Baton Rouge`: 1 load at **$10.07/mi** vs. 32 normal loads at median **$2.46/mi**).
- **Recommendation:** Do **not** blindly drop rows from validation folds (validation metrics must reflect true/unfiltered evaluation). Instead, in Phase 3 compare **robust training losses (Huber / L1)** and **training-only target winsorization** (evaluated against uncleaned chronological validation folds).

---

## 4. `market_index` & `quote_signal` Analysis

- **`market_index`:**
  - Peaks in May–June 2025 (**1.301 / 1.280**) and drops sharply in Aug–Oct 2025 (**0.981 / 0.893 / 0.958**).
  - In `validation.csv` (Nov–Dec 2025), `market_index` stays low (**0.919** in Nov, **0.935** in Dec), matching the Aug–Oct regime rather than Q2.
  - Missingness rises from **0.64%–0.88%** in Jan–Oct to **1.97%–2.17%** in Nov–Dec.
  - Correlation with `rpm` on clean data (`1 <= rpm <= 5`): Pearson $r = 0.1723$, Spearman $\rho = 0.1848$.
- **`quote_signal`:**
  - Stable across train and validation (monthly means **1.91–2.30** in train; **2.055** Nov, **2.048** Dec; 0 nulls).
  - Weak correlation with `rpm` ($r = 0.0984$, $\rho = 0.0931$ on clean data) and slight negative correlation with `distance` ($r = -0.0572$).
  - Does **not** appear to be a target-leaking proxy for `posted_rate` ($r = -0.0399$ with `posted_rate`), behaving instead like a noisy auxiliary market quote signal.

![Market and Quote Temporal Shift](../outputs/eda/05_market_and_quote_temporal_shift.png)

---

## 5. Geospatial Features & Unseen Validation Cities

- **City-to-Coordinate Consistency:** All **72** cities across `train-test.csv` + `validation.csv` have **0 inconsistent** `(lat, lon)` mappings (100% deterministic).
- **8 Unseen Cities in `validation.csv` (`outputs/unseen_city_analysis.csv`):**
  - `Allentown` (0.89 mi from `New York`, Northeast), `Charlotte` (86.2 mi from `Savannah`, Southeast), `Chicago` (78.9 mi from `Dayton`, Midwest_East), `Jackson` (80.5 mi from `New Orleans`, South_Central), `Knoxville` (74.8 mi from `Cincinnati`, Southeast), `Laredo` (230.2 mi from `Corpus Christi`, South_Central), `Norfolk` (83.7 mi from `Richmond`, Southeast), `San Diego` (89.3 mi from `Bakersfield`, West).
  - **Implication:** Raw city-name encoding alone will fail on ~1,400+ validation loads involving these 8 cities. Coordinate-based features (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_miles`, `circuity_ratio = distance / haversine_miles`, `bearing_deg`, `sin/cos(bearing)`, and coarse US `pickup_region` / `delivery_region`) generalize seamlessly to all 8 unseen cities.

![Unseen Cities Map](../outputs/eda/06_unseen_cities_map.png)

---

## 6. Temporal Validation Design

- **Experiment A (Train Jan–Aug 2025, Validate Sep 2025):** Tests a regime shift where `market_index` drops from `1.30` (May) / `0.98` (Aug) to `0.89` (Sep).
- **Experiment B (Train Jan–Sep 2025, Validate Oct 2025):** Tests a 1-month-ahead forecast under the low `market_index` (`0.96`) regime most similar to Nov–Dec (`0.92–0.93`).
- **Limitation:** Neither Sep nor Oct captures late-Q4 holiday seasonality (Thanksgiving / Christmas in Nov–Dec), and `train-test.csv` spans only 10 months of a single year (2025), so year-over-year December seasonality cannot be observed directly. Combining **Experiment A + Experiment B** (expanding-window chronological CV) provides the most realistic local proxy.

---

## 7. December Chart Compatibility & Feature Availability Matrix

`december-chart-inputs.csv` (31 rows, `Lexington -> Fort Wayne`, 360 mi, `Dry Van`, 32,000 lb) has only 7 columns (`pickup, delivery, distance, equipment, weight, date, predicted_rate`).

| Feature | `train-test.csv` | `validation.csv` | `december-chart-inputs.csv` | Classification |
|---|---|---|---|---|
| `load_id` | Available | Available | Missing | Excluded (Identifier) |
| `pickup`, `delivery` | Available | Available | Available | Available (Use via geo, not raw ID) |
| `pickup_lat/lon`, `delivery_lat/lon` | Available | Available | **Derivable** | Derivable (100% deterministic city lookup) |
| `distance`, `equipment`, `date` | Available | Available | Available | Available |
| `weight` | Available (nulls & negs) | Available (nulls & negs) | Available | Requires cleaning (`abs` + impute) |
| `market_index` | Available (374 nulls) | Available (249 nulls) | **Missing** | Missing in Dec chart; regime-shifted |
| `quote_signal` | Available | Available | **Missing** | Missing in Dec chart; weak signal |
| `posted_rate` | Available (Target) | Missing | Missing | Target |

**Recommended December Compatibility Solution:**
1. **Coordinates (`pickup_lat/lon`, `delivery_lat/lon`):** Deterministically derived from the verified `train-test.csv` city-coordinate lookup (`Lexington` and `Fort Wayne` both exist in `train-test.csv`, with 32 historical `Lexington -> Fort Wayne` rows).
2. **`market_index` and `quote_signal`:** In Phase 3, we should **benchmark two model variants** on chronological CV:
   - **Shared-schema model** (excluding `market_index` and `quote_signal`, using only features available/derivable across all 3 datasets), vs.
   - **Full-schema model** (including `market_index` and `quote_signal` for `validation.csv`, with principled median/model-consistent imputation or a shared-schema fallback for `december-chart-inputs.csv`).
   If the shared-schema model achieves nearly identical CV accuracy, a single unified model across both `validation.csv` and `december-chart-inputs.csv` is cleaner and avoids any imputation assumptions on the December chart.
