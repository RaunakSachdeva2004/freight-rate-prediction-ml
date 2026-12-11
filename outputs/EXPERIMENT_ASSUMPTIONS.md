# Phase 3 Experiment Log & Modeling Assumptions

- **Log File:** `outputs/experiment_log.csv` (append-only run history; 104 runs logged in Run `20261211_053549`).
- **Benchmark Summary:** `outputs/model_comparison.csv` (52 unique model × target × schema × loss configurations aggregated across September 2025 and October 2025).
- **Per-Split Metrics:** `outputs/validation_metrics.csv` (104 individual split evaluations).
- **Saved Predictions:** `outputs/predictions/<exp_id>.csv` (104 distinct files, never overwriting prior runs).

## Key Assumptions & Experimental Controls

1. **Random Seed & Determinism:** `SEED = 42` across all estimators and subsampling operations.
2. **Strict Chronological Splits (Zero Leakage):**
   - `sep_2025`: Train `2025-01-01`..`2025-08-31` (38,477 rows), Validate `2025-09-01`..`2025-09-30` (4,670 rows).
   - `oct_2025`: Train `2025-01-01`..`2025-09-30` (43,147 rows), Validate `2025-10-01`..`2025-10-31` (4,853 rows).
   - All imputation parameters (`CityCoordinateLookupImputer`, `WeightCleanerImputer`, `MarketFeaturesImputer`) and encoders (`OneHotEncoder`) are fitted strictly on each split's training partition.
   - November–December 2025 rows (`validation.csv`) are completely excluded from training and model selection.
3. **Negative Weight Treatment:** Based on Phase 2 evidence, negative `weight` values (~0.61% of train) match positive weights in distribution and are treated as sign-flip artifacts via `abs(weight)`, paired with `weight_is_missing` and equipment-grouped training-median imputation.
4. **Positivity Guarantee (No Arbitrary Clipping):** Raw predictions are never clipped post-hoc. Positivity is evaluated via `n_nonpositive_rate` and `min_pred_rate`, and mathematically guaranteed by the `log_rate_per_mile` target formulation (`exp(pred) * distance > 0`).
5. **Huber Loss Scale Parameterization:** Huber delta (`alpha` in LightGBM, `huber_slope` in XGBoost) is scaled to target units (`250.0` for `posted_rate`, `0.5` for `rate_per_mile`, `0.25` for `log_rate_per_mile`). For XGBoost `reg:pseudohubererror`, `base_score` is initialized to the training partition median to prevent gradient/hessian step instability on large-scale targets.
6. **Model Availability:** `CatBoost` is unavailable in the Python 3.13 environment (`catboost: False`) and was excluded cleanly. `RandomForest` (`criterion="squared_error"`, `n_estimators=150`, `max_depth=18`, `min_samples_leaf=5`) serves as the non-boosting baseline; `absolute_error` for RandomForest was omitted due to $O(N^2)$ exact-median split cost on ~40k rows.
7. **Evaluation Metric Disclaimer:** `score.py` is a format/positivity validator and December chart generator; Spotter's official hidden validation metric is undisclosed. All local metrics (`MAE`, `RMSE`, `MAPE`, `WAPE`, `R²`) are computed identically via `src/evaluate.py`.
