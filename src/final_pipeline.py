from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from src.benchmark import SEED, _build_estimator, _extract_target, _invert_target
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    CORE_NUMERIC_FEATURES,
    build_feature_pipeline,
)


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_OUT_DIR = ROOT / "data"
SCORER_OUT_DIR = ROOT / "scorer_results"

MODEL_NAME = "XGBoost"
OBJECTIVE = "reg:absoluteerror"
LOSS_NAME = "absolute_error"
TARGET_FORM = "log_rate_per_mile"
SCHEMA = "shared"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_benchmark_winner() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the selected configuration matches the saved Phase 3 benchmark results."""
    comp_path = ROOT / "outputs" / "model_comparison.csv"
    val_metrics_path = ROOT / "outputs" / "validation_metrics.csv"

    comp_df = pd.read_csv(comp_path)
    top_row = comp_df.iloc[0].to_dict()
    if (
        top_row["model_name"] != MODEL_NAME
        or top_row["target_formulation"] != TARGET_FORM
        or top_row["feature_config"] != SCHEMA
        or top_row["loss_function"] != LOSS_NAME
    ):
        raise RuntimeError(
            "Top model in outputs/model_comparison.csv does not match expected Phase 3 winner: "
            f"{top_row}"
        )

    vm_df = pd.read_csv(val_metrics_path)
    mask = (
        (vm_df["model_name"] == MODEL_NAME)
        & (vm_df["target_formulation"] == TARGET_FORM)
        & (vm_df["feature_config"] == SCHEMA)
        & (vm_df["loss_function"] == LOSS_NAME)
    )
    winner_splits = vm_df.loc[mask]
    sep_row = winner_splits[winner_splits["split_id"] == "sep_2025"].iloc[0].to_dict()
    oct_row = winner_splits[winner_splits["split_id"] == "oct_2025"].iloc[0].to_dict()
    return top_row, sep_row, oct_row


def _distribution_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p01": round(float(np.percentile(arr, 1)), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_final_pipeline() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCORER_OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = ROOT / "train-test.csv"
    val_path = ROOT / "validation.csv"
    template_path = ROOT / "validation-predictions-template.csv"
    dec_input_path = ROOT / "december-chart-inputs.csv"

    input_hashes_before = {
        train_path.name: _sha256(train_path),
        val_path.name: _sha256(val_path),
        template_path.name: _sha256(template_path),
        dec_input_path.name: _sha256(dec_input_path),
    }

    # 1. Verify benchmark winner & read original datasets
    top_comp, sep_metrics, oct_metrics = _verify_benchmark_winner()
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    template_df = pd.read_csv(template_path)
    dec_df = pd.read_csv(dec_input_path)

    # Strict development data guards (Jan-Oct 2025 only, no Nov-Dec, no missing/nonpositive target)
    train_dates = pd.to_datetime(train_df["date"])
    if (train_dates >= pd.Timestamp("2025-11-01")).any():
        raise ValueError("Training dataset unexpectedly contains Nov-Dec 2025 dates.")
    if len(train_df) != 48_000:
        raise ValueError(f"Expected 48,000 rows in train-test.csv, found {len(train_df)}")
    if train_df["posted_rate"].isna().any() or (train_df["posted_rate"] <= 0).any():
        raise ValueError("Invalid posted_rate values in training data.")
    if train_df["distance"].isna().any() or (train_df["distance"] <= 0).any():
        raise ValueError("Invalid distance values in training data.")

    # Verify external validation alignment with template
    if len(val_df) != 12_000 or len(template_df) != 12_000:
        raise ValueError("Expected 12,000 rows in validation.csv and validation-predictions-template.csv.")
    if not val_df["load_id"].equals(template_df["load_id"]):
        raise ValueError("validation.csv load_id order does not match validation-predictions-template.csv.")

    # 2. Build and fit the shared feature pipeline on ALL Jan-Oct 2025 development data
    feature_pipeline = build_feature_pipeline(schema=SCHEMA)
    X_train = feature_pipeline.fit_transform(train_df)
    if X_train.isna().any().any():
        raise ValueError("NaNs detected in fitted X_train feature matrix.")

    y_train = _extract_target(train_df, TARGET_FORM)
    if not np.isfinite(y_train).all():
        raise ValueError("Non-finite values in transformed target y_train.")

    # 3. Instantiate and train final XGBoost model with exact Phase 3 hyperparameters
    model = _build_estimator(MODEL_NAME, LOSS_NAME, TARGET_FORM)
    params = model.get_params()
    assert params["objective"] == OBJECTIVE, f"Unexpected objective: {params['objective']}"
    assert params["random_state"] == SEED, f"Unexpected random_state: {params['random_state']}"

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_sec = round(time.perf_counter() - t0, 3)

    # In-sample sanity check (not used as validation metric)
    train_pred_rate = _invert_target(
        model.predict(X_train),
        train_df["distance"].to_numpy(dtype=np.float64),
        TARGET_FORM,
    )

    # 4. External validation predictions (validation.csv -> validation_predictions.csv)
    X_val_ext = feature_pipeline.transform(val_df)
    if list(X_val_ext.columns) != list(X_train.columns):
        raise ValueError("Feature column mismatch on validation.csv.")
    if X_val_ext.isna().any().any():
        raise ValueError("NaNs detected in transformed validation.csv feature matrix.")

    val_pred_log_rpm = model.predict(X_val_ext)
    val_dist = val_df["distance"].to_numpy(dtype=np.float64)
    val_pred_rate = _invert_target(val_pred_log_rpm, val_dist, TARGET_FORM)

    if len(val_pred_rate) != 12_000:
        raise ValueError(f"Expected 12,000 validation predictions, got {len(val_pred_rate)}")
    if not np.isfinite(val_pred_rate).all():
        raise ValueError("Non-finite values in external validation predictions.")
    if (val_pred_rate <= 0.0).any():
        raise ValueError("Non-positive values in external validation predictions.")

    val_sub = pd.DataFrame(
        {
            "load_id": template_df["load_id"],
            "predicted_rate": val_pred_rate,
        }
    )
    val_out_path = ROOT / "validation_predictions.csv"
    val_sub.to_csv(val_out_path, index=False)

    # 5. December chart predictions (december-chart-inputs.csv -> data/december_chart_inputs.csv)
    X_dec = feature_pipeline.transform(dec_df)
    if list(X_dec.columns) != list(X_train.columns):
        raise ValueError("Feature column mismatch on december-chart-inputs.csv.")
    if X_dec.isna().any().any():
        raise ValueError("NaNs detected in transformed december-chart-inputs.csv feature matrix.")

    dec_pred_log_rpm = model.predict(X_dec)
    dec_dist = dec_df["distance"].to_numpy(dtype=np.float64)
    dec_pred_rate = _invert_target(dec_pred_log_rpm, dec_dist, TARGET_FORM)

    if len(dec_pred_rate) != 31:
        raise ValueError(f"Expected 31 December predictions, got {len(dec_pred_rate)}")
    if not np.isfinite(dec_pred_rate).all():
        raise ValueError("Non-finite values in December predictions.")
    if (dec_pred_rate <= 0.0).any():
        raise ValueError("Non-positive values in December predictions.")

    dec_out_df = dec_df[
        ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    ].copy()
    dec_out_df["predicted_rate"] = dec_pred_rate
    dec_out_path = DATA_OUT_DIR / "december_chart_inputs.csv"
    dec_out_df.to_csv(dec_out_path, index=False)

    # 6. Save model, fitted pipeline, feature config, metadata, and training summary
    joblib_model_path = MODELS_DIR / "final_model.joblib"
    xgb_json_path = MODELS_DIR / "final_xgb_model.json"
    pipeline_path = MODELS_DIR / "fitted_feature_pipeline.joblib"
    feature_cfg_path = MODELS_DIR / "feature_config.json"
    metadata_path = MODELS_DIR / "model_metadata.json"
    summary_path = MODELS_DIR / "training_summary.json"

    joblib.dump(model, joblib_model_path)
    model.save_model(xgb_json_path)
    joblib.dump(feature_pipeline, pipeline_path)

    preprocess_step = feature_pipeline.named_steps["preprocess"]
    city_coords = preprocess_step.city_imputer_.city_coords_
    equip_medians = preprocess_step.weight_imputer_.equipment_medians_

    feature_config = {
        "schema": SCHEMA,
        "n_encoded_features": int(X_train.shape[1]),
        "encoded_feature_names": list(X_train.columns),
        "core_numeric_features": list(CORE_NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "excluded_columns": [
            "load_id",
            "pickup",
            "delivery",
            "market_index",
            "quote_signal",
            "posted_rate",
        ],
        "negative_weight_handling": "abs(weight) + weight_is_missing + equipment-grouped training median imputation",
        "coordinate_lookup_cities_count": len(city_coords),
        "december_lane_lookup_coords": {
            "Lexington": list(city_coords["Lexington"]),
            "Fort Wayne": list(city_coords["Fort Wayne"]),
        },
        "weight_equipment_medians": equip_medians,
        "weight_global_median": preprocess_step.weight_imputer_.global_median_,
    }
    feature_cfg_path.write_text(json.dumps(feature_config, indent=2), encoding="utf-8")

    # Clean JSON-serializable hyperparameter dict
    serializable_params = {
        k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
        for k, v in params.items()
    }
    run_ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_metadata = {
        "created_utc": run_ts_utc,
        "algorithm": MODEL_NAME,
        "estimator_class": "xgboost.XGBRegressor",
        "objective": OBJECTIVE,
        "loss_function": LOSS_NAME,
        "target_formulation": TARGET_FORM,
        "target_definition": "log(posted_rate / distance)",
        "inverse_transform": "exp(predicted_log_rate_per_mile) * distance",
        "feature_config": SCHEMA,
        "random_seed": SEED,
        "hyperparameters": serializable_params,
        "training_data": {
            "file": "train-test.csv",
            "rows": int(len(train_df)),
            "date_min": str(train_dates.min().date()),
            "date_max": str(train_dates.max().date()),
            "unique_dates": int(train_dates.nunique()),
            "n_features": int(X_train.shape[1]),
        },
        "library_versions": {
            "python": sys.version.split()[0],
            "xgboost": xgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "input_sha256": input_hashes_before,
        "artifacts": {
            "final_model_joblib": str(joblib_model_path.relative_to(ROOT)).replace("\\", "/"),
            "final_model_xgb_json": str(xgb_json_path.relative_to(ROOT)).replace("\\", "/"),
            "fitted_feature_pipeline": str(pipeline_path.relative_to(ROOT)).replace("\\", "/"),
            "feature_config": str(feature_cfg_path.relative_to(ROOT)).replace("\\", "/"),
        },
    }
    metadata_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    # 7. Run official score.py
    score_cmd = [
        sys.executable,
        str(ROOT / "score.py"),
        "--predictions",
        str(val_out_path),
        "--december-predictions",
        str(dec_out_path),
        "--output-dir",
        str(SCORER_OUT_DIR),
    ]
    proc = subprocess.run(score_cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"score.py failed with exit code {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    chart_path = SCORER_OUT_DIR / "candidate_december.png"
    if not chart_path.is_file() or chart_path.stat().st_size == 0:
        raise RuntimeError(f"Expected chart missing or empty: {chart_path}")

    # Verify original input CSV files were not modified
    for fname, before_hash in input_hashes_before.items():
        after_hash = _sha256(ROOT / fname)
        if after_hash != before_hash:
            raise RuntimeError(f"Original dataset modified unexpectedly: {fname}")

    val_rpm = val_pred_rate / val_dist
    dec_rpm = dec_pred_rate / dec_dist

    training_summary = {
        "created_utc": run_ts_utc,
        "train_time_sec": train_time_sec,
        "train_rows": int(len(train_df)),
        "n_features": int(X_train.shape[1]),
        "train_actual_rate_stats": _distribution_stats(train_df["posted_rate"].to_numpy(dtype=np.float64)),
        "train_insample_pred_rate_stats": _distribution_stats(train_pred_rate),
        "phase3_cv_validation": {
            "mean_across_sep_oct": {
                "rate_mae": float(top_comp["mean_rate_mae"]),
                "rate_rmse": float(top_comp["mean_rate_rmse"]),
                "rate_mape": float(top_comp["mean_rate_mape"]),
                "rate_wape": float(top_comp["mean_rate_wape"]),
                "rate_r2": float(top_comp["mean_rate_r2"]),
                "rpm_mae": float(top_comp["mean_rpm_mae"]),
                "rpm_rmse": float(top_comp["mean_rpm_rmse"]),
            },
            "sep_2025": {
                "train_rows": int(sep_metrics["train_rows"]),
                "val_rows": int(sep_metrics["val_rows"]),
                "rate_mae": round(float(sep_metrics["rate_mae"]), 4),
                "rate_rmse": round(float(sep_metrics["rate_rmse"]), 4),
                "rate_mape": round(float(sep_metrics["rate_mape"]), 4),
                "rate_wape": round(float(sep_metrics["rate_wape"]), 4),
                "rate_r2": round(float(sep_metrics["rate_r2"]), 5),
                "rpm_mae": round(float(sep_metrics["rpm_mae"]), 5),
                "rpm_rmse": round(float(sep_metrics["rpm_rmse"]), 5),
            },
            "oct_2025": {
                "train_rows": int(oct_metrics["train_rows"]),
                "val_rows": int(oct_metrics["val_rows"]),
                "rate_mae": round(float(oct_metrics["rate_mae"]), 4),
                "rate_rmse": round(float(oct_metrics["rate_rmse"]), 4),
                "rate_mape": round(float(oct_metrics["rate_mape"]), 4),
                "rate_wape": round(float(oct_metrics["rate_wape"]), 4),
                "rate_r2": round(float(oct_metrics["rate_r2"]), 5),
                "rpm_mae": round(float(oct_metrics["rpm_mae"]), 5),
                "rpm_rmse": round(float(oct_metrics["rpm_rmse"]), 5),
            },
        },
        "external_validation_predictions": {
            "output_file": "validation_predictions.csv",
            "rate_stats": _distribution_stats(val_pred_rate),
            "rpm_stats": _distribution_stats(val_rpm),
            "n_nonfinite": int((~np.isfinite(val_pred_rate)).sum()),
            "n_nonpositive": int((val_pred_rate <= 0).sum()),
        },
        "december_chart_predictions": {
            "output_file": "data/december_chart_inputs.csv",
            "rate_stats": _distribution_stats(dec_pred_rate),
            "rpm_stats": _distribution_stats(dec_rpm),
            "n_nonfinite": int((~np.isfinite(dec_pred_rate)).sum()),
            "n_nonpositive": int((dec_pred_rate <= 0).sum()),
            "daily_predictions": [
                {
                    "date": str(d),
                    "predicted_rate": round(float(r), 4),
                    "predicted_rpm": round(float(m), 5),
                }
                for d, r, m in zip(dec_out_df["date"], dec_pred_rate, dec_rpm)
            ],
        },
        "scorer_result": {
            "command": "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv",
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "chart_path": "scorer_results/candidate_december.png",
            "chart_bytes": int(chart_path.stat().st_size),
        },
    }
    summary_path.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")

    print("=== PHASE 4 FINAL PIPELINE COMPLETE ===")
    print(f"Model trained on {len(train_df):,} rows ({train_dates.min().date()} to {train_dates.max().date()}) in {train_time_sec:.2f}s")
    print(f"Features: {X_train.shape[1]} ({SCHEMA} schema)")
    print(
        f"Validation predictions: {val_out_path.name} ({len(val_sub):,} rows) | "
        f"min=${val_pred_rate.min():.2f}, median=${np.median(val_pred_rate):.2f}, "
        f"mean=${val_pred_rate.mean():.2f}, max=${val_pred_rate.max():.2f}"
    )
    print(
        f"December predictions: {dec_out_path.relative_to(ROOT)} ({len(dec_out_df)} rows) | "
        f"min=${dec_pred_rate.min():.2f}, median=${np.median(dec_pred_rate):.2f}, "
        f"mean=${dec_pred_rate.mean():.2f}, max=${dec_pred_rate.max():.2f}"
    )
    print("\n--- score.py output ---")
    print(proc.stdout.strip())


if __name__ == "__main__":
    run_final_pipeline()
