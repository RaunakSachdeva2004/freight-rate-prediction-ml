from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
import xgboost as xgb

from src.evaluate import evaluate_predictions, run_error_analysis
from src.feature_engineering import build_feature_pipeline
from src.validation import CHRONOLOGICAL_SPLITS, split_chronological


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
PRED_DIR = OUT_DIR / "predictions"
ERR_DIR = OUT_DIR / "error_analysis"
SEED = 42


def _build_estimator(
    model_name: str, loss_name: str, target_form: str, y_train_median: float | None = None
) -> Any:
    """Instantiate deterministic regressor for a given model, loss, and target scale."""
    huber_delta = {
        "posted_rate": 250.0,
        "rate_per_mile": 0.5,
        "log_rate_per_mile": 0.25,
    }[target_form]

    if model_name == "LightGBM":
        obj_map = {
            "squared_error": {"objective": "regression"},
            "absolute_error": {"objective": "regression_l1"},
            "huber": {"objective": "huber", "alpha": huber_delta},
        }
        return lgb.LGBMRegressor(
            **obj_map[loss_name],
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )

    if model_name == "XGBoost":
        obj_map: dict[str, Any] = {
            "squared_error": {"objective": "reg:squarederror"},
            "absolute_error": {"objective": "reg:absoluteerror"},
            "huber": {
                "objective": "reg:pseudohubererror",
                "huber_slope": huber_delta,
                "base_score": float(y_train_median) if y_train_median is not None else 0.5,
            },
        }
        return xgb.XGBRegressor(
            **obj_map[loss_name],
            n_estimators=600,
            learning_rate=0.05,
            max_depth=7,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        )

    if model_name == "HistGradientBoosting":
        if loss_name not in ("squared_error", "absolute_error"):
            raise ValueError(f"HistGradientBoosting does not support loss '{loss_name}'.")
        return HistGradientBoostingRegressor(
            loss=loss_name,
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )

    if model_name == "RandomForest":
        if loss_name != "squared_error":
            raise ValueError(f"RandomForest baseline configured for squared_error only, got '{loss_name}'.")
        return RandomForestRegressor(
            criterion="squared_error",
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=SEED,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model_name: {model_name}")


def _extract_target(df: pd.DataFrame, target_form: str) -> np.ndarray:
    rate = df["posted_rate"].to_numpy(dtype=np.float64)
    dist = df["distance"].to_numpy(dtype=np.float64)
    if target_form == "posted_rate":
        return rate
    if target_form == "rate_per_mile":
        return rate / dist
    if target_form == "log_rate_per_mile":
        return np.log(rate / dist)
    raise ValueError(f"Unknown target formulation: {target_form}")


def _invert_target(y_pred: np.ndarray, dist: np.ndarray, target_form: str) -> np.ndarray:
    """Convert raw model predictions back to posted_rate ($) without arbitrary clipping."""
    pred = np.asarray(y_pred, dtype=np.float64)
    if target_form == "posted_rate":
        return pred
    if target_form == "rate_per_mile":
        return pred * dist
    if target_form == "log_rate_per_mile":
        return np.exp(pred) * dist
    raise ValueError(f"Unknown target formulation: {target_form}")


def _get_model_loss_grid(target_form: str) -> list[tuple[str, str]]:
    grid = [
        ("LightGBM", "squared_error"),
        ("LightGBM", "absolute_error"),
        ("LightGBM", "huber"),
        ("XGBoost", "squared_error"),
        ("XGBoost", "absolute_error"),
        ("XGBoost", "huber"),
        ("HistGradientBoosting", "squared_error"),
        ("HistGradientBoosting", "absolute_error"),
    ]
    if target_form in ("posted_rate", "rate_per_mile"):
        grid.append(("RandomForest", "squared_error"))
    return grid


def _verify_schema_consistency(raw_df: pd.DataFrame) -> None:
    """Verify shared pipeline transforms train, validation.csv, and december-chart-inputs.csv consistently."""
    dec_df = pd.read_csv(ROOT / "december-chart-inputs.csv")
    val_ext_df = pd.read_csv(ROOT / "validation.csv")
    pipe = build_feature_pipeline(schema="shared")
    X_tr = pipe.fit_transform(raw_df.iloc[:1000])
    X_val = pipe.transform(val_ext_df.iloc[:500])
    X_dec = pipe.transform(dec_df)
    assert list(X_tr.columns) == list(X_val.columns) == list(X_dec.columns), "Column mismatch across datasets!"
    assert not X_tr.isna().any().any(), "NaNs in transformed train!"
    assert not X_val.isna().any().any(), "NaNs in transformed validation.csv!"
    assert not X_dec.isna().any().any(), "NaNs in transformed december-chart-inputs.csv!"
    print(
        f"[Schema Check] Shared pipeline verified across train, validation.csv, and december-chart-inputs.csv "
        f"({X_dec.shape[1]} features, 0 NaNs)."
    )


def run_benchmark() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    ERR_DIR.mkdir(parents=True, exist_ok=True)

    catboost_available = importlib.util.find_spec("catboost") is not None
    print(f"Environment check | SEED={SEED} | catboost_available={catboost_available}")

    raw_df = pd.read_csv(ROOT / "train-test.csv")
    _verify_schema_consistency(raw_df)

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    records: list[dict[str, Any]] = []
    target_forms = ("posted_rate", "rate_per_mile", "log_rate_per_mile")
    schemas = ("shared", "full")

    # Precompute feature matrices per (split, schema) so all models see identical features
    feature_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for split in CHRONOLOGICAL_SPLITS:
        train_df, val_df = split_chronological(raw_df, split)
        for schema in schemas:
            pipe = build_feature_pipeline(schema=schema)  # type: ignore[arg-type]
            X_train = pipe.fit_transform(train_df)
            X_val = pipe.transform(val_df)
            feature_cache[(split.split_id, schema)] = (train_df, val_df, X_train, X_val)
            print(
                f"Prepared split={split.split_id} schema={schema} | "
                f"X_train={X_train.shape}, X_val={X_val.shape}"
            )

    total_runs = sum(len(_get_model_loss_grid(tf)) for tf in target_forms) * len(schemas) * len(CHRONOLOGICAL_SPLITS)
    run_idx = 0

    for split in CHRONOLOGICAL_SPLITS:
        for schema in schemas:
            train_df, val_df, X_train, X_val = feature_cache[(split.split_id, schema)]
            val_dist = val_df["distance"].to_numpy(dtype=np.float64)
            y_val_rate = val_df["posted_rate"].to_numpy(dtype=np.float64)

            for target_form in target_forms:
                y_train = _extract_target(train_df, target_form)
                y_train_med = float(np.median(y_train))
                for model_name, loss_name in _get_model_loss_grid(target_form):
                    run_idx += 1
                    exp_id = f"{split.split_id}__{schema}__{target_form}__{model_name}__{loss_name}"
                    est = _build_estimator(model_name, loss_name, target_form, y_train_median=y_train_med)

                    t0 = time.perf_counter()
                    est.fit(X_train, y_train)
                    train_sec = time.perf_counter() - t0

                    raw_pred = est.predict(X_val)
                    pred_rate = _invert_target(raw_pred, val_dist, target_form)

                    metrics = evaluate_predictions(y_val_rate, pred_rate, val_dist)

                    # Save predictions without overwriting prior experiments (use timestamp suffix if collision)
                    pred_path = PRED_DIR / f"{exp_id}.csv"
                    if pred_path.exists():
                        pred_path = PRED_DIR / f"{exp_id}__{run_ts}.csv"

                    pred_out = pd.DataFrame(
                        {
                            "load_id": val_df["load_id"],
                            "date": val_df["date"],
                            "distance": val_dist,
                            "actual_rate": y_val_rate,
                            "predicted_rate": pred_rate,
                            "actual_rpm": y_val_rate / val_dist,
                            "predicted_rpm": pred_rate / val_dist,
                        }
                    )
                    pred_out.to_csv(pred_path, index=False)

                    row = {
                        "run_timestamp_utc": run_ts,
                        "exp_id": exp_id,
                        "model_name": model_name,
                        "target_formulation": target_form,
                        "feature_config": schema,
                        "loss_function": loss_name,
                        "train_period": split.train_period,
                        "val_period": split.val_period,
                        "split_id": split.split_id,
                        "train_rows": len(train_df),
                        "val_rows": len(val_df),
                        "n_features": X_train.shape[1],
                        "train_time_sec": round(train_sec, 3),
                        **metrics,
                        "predictions_path": str(pred_path.relative_to(ROOT)).replace("\\", "/"),
                    }
                    records.append(row)
                    print(
                        f"[{run_idx:03d}/{total_runs}] {exp_id} | "
                        f"MAE=${metrics['rate_mae']:.2f} RMSE=${metrics['rate_rmse']:.2f} "
                        f"WAPE={metrics['rate_wape']:.2f}% R2={metrics['rate_r2']:.4f} "
                        f"minPred=${metrics['min_pred_rate']:.2f} ({train_sec:.2f}s)"
                    )

    val_metrics_df = pd.DataFrame(records)
    val_metrics_df.to_csv(OUT_DIR / "validation_metrics.csv", index=False)

    # Append to experiment log (preserving history across runs)
    log_path = OUT_DIR / "experiment_log.csv"
    if log_path.exists():
        prev = pd.read_csv(log_path)
        pd.concat([prev, val_metrics_df], ignore_index=True).to_csv(log_path, index=False)
    else:
        val_metrics_df.to_csv(log_path, index=False)

    # Build model_comparison.csv summarizing Sep, Oct, and Mean across both chronological splits
    group_cols = ["model_name", "target_formulation", "feature_config", "loss_function"]
    sep_df = val_metrics_df[val_metrics_df["split_id"] == "sep_2025"].set_index(group_cols)
    oct_df = val_metrics_df[val_metrics_df["split_id"] == "oct_2025"].set_index(group_cols)

    comp_rows = []
    metric_keys = [
        "rate_mae", "rate_rmse", "rate_mape", "rate_wape", "rate_r2",
        "rpm_mae", "rpm_rmse", "rpm_mape", "rpm_wape", "rpm_r2",
        "train_time_sec", "n_nonpositive_rate", "min_pred_rate",
    ]
    for key in sep_df.index:
        s_row = sep_df.loc[key]
        o_row = oct_df.loc[key]
        entry = {
            "model_name": key[0],
            "target_formulation": key[1],
            "feature_config": key[2],
            "loss_function": key[3],
            "mean_rate_mae": round(float((s_row["rate_mae"] + o_row["rate_mae"]) / 2.0), 3),
            "mean_rate_rmse": round(float((s_row["rate_rmse"] + o_row["rate_rmse"]) / 2.0), 3),
            "mean_rate_mape": round(float((s_row["rate_mape"] + o_row["rate_mape"]) / 2.0), 3),
            "mean_rate_wape": round(float((s_row["rate_wape"] + o_row["rate_wape"]) / 2.0), 3),
            "mean_rate_r2": round(float((s_row["rate_r2"] + o_row["rate_r2"]) / 2.0), 5),
            "mean_rpm_mae": round(float((s_row["rpm_mae"] + o_row["rpm_mae"]) / 2.0), 5),
            "mean_rpm_rmse": round(float((s_row["rpm_rmse"] + o_row["rpm_rmse"]) / 2.0), 5),
            "mean_rpm_mape": round(float((s_row["rpm_mape"] + o_row["rpm_mape"]) / 2.0), 3),
            "mean_rpm_wape": round(float((s_row["rpm_wape"] + o_row["rpm_wape"]) / 2.0), 3),
            "mean_rpm_r2": round(float((s_row["rpm_r2"] + o_row["rpm_r2"]) / 2.0), 5),
            "total_n_nonpositive_rate": int(s_row["n_nonpositive_rate"] + o_row["n_nonpositive_rate"]),
            "min_pred_rate_across_splits": round(float(min(s_row["min_pred_rate"], o_row["min_pred_rate"])), 3),
            "mean_train_time_sec": round(float((s_row["train_time_sec"] + o_row["train_time_sec"]) / 2.0), 3),
        }
        for mk in ["rate_mae", "rate_rmse", "rate_mape", "rate_wape", "rate_r2", "rpm_mae", "rpm_rmse"]:
            entry[f"sep_{mk}"] = round(float(s_row[mk]), 4)
            entry[f"oct_{mk}"] = round(float(o_row[mk]), 4)
        comp_rows.append(entry)

    comp_df = pd.DataFrame(comp_rows).sort_values("mean_rate_mae", ascending=True).reset_index(drop=True)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # Error analysis on top Shared Schema and top Full Schema candidates (October 2025 & September 2025)
    best_shared = comp_df[comp_df["feature_config"] == "shared"].iloc[0]
    best_full = comp_df[comp_df["feature_config"] == "full"].iloc[0]

    for tag, best_row in [("best_shared", best_shared), ("best_full", best_full)]:
        for split in CHRONOLOGICAL_SPLITS:
            exp_id = (
                f"{split.split_id}__{best_row['feature_config']}__{best_row['target_formulation']}"
                f"__{best_row['model_name']}__{best_row['loss_function']}"
            )
            pred_row = val_metrics_df[val_metrics_df["exp_id"] == exp_id].iloc[0]
            pred_df = pd.read_csv(ROOT / pred_row["predictions_path"])
            _, raw_val_df = split_chronological(raw_df, split)
            label = (
                f"{best_row['model_name']} ({best_row['feature_config']}, "
                f"{best_row['target_formulation']}, {best_row['loss_function']}, {split.val_period})"
            )
            run_error_analysis(
                pred_df=pred_df,
                raw_val_df=raw_val_df,
                out_dir=ERR_DIR / f"{tag}_{split.split_id}",
                candidate_label=label,
            )

    # Save feature importance for best_shared and best_full on oct_2025
    fi_rows = []
    for tag, best_row in [("best_shared", best_shared), ("best_full", best_full)]:
        train_df, _, X_train, _ = feature_cache[("oct_2025", best_row["feature_config"])]
        y_train = _extract_target(train_df, best_row["target_formulation"])
        est = _build_estimator(
            best_row["model_name"],
            best_row["loss_function"],
            best_row["target_formulation"],
            y_train_median=float(np.median(y_train)),
        )
        est.fit(X_train, y_train)
        if hasattr(est, "feature_importances_"):
            imp = est.feature_importances_
            for feat, val in zip(X_train.columns, imp):
                fi_rows.append({"candidate": tag, "feature": feat, "importance": float(val)})
    if fi_rows:
        pd.DataFrame(fi_rows).to_csv(OUT_DIR / "top_candidate_feature_importance.csv", index=False)

    print("\n=== BENCHMARK COMPLETE ===")
    print("Top 10 configurations by mean Rate MAE:")
    cols_show = [
        "model_name", "target_formulation", "feature_config", "loss_function",
        "mean_rate_mae", "mean_rate_rmse", "mean_rate_wape", "mean_rate_r2",
        "mean_rpm_mae", "total_n_nonpositive_rate",
    ]
    print(comp_df[cols_show].head(10).to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
