from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Canonical regression metrics shared across all Phase 3 experiments."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    denom_abs = np.abs(yt)
    mape = float(np.mean(np.abs(yt - yp) / np.clip(denom_abs, 1e-9, None)) * 100.0)
    wape = float((np.sum(np.abs(yt - yp)) / np.clip(np.sum(denom_abs), 1e-9, None)) * 100.0)
    r2 = float(r2_score(yt, yp))

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "wape": wape,
        "r2": r2,
    }


def evaluate_predictions(
    y_true_rate: np.ndarray,
    y_pred_rate: np.ndarray,
    distance: np.ndarray,
) -> dict[str, float]:
    """Evaluate predictions on both posted_rate ($) and rate_per_mile ($/mi)."""
    yt_rate = np.asarray(y_true_rate, dtype=np.float64)
    yp_rate = np.asarray(y_pred_rate, dtype=np.float64)
    dist = np.asarray(distance, dtype=np.float64)

    yt_rpm = yt_rate / dist
    yp_rpm = yp_rate / dist

    rate_m = compute_regression_metrics(yt_rate, yp_rate)
    rpm_m = compute_regression_metrics(yt_rpm, yp_rpm)

    err_rate = yp_rate - yt_rate  # positive = overprediction, negative = underprediction

    return {
        "rate_mae": rate_m["mae"],
        "rate_rmse": rate_m["rmse"],
        "rate_mape": rate_m["mape"],
        "rate_wape": rate_m["wape"],
        "rate_r2": rate_m["r2"],
        "rpm_mae": rpm_m["mae"],
        "rpm_rmse": rpm_m["rmse"],
        "rpm_mape": rpm_m["mape"],
        "rpm_wape": rpm_m["wape"],
        "rpm_r2": rpm_m["r2"],
        "min_pred_rate": float(np.min(yp_rate)),
        "n_nonpositive_rate": int(np.sum(yp_rate <= 0.0)),
        "min_pred_rpm": float(np.min(yp_rpm)),
        "n_nonpositive_rpm": int(np.sum(yp_rpm <= 0.0)),
        "mean_error_pred_minus_actual": float(np.mean(err_rate)),
        "median_error_pred_minus_actual": float(np.median(err_rate)),
    }


def _slice_metrics_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(group_col, observed=False):
        if len(sub) == 0:
            continue
        rm = compute_regression_metrics(sub["actual_rate"].to_numpy(), sub["predicted_rate"].to_numpy())
        pm = compute_regression_metrics(sub["actual_rpm"].to_numpy(), sub["predicted_rpm"].to_numpy())
        err = sub["predicted_rate"] - sub["actual_rate"]
        rows.append(
            {
                group_col: str(key),
                "count": int(len(sub)),
                "share_pct": round(len(sub) / len(df) * 100.0, 2),
                "mean_actual_rate": round(float(sub["actual_rate"].mean()), 2),
                "mean_pred_rate": round(float(sub["predicted_rate"].mean()), 2),
                "rate_mae": round(rm["mae"], 2),
                "rate_rmse": round(rm["rmse"], 2),
                "rate_mape": round(rm["mape"], 2),
                "rate_wape": round(rm["wape"], 2),
                "rate_r2": round(rm["r2"], 4),
                "rpm_mae": round(pm["mae"], 4),
                "rpm_rmse": round(pm["rmse"], 4),
                "mean_bias_pred_minus_actual": round(float(err.mean()), 2),
                "median_bias_pred_minus_actual": round(float(err.median()), 2),
                "underpred_pct": round(float((err < 0).mean() * 100.0), 2),
            }
        )
    return pd.DataFrame(rows)


def run_error_analysis(
    pred_df: pd.DataFrame,
    raw_val_df: pd.DataFrame,
    out_dir: Path,
    candidate_label: str,
) -> dict[str, pd.DataFrame]:
    """Generate diagnostic plots and slice-level error tables for a candidate model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = raw_val_df.merge(
        pred_df[["load_id", "actual_rate", "predicted_rate", "actual_rpm", "predicted_rpm"]],
        on="load_id",
        how="inner",
    )
    if len(merged) != len(raw_val_df):
        raise ValueError("Mismatch merging predictions with raw validation dataframe.")

    merged["residual_pred_minus_actual"] = merged["predicted_rate"] - merged["actual_rate"]
    merged["abs_error"] = merged["residual_pred_minus_actual"].abs()
    merged["pct_error"] = merged["abs_error"] / merged["actual_rate"] * 100.0
    merged["rpm_residual"] = merged["predicted_rpm"] - merged["actual_rpm"]

    merged["distance_bucket"] = pd.cut(
        merged["distance"],
        bins=[0, 250, 500, 1000, 1500, 2000, 5000],
        labels=["<=250", "250-500", "500-1000", "1000-1500", "1500-2000", ">2000"],
    )
    merged["rpm_bucket"] = pd.cut(
        merged["actual_rpm"],
        bins=[0, 1.0, 2.0, 2.5, 3.5, 5.0, 100.0],
        labels=["<1.0", "1.0-2.0", "2.0-2.5", "2.5-3.5", "3.5-5.0", ">5.0"],
    )

    equip_df = _slice_metrics_table(merged, "equipment")
    dist_df = _slice_metrics_table(merged, "distance_bucket")
    rpm_df = _slice_metrics_table(merged, "rpm_bucket")

    err = merged["residual_pred_minus_actual"]
    under_mask = err < 0
    over_mask = err > 0
    bias_df = pd.DataFrame(
        [
            {
                "direction": "underprediction (pred < actual)",
                "count": int(under_mask.sum()),
                "pct": round(float(under_mask.mean() * 100.0), 2),
                "mean_abs_error": round(float(merged.loc[under_mask, "abs_error"].mean()), 2) if under_mask.any() else 0.0,
                "median_abs_error": round(float(merged.loc[under_mask, "abs_error"].median()), 2) if under_mask.any() else 0.0,
                "gt_500_count": int((err < -500).sum()),
                "gt_1000_count": int((err < -1000).sum()),
            },
            {
                "direction": "overprediction (pred > actual)",
                "count": int(over_mask.sum()),
                "pct": round(float(over_mask.mean() * 100.0), 2),
                "mean_abs_error": round(float(merged.loc[over_mask, "abs_error"].mean()), 2) if over_mask.any() else 0.0,
                "median_abs_error": round(float(merged.loc[over_mask, "abs_error"].median()), 2) if over_mask.any() else 0.0,
                "gt_500_count": int((err > 500).sum()),
                "gt_1000_count": int((err > 1000).sum()),
            },
        ]
    )

    top_errors = (
        merged.sort_values("abs_error", ascending=False)
        .head(25)[
            [
                "load_id",
                "date",
                "pickup",
                "delivery",
                "equipment",
                "distance",
                "weight",
                "market_index",
                "quote_signal",
                "actual_rate",
                "predicted_rate",
                "residual_pred_minus_actual",
                "abs_error",
                "actual_rpm",
                "predicted_rpm",
            ]
        ]
        .copy()
    )

    equip_df.to_csv(out_dir / "error_by_equipment.csv", index=False)
    dist_df.to_csv(out_dir / "error_by_distance_bucket.csv", index=False)
    rpm_df.to_csv(out_dir / "error_by_rpm_bucket.csv", index=False)
    bias_df.to_csv(out_dir / "under_vs_over_summary.csv", index=False)
    top_errors.to_csv(out_dir / "extreme_errors_top25.csv", index=False)

    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # Plot 1: Actual vs Predicted (posted_rate and rate_per_mile)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    max_rate = max(float(merged["actual_rate"].quantile(0.995)), float(merged["predicted_rate"].max()))
    axes[0].scatter(merged["actual_rate"], merged["predicted_rate"], s=8, alpha=0.25, color="#064A56")
    axes[0].plot([0, max_rate], [0, max_rate], "r--", linewidth=1.2, label="Ideal (y=x)")
    axes[0].set_xlim(0, max_rate * 1.03)
    axes[0].set_ylim(0, max_rate * 1.03)
    axes[0].set_title(f"{candidate_label}: Actual vs Predicted Rate")
    axes[0].set_xlabel("Actual posted_rate ($)")
    axes[0].set_ylabel("Predicted rate ($)")
    axes[0].legend()

    axes[1].scatter(merged["actual_rpm"].clip(upper=6.0), merged["predicted_rpm"].clip(upper=6.0), s=8, alpha=0.25, color="#1F7A8C")
    axes[1].plot([0, 6.0], [0, 6.0], "r--", linewidth=1.2, label="Ideal (y=x)")
    axes[1].set_title(f"{candidate_label}: Actual vs Predicted RPM (clipped $6/mi)")
    axes[1].set_xlabel("Actual rate_per_mile ($/mi)")
    axes[1].set_ylabel("Predicted rate_per_mile ($/mi)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "01_actual_vs_predicted.png")
    plt.close(fig)

    # Plot 2: Residual distribution & residual vs predicted
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    clipped_res = merged["residual_pred_minus_actual"].clip(lower=-1500, upper=1500)
    axes[0].hist(clipped_res, bins=60, color="#064A56", alpha=0.85)
    axes[0].axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"{candidate_label}: Residual Distribution (clipped ±$1,500)")
    axes[0].set_xlabel("Predicted - Actual ($)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(merged["predicted_rate"], clipped_res, s=8, alpha=0.25, color="#BF4E30")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title(f"{candidate_label}: Residual vs Predicted Rate")
    axes[1].set_xlabel("Predicted rate ($)")
    axes[1].set_ylabel("Residual (Pred - Actual, clipped)")
    fig.tight_layout()
    fig.savefig(out_dir / "02_residual_distribution.png")
    plt.close(fig)

    # Plot 3: Slice errors (equipment, distance bucket, rpm bucket)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].bar(equip_df["equipment"], equip_df["rate_mae"], color="#064A56", alpha=0.9)
    axes[0].set_title("Rate MAE by Equipment ($)")
    axes[0].set_ylabel("MAE ($)")

    axes[1].bar(dist_df["distance_bucket"], dist_df["rate_wape"], color="#1F7A8C", alpha=0.9)
    axes[1].set_title("Rate WAPE by Distance Bucket (%)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_ylabel("WAPE (%)")

    axes[2].bar(rpm_df["rpm_bucket"], rpm_df["rate_mae"], color="#BF4E30", alpha=0.9)
    axes[2].set_title("Rate MAE by Actual RPM Bucket ($)")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].set_ylabel("MAE ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "03_error_by_slices.png")
    plt.close(fig)

    return {
        "equipment": equip_df,
        "distance": dist_df,
        "rpm": rpm_df,
        "bias": bias_df,
        "top_errors": top_errors,
    }
