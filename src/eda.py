from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "eda"


def run_eda() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["month"] = va["date_dt"].dt.to_period("M").astype(str)
    tr["dow"] = tr["date_dt"].dt.day_name()
    tr["dow_num"] = tr["date_dt"].dt.dayofweek
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["lane"] = tr["pickup"] + " -> " + tr["delivery"]

    # 1. Target & RPM summary
    rate_q = tr["posted_rate"].quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0])
    rpm_q = tr["rpm"].quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0])

    # 2. Outlier investigation (> $5/mi and > $10/mi, and < $1/mi)
    gt5 = tr[tr["rpm"] > 5.0].copy()
    gt10 = tr[tr["rpm"] > 10.0].copy()
    lt1 = tr[tr["rpm"] < 1.0].copy()

    # Compare gt5 vs normal (1 <= rpm <= 5)
    normal = tr[(tr["rpm"] >= 1.0) & (tr["rpm"] <= 5.0)]
    outlier_summary = pd.DataFrame({
        "group": ["rpm < 1.0", "1.0 <= rpm <= 5.0", "rpm > 5.0", "rpm > 10.0"],
        "count": [len(lt1), len(normal), len(gt5), len(gt10)],
        "pct_of_train": [len(lt1)/len(tr)*100, len(normal)/len(tr)*100, len(gt5)/len(tr)*100, len(gt10)/len(tr)*100],
        "mean_distance": [lt1["distance"].mean(), normal["distance"].mean(), gt5["distance"].mean(), gt10["distance"].mean()],
        "median_distance": [lt1["distance"].median(), normal["distance"].median(), gt5["distance"].median(), gt10["distance"].median()],
        "mean_weight_abs": [lt1["weight"].abs().mean(), normal["weight"].abs().mean(), gt5["weight"].abs().mean(), gt10["weight"].abs().mean()],
        "mean_market_index": [lt1["market_index"].mean(), normal["market_index"].mean(), gt5["market_index"].mean(), gt10["market_index"].mean()],
        "mean_quote_signal": [lt1["quote_signal"].mean(), normal["quote_signal"].mean(), gt5["quote_signal"].mean(), gt10["quote_signal"].mean()],
        "mean_posted_rate": [lt1["posted_rate"].mean(), normal["posted_rate"].mean(), gt5["posted_rate"].mean(), gt10["posted_rate"].mean()],
        "median_posted_rate": [lt1["posted_rate"].median(), normal["posted_rate"].median(), gt5["posted_rate"].median(), gt10["posted_rate"].median()],
        "neg_weight_pct": [(lt1["weight"] < 0).mean()*100, (normal["weight"] < 0).mean()*100, (gt5["weight"] < 0).mean()*100, (gt10["weight"] < 0).mean()*100],
    })
    outlier_summary.to_csv(OUT_DIR / "outlier_group_summary.csv", index=False)

    # Check if gt5/gt10 cluster by equipment, month, or specific lanes
    gt5_equip = gt5["equipment"].value_counts(normalize=True).to_dict()
    tr_equip = tr["equipment"].value_counts(normalize=True).to_dict()
    gt5_months = gt5["month"].value_counts().sort_index().to_dict()
    gt10_sample = gt10[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]].head(15)
    gt10_sample.to_csv(OUT_DIR / "rpm_gt10_sample.csv", index=False)

    # Check same-lane comparison for gt10 loads
    gt10_lanes = gt10["lane"].unique()
    same_lane_normal = tr[(tr["lane"].isin(gt10_lanes)) & (tr["rpm"] <= 5.0)]
    lane_cmp = pd.DataFrame({
        "gt10_mean_rpm": gt10.groupby("lane")["rpm"].mean(),
        "gt10_count": gt10.groupby("lane")["rpm"].count(),
        "normal_lane_median_rpm": same_lane_normal.groupby("lane")["rpm"].median(),
        "normal_lane_count": same_lane_normal.groupby("lane")["rpm"].count(),
    }).reset_index()
    lane_cmp.to_csv(OUT_DIR / "gt10_same_lane_comparison.csv", index=False)

    # 3. Monthly variation
    monthly = tr.groupby("month").agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        median_rpm=("rpm", "median"),
        mean_dist=("distance", "mean"),
        mean_mkt=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    ).reset_index()
    monthly.to_csv(OUT_DIR / "monthly_summary.csv", index=False)

    # 4. Day-of-week variation
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = tr.groupby("dow").agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        median_rpm=("rpm", "median"),
    ).reindex(dow_order).reset_index()
    dow.to_csv(OUT_DIR / "dow_summary.csv", index=False)

    # 5. Equipment variation
    equip = tr.groupby("equipment").agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        median_rpm=("rpm", "median"),
        mean_dist=("distance", "mean"),
        gt5_pct=("rpm", lambda s: (s > 5.0).mean() * 100),
    ).reset_index()
    equip.to_csv(OUT_DIR / "equipment_summary.csv", index=False)

    # 6. Distance-wise variation (bins)
    tr["dist_bin"] = pd.cut(tr["distance"], bins=[0, 250, 500, 1000, 1500, 2000, 4000])
    dist_bin = tr.groupby("dist_bin", observed=False).agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rpm", "mean"),
        median_rpm=("rpm", "median"),
        gt5_pct=("rpm", lambda s: (s > 5.0).mean() * 100),
    ).reset_index()
    dist_bin.to_csv(OUT_DIR / "distance_bin_summary.csv", index=False)

    # 7. Lane-wise variation (top 15 lanes by volume)
    lanes = tr.groupby("lane").agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        std_rpm=("rpm", "std"),
        median_rpm=("rpm", "median"),
        mean_dist=("distance", "mean"),
    ).sort_values("count", ascending=False).head(15).reset_index()
    lanes.to_csv(OUT_DIR / "top_lanes_summary.csv", index=False)

    # --- Visualizations ---
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # Plot 1: Target & RPM distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(tr["posted_rate"].clip(upper=8000), bins=60, color="#064A56", alpha=0.85)
    axes[0].set_title("posted_rate (clipped at $8,000)")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")

    axes[1].hist(np.log1p(tr["posted_rate"]), bins=60, color="#1F7A8C", alpha=0.85)
    axes[1].set_title("log1p(posted_rate)")
    axes[1].set_xlabel("log1p(posted_rate)")

    axes[2].hist(tr["rpm"].clip(upper=6.0), bins=60, color="#BF4E30", alpha=0.85)
    axes[2].axvline(5.0, color="black", linestyle="--", linewidth=1, label="$5/mi")
    axes[2].set_title("Rate per Mile (clipped at $6/mi)")
    axes[2].set_xlabel("posted_rate / distance ($/mi)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_target_and_rpm_distributions.png")
    plt.close(fig)

    # Plot 2: Monthly & DOW trends
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(monthly["month"], monthly["median_rpm"], marker="o", color="#064A56", label="Median RPM")
    axes[0].plot(monthly["month"], monthly["mean_rpm"], marker="s", color="#BF4E30", linestyle="--", label="Mean RPM")
    axes[0].set_title("Monthly Rate-per-Mile Trend (Jan-Oct 2025)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set_ylabel("$/mile")
    axes[0].legend()

    axes[1].bar(dow["dow"], dow["median_rpm"], color="#1F7A8C", alpha=0.9)
    axes[1].set_title("Median Rate-per-Mile by Day of Week")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_ylabel("Median $/mile")
    axes[1].set_ylim(dow["median_rpm"].min() * 0.95, dow["median_rpm"].max() * 1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_temporal_patterns.png")
    plt.close(fig)

    # Plot 3: Distance vs Rate & RPM by Equipment
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for eq, col in [("Dry Van", "#064A56"), ("Reefer", "#1F7A8C"), ("Flatbed", "#BF4E30")]:
        sub = tr[tr["equipment"] == eq].sample(n=min(3000, (tr["equipment"] == eq).sum()), random_state=42)
        axes[0].scatter(sub["distance"], sub["posted_rate"], s=6, alpha=0.25, color=col, label=eq)
        axes[1].scatter(sub["distance"], sub["rpm"].clip(upper=6.0), s=6, alpha=0.25, color=col, label=eq)
    axes[0].set_title("Distance vs posted_rate by Equipment")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend()

    axes[1].set_title("Distance vs Rate-per-Mile (clipped $6/mi)")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("$/mile")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_distance_equipment_relationship.png")
    plt.close(fig)

    print("=== EDA SUMMARY ===")
    print("posted_rate quantiles:\n", rate_q.to_dict())
    print("rpm quantiles:\n", rpm_q.to_dict())
    print("\nOutlier groups:\n", outlier_summary.to_string(index=False))
    print("\ngt5 equipment share:", gt5_equip, "vs overall:", tr_equip)
    print("gt5 by month:", gt5_months)
    print("\nMonthly summary:\n", monthly.to_string(index=False))
    print("\nDOW summary:\n", dow.to_string(index=False))
    print("\nEquipment summary:\n", equip.to_string(index=False))
    print("\nDistance bin summary:\n", dist_bin.to_string(index=False))
    return {"monthly": monthly, "dow": dow, "equip": equip, "outlier_summary": outlier_summary}


if __name__ == "__main__":
    run_eda()
