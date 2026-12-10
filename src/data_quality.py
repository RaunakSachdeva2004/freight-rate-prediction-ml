from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
EDA_DIR = OUT_DIR / "eda"


def run_data_quality() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["month"] = va["date_dt"].dt.to_period("M").astype(str)
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    audit_rows = []

    # 1. Negative & missing weight investigation
    for name, df in [("train-test", tr), ("validation", va)]:
        n = len(df)
        audit_rows.append({
            "dataset": name, "check": "missing_weight",
            "count": int(df["weight"].isna().sum()),
            "pct": round(df["weight"].isna().mean() * 100, 3),
            "details": "NaN weight rows"
        })
        audit_rows.append({
            "dataset": name, "check": "negative_weight",
            "count": int((df["weight"] < 0).sum()),
            "pct": round((df["weight"] < 0).mean() * 100, 3),
            "details": f"min={df['weight'].min()}, max_neg={df.loc[df['weight'] < 0, 'weight'].max()}"
        })
        audit_rows.append({
            "dataset": name, "check": "missing_market_index",
            "count": int(df["market_index"].isna().sum()),
            "pct": round(df["market_index"].isna().mean() * 100, 3),
            "details": "NaN market_index rows"
        })

    # Compare representations A, B, C, D on train-test
    tr["w_A_signed"] = tr["weight"]
    tr["w_B_abs"] = tr["weight"].abs()
    tr["w_C_nan"] = tr["weight"].where(tr["weight"] >= 0, np.nan)
    tr["w_D_is_neg"] = (tr["weight"] < 0).astype(int)
    tr["w_D_is_missing"] = tr["weight"].isna().astype(int)

    neg = tr[tr["weight"] < 0]
    pos = tr[tr["weight"] > 0]
    mis = tr[tr["weight"].isna()]

    print("=== NEGATIVE WEIGHT INVESTIGATION ===")
    for label, sub in [("weight > 0", pos), ("weight < 0", neg), ("weight is NaN", mis)]:
        print(f"{label:14s} | n={len(sub):5d} | abs(weight) mean={sub['weight'].abs().mean():.1f}, median={sub['weight'].abs().median():.1f} | "
              f"posted_rate mean={sub['posted_rate'].mean():.2f}, median={sub['posted_rate'].median():.2f} | "
              f"rpm mean={sub['rpm'].mean():.3f}, median={sub['rpm'].median():.3f} | "
              f"dist mean={sub['distance'].mean():.1f}")

    # Check equipment, month, rate distribution for negative weights
    print("\nNegative weight equipment share (train):", neg["equipment"].value_counts(normalize=True).round(4).to_dict())
    print("Positive weight equipment share (train):", pos["equipment"].value_counts(normalize=True).round(4).to_dict())
    print("Negative weight by month (train):", neg["month"].value_counts().sort_index().to_dict())
    print("Negative weight by month (val):", va[va["weight"] < 0]["month"].value_counts().sort_index().to_dict())

    # Correlation comparison for A, B, C, D with posted_rate and rpm
    rep_stats = []
    for col in ["w_A_signed", "w_B_abs", "w_C_nan", "w_D_is_neg"]:
        valid = tr[[col, "posted_rate", "rpm"]].dropna()
        rep_stats.append({
            "representation": col,
            "non_null": len(valid),
            "pearson_rate": valid[col].corr(valid["posted_rate"], method="pearson"),
            "spearman_rate": valid[col].corr(valid["posted_rate"], method="spearman"),
            "pearson_rpm": valid[col].corr(valid["rpm"], method="pearson"),
            "spearman_rpm": valid[col].corr(valid["rpm"], method="spearman"),
        })
    rep_df = pd.DataFrame(rep_stats)
    print("\nWeight representation correlations:\n", rep_df.to_string(index=False))

    # Plot weight comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(pos["weight"], bins=40, alpha=0.6, label="weight > 0", density=True, color="#064A56")
    axes[0].hist(neg["weight"].abs(), bins=40, alpha=0.6, label="abs(weight < 0)", density=True, color="#BF4E30")
    axes[0].set_title("Distribution: Positive Weight vs |Negative Weight|")
    axes[0].set_xlabel("Weight (lb)")
    axes[0].legend()

    axes[1].boxplot([pos["rpm"].clip(upper=5), neg["rpm"].clip(upper=5), mis["rpm"].clip(upper=5)],
                    tick_labels=["weight > 0", "weight < 0", "weight NaN"])
    axes[1].set_title("Rate-per-Mile by Weight Validity Group")
    axes[1].set_ylabel("RPM ($/mi, clipped at 5)")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "04_negative_weight_investigation.png")
    plt.close(fig)

    # 2. City-to-coordinate consistency check across train + val
    all_df = pd.concat([
        tr[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
        tr[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        va[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
        va[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
    ], ignore_index=True)

    city_coords = all_df.groupby("city").agg(
        n_obs=("lat", "count"),
        n_unique_lat=("lat", "nunique"),
        n_unique_lon=("lon", "nunique"),
        lat=("lat", "first"),
        lon=("lon", "first"),
    ).reset_index()
    inconsistent = city_coords[(city_coords["n_unique_lat"] > 1) | (city_coords["n_unique_lon"] > 1)]
    print(f"\nCity-to-coordinate consistency: {len(city_coords)} total cities, {len(inconsistent)} inconsistent.")
    audit_rows.append({
        "dataset": "train+validation",
        "check": "inconsistent_city_coords",
        "count": int(len(inconsistent)),
        "pct": round(len(inconsistent) / len(city_coords) * 100, 3),
        "details": "Cities with >1 (lat, lon) mapping"
    })

    # Check distance vs duplicates
    audit_rows.append({
        "dataset": "train-test",
        "check": "exact_duplicate_rows_excl_id",
        "count": int(tr.drop(columns=["load_id", "date_dt", "month", "rpm", "w_A_signed", "w_B_abs", "w_C_nan", "w_D_is_neg", "w_D_is_missing"]).duplicated().sum()),
        "pct": 0.0,
        "details": "Exact feature+target duplicates"
    })
    audit_rows.append({
        "dataset": "train-test",
        "check": "rpm_gt_5",
        "count": int((tr["rpm"] > 5.0).sum()),
        "pct": round((tr["rpm"] > 5.0).mean() * 100, 3),
        "details": "posted_rate / distance > $5/mi"
    })
    audit_rows.append({
        "dataset": "train-test",
        "check": "rpm_gt_10",
        "count": int((tr["rpm"] > 10.0).sum()),
        "pct": round((tr["rpm"] > 10.0).mean() * 100, 3),
        "details": "posted_rate / distance > $10/mi"
    })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUT_DIR / "data_quality_audit.csv", index=False)
    print("\nSaved outputs/data_quality_audit.csv")


if __name__ == "__main__":
    run_data_quality()
