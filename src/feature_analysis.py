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


def haversine_miles(lat1, lon1, lat2, lon2):
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def assign_us_region(lat: pd.Series, lon: pd.Series) -> pd.Series:
    # Coarse US freight regions based on lat/lon
    conds = [
        (lon <= -114.0),                                  # West / Pacific
        (lon > -114.0) & (lon <= -102.0),                 # Mountain
        (lon > -102.0) & (lon <= -89.0) & (lat < 36.5),   # South Central
        (lon > -102.0) & (lon <= -89.0) & (lat >= 36.5),  # Midwest West
        (lon > -89.0) & (lon <= -80.0) & (lat >= 37.5),   # Midwest East
        (lon > -89.0) & (lat < 37.5),                     # Southeast
    ]
    choices = ["West", "Mountain", "South_Central", "Midwest_West", "Midwest_East", "Southeast"]
    return pd.Series(np.select(conds, choices, default="Northeast"), index=lat.index)


def run_feature_analysis() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va["month"] = va["date_dt"].dt.to_period("M").astype(str)
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    # --- 1. Market index & Quote signal analysis ---
    print("=== MARKET INDEX & QUOTE SIGNAL ===")
    mkt_tr = tr.groupby("month").agg(
        mkt_mean=("market_index", "mean"),
        mkt_std=("market_index", "std"),
        mkt_null_pct=("market_index", lambda s: s.isna().mean() * 100),
        quote_mean=("quote_signal", "mean"),
        quote_std=("quote_signal", "std"),
        rpm_median=("rpm", "median"),
    ).reset_index()
    mkt_va = va.groupby("month").agg(
        mkt_mean=("market_index", "mean"),
        mkt_std=("market_index", "std"),
        mkt_null_pct=("market_index", lambda s: s.isna().mean() * 100),
        quote_mean=("quote_signal", "mean"),
        quote_std=("quote_signal", "std"),
    ).reset_index()
    mkt_va["rpm_median"] = np.nan

    temporal_df = pd.concat([mkt_tr, mkt_va], ignore_index=True)
    temporal_df["dataset"] = np.where(temporal_df["rpm_median"].notna(), "train-test", "validation")
    temporal_df.to_csv(OUT_DIR / "temporal_shift_analysis.csv", index=False)
    print(temporal_df.to_string(index=False))

    # Correlations on clean (1 <= rpm <= 5) vs full train
    clean = tr[(tr["rpm"] >= 1.0) & (tr["rpm"] <= 5.0)]
    print("\nCorrelations (Full vs Clean 1<=rpm<=5):")
    for col in ["market_index", "quote_signal"]:
        print(f"  {col:14s} | Full: rate_r={tr[col].corr(tr['posted_rate']):.4f}, rpm_r={tr[col].corr(tr['rpm']):.4f}, rpm_rho={tr[col].corr(tr['rpm'], method='spearman'):.4f}")
        print(f"  {col:14s} | Clean: rate_r={clean[col].corr(clean['posted_rate']):.4f}, rpm_r={clean[col].corr(clean['rpm']):.4f}, rpm_rho={clean[col].corr(clean['rpm'], method='spearman'):.4f}")

    # Quote signal vs equipment & distance
    print("\nquote_signal by equipment (train):", tr.groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())
    print("quote_signal corr with distance:", tr["quote_signal"].corr(tr["distance"]))

    # --- 2. Geospatial engineering & unseen cities ---
    for df in (tr, va):
        df["dlat"] = df["delivery_lat"] - df["pickup_lat"]
        df["dlon"] = df["delivery_lon"] - df["pickup_lon"]
        df["haversine_miles"] = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
        df["circuity_ratio"] = df["distance"] / df["haversine_miles"].clip(lower=1.0)
        df["dist_diff"] = df["distance"] - df["haversine_miles"]
        df["bearing_deg"] = bearing_deg(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
        df["pickup_region"] = assign_us_region(df["pickup_lat"], df["pickup_lon"])
        df["delivery_region"] = assign_us_region(df["delivery_lat"], df["delivery_lon"])

    print("\n=== GEOSPATIAL SUMMARY (Train) ===")
    print("Circuity ratio quantiles:", tr["circuity_ratio"].quantile([0.01, 0.25, 0.5, 0.75, 0.99]).to_dict())
    print("Pickup region RPM median:\n", tr.groupby("pickup_region")["rpm"].agg(["count", "median", "mean"]).to_string())

    tr_cities = set(tr["pickup"]).union(set(tr["delivery"]))
    va_cities = set(va["pickup"]).union(set(va["delivery"]))
    unseen_cities = sorted(va_cities - tr_cities)

    # Nearest training city for each unseen city
    tr_city_coords = pd.concat([
        tr[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
        tr[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
    ]).drop_duplicates("city").set_index("city")

    va_city_coords = pd.concat([
        va[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
        va[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
    ]).drop_duplicates("city").set_index("city")

    unseen_rows = []
    for c in unseen_cities:
        lat, lon = va_city_coords.loc[c, ["lat", "lon"]]
        dists = haversine_miles(lat, lon, tr_city_coords["lat"], tr_city_coords["lon"])
        nearest = dists.idxmin()
        n_pick = int((va["pickup"] == c).sum())
        n_del = int((va["delivery"] == c).sum())
        reg = assign_us_region(pd.Series([lat]), pd.Series([lon])).iloc[0]
        unseen_rows.append({
            "city": c, "lat": lat, "lon": lon, "region": reg,
            "val_pickup_count": n_pick, "val_delivery_count": n_del,
            "nearest_train_city": nearest, "dist_to_nearest_train_miles": round(float(dists.min()), 2),
        })
    unseen_df = pd.DataFrame(unseen_rows)
    unseen_df.to_csv(OUT_DIR / "unseen_city_analysis.csv", index=False)
    print("\nUnseen validation cities:\n", unseen_df.to_string(index=False))

    # --- 3. December chart compatibility ---
    lex_tr = tr[(tr["pickup"] == "Lexington") & (tr["delivery"] == "Fort Wayne")]
    lex_va = va[(va["pickup"] == "Lexington") & (va["delivery"] == "Fort Wayne")]
    print(f"\nLexington -> Fort Wayne: train={len(lex_tr)} rows (rpm median={lex_tr['rpm'].median():.3f}, dist={lex_tr['distance'].unique()[:3]}), val={len(lex_va)} rows")
    dec_va = va[va["month"] == "2025-12"]
    print(f"Validation Dec 2025: n={len(dec_va)}, market_index mean={dec_va['market_index'].mean():.4f} (nulls={dec_va['market_index'].isna().sum()}), quote_signal mean={dec_va['quote_signal'].mean():.4f}")

    # --- 4. Feature availability matrix ---
    matrix = [
        ("load_id", "Available", "Available", "Missing", "Excluded (Identifier)"),
        ("pickup", "Available", "Available", "Available", "Available (High-cardinality / 8 unseen in val)"),
        ("delivery", "Available", "Available", "Available", "Available (High-cardinality / 8 unseen in val)"),
        ("pickup_lat", "Available", "Available", "Derivable", "Derivable (Deterministic city->coord lookup)"),
        ("pickup_lon", "Available", "Available", "Derivable", "Derivable (Deterministic city->coord lookup)"),
        ("delivery_lat", "Available", "Available", "Derivable", "Derivable (Deterministic city->coord lookup)"),
        ("delivery_lon", "Available", "Available", "Derivable", "Derivable (Deterministic city->coord lookup)"),
        ("distance", "Available", "Available", "Available", "Available"),
        ("equipment", "Available", "Available", "Available", "Available"),
        ("weight", "Available (300 nulls, 292 neg)", "Available (165 nulls, 145 neg)", "Available", "Requires cleaning (abs/null handling)"),
        ("date", "Available", "Available", "Available", "Available (Derive calendar/cyclical features)"),
        ("market_index", "Available (374 nulls)", "Available (249 nulls)", "Missing", "Potentially unsafe/Missing in Dec chart; regime shift"),
        ("quote_signal", "Available", "Available", "Missing", "Missing in Dec chart; investigate utility vs schema mismatch"),
        ("posted_rate", "Available (Target)", "Missing (Target)", "Missing (Target)", "Target variable"),
    ]
    mat_df = pd.DataFrame(matrix, columns=["feature", "train_test", "validation", "december_chart", "classification"])
    mat_df.to_csv(OUT_DIR / "feature_availability_matrix.csv", index=False)

    # --- Plots ---
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(temporal_df["month"], temporal_df["mkt_mean"], marker="o", color="#064A56", label="market_index mean")
    axes[0].axvline(9.5, color="red", linestyle="--", linewidth=1, label="Train/Val boundary")
    axes[0].set_title("Monthly market_index Trajectory (Train vs Val)")
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].legend()

    axes[1].plot(temporal_df["month"], temporal_df["quote_mean"], marker="s", color="#BF4E30", label="quote_signal mean")
    axes[1].axvline(9.5, color="red", linestyle="--", linewidth=1, label="Train/Val boundary")
    axes[1].set_title("Monthly quote_signal Trajectory (Train vs Val)")
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(EDA_DIR / "05_market_and_quote_temporal_shift.png")
    plt.close(fig)

    # Geo map of train vs unseen val cities
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(tr_city_coords["lon"], tr_city_coords["lat"], s=35, color="#064A56", alpha=0.75, label="Train cities (64)")
    ax.scatter(unseen_df["lon"], unseen_df["lat"], s=80, color="#BF4E30", marker="^", label="Unseen Val cities (8)")
    for _, r in unseen_df.iterrows():
        ax.annotate(r["city"], (r["lon"], r["lat"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title("Geographic Distribution: Training Cities vs Unseen Validation Cities")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EDA_DIR / "06_unseen_cities_map.png")
    plt.close(fig)


if __name__ == "__main__":
    run_feature_analysis()
