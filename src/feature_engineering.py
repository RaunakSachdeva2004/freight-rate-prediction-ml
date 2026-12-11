from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.preprocessing import FreightPreprocessor


CORE_NUMERIC_FEATURES: list[str] = [
    "distance",
    "log_distance",
    "weight_abs",
    "weight_is_missing",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "haversine_miles",
    "circuity_ratio",
    "dist_diff",
    "bearing_sin",
    "bearing_cos",
    "month",
    "day_of_week",
    "is_weekend",
    "day_of_year",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]

MARKET_NUMERIC_FEATURES: list[str] = [
    "market_index",
    "market_index_is_missing",
    "quote_signal",
]

CATEGORICAL_FEATURES: list[str] = [
    "equipment",
    "pickup_region",
    "delivery_region",
]


def compute_haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * r_miles * np.arcsin(np.sqrt(a))


def compute_bearing_deg(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute initial forward azimuth (bearing) in degrees [0, 360)."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def assign_us_region(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Map coordinates to coarse US freight regions consistent with Phase 2 EDA."""
    conds = [
        (lon <= -114.0),
        (lon > -114.0) & (lon <= -102.0),
        (lon > -102.0) & (lon <= -89.0) & (lat < 36.5),
        (lon > -102.0) & (lon <= -89.0) & (lat >= 36.5),
        (lon > -89.0) & (lon <= -80.0) & (lat >= 37.5),
        (lon > -89.0) & (lat < 37.5),
    ]
    choices = [
        "West",
        "Mountain",
        "South_Central",
        "Midwest_West",
        "Midwest_East",
        "Southeast",
    ]
    return pd.Series(np.select(conds, choices, default="Northeast"), index=lat.index, dtype="object")


class FreightFeatureTransformer(BaseEstimator, TransformerMixin):
    """Engineer geospatial, distance, calendar, and cyclical features deterministically."""

    def __init__(self, include_market_features: bool = False) -> None:
        self.include_market_features = include_market_features

    def fit(self, X: pd.DataFrame, y=None) -> "FreightFeatureTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)

        distance = pd.to_numeric(X["distance"], errors="coerce").astype(np.float64)
        out["distance"] = distance
        out["log_distance"] = np.log(np.clip(distance, 1.0, None))
        out["weight_abs"] = pd.to_numeric(X["weight_abs"], errors="coerce").astype(np.float64)
        out["weight_is_missing"] = pd.to_numeric(X["weight_is_missing"], errors="coerce").astype(np.float64)

        p_lat = pd.to_numeric(X["pickup_lat"], errors="coerce").astype(np.float64)
        p_lon = pd.to_numeric(X["pickup_lon"], errors="coerce").astype(np.float64)
        d_lat = pd.to_numeric(X["delivery_lat"], errors="coerce").astype(np.float64)
        d_lon = pd.to_numeric(X["delivery_lon"], errors="coerce").astype(np.float64)

        out["pickup_lat"] = p_lat
        out["pickup_lon"] = p_lon
        out["delivery_lat"] = d_lat
        out["delivery_lon"] = d_lon
        out["dlat"] = d_lat - p_lat
        out["dlon"] = d_lon - p_lon

        hav = compute_haversine_miles(p_lat, p_lon, d_lat, d_lon)
        out["haversine_miles"] = hav
        out["circuity_ratio"] = distance / np.clip(hav, 1.0, None)
        out["dist_diff"] = distance - hav

        bearing_rad = np.radians(compute_bearing_deg(p_lat, p_lon, d_lat, d_lon))
        out["bearing_sin"] = np.sin(bearing_rad)
        out["bearing_cos"] = np.cos(bearing_rad)

        out["equipment"] = X["equipment"].astype(str)
        out["pickup_region"] = assign_us_region(p_lat, p_lon)
        out["delivery_region"] = assign_us_region(d_lat, d_lon)

        dt = pd.to_datetime(X["date"])
        month = dt.dt.month.astype(np.float64)
        dow = dt.dt.dayofweek.astype(np.float64)
        doy = dt.dt.dayofyear.astype(np.float64)

        out["month"] = month
        out["day_of_week"] = dow
        out["is_weekend"] = (dow >= 5).astype(np.float64)
        out["day_of_year"] = doy

        out["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
        out["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["doy_sin"] = np.sin(2.0 * np.pi * (doy - 1.0) / 365.25)
        out["doy_cos"] = np.cos(2.0 * np.pi * (doy - 1.0) / 365.25)

        if self.include_market_features:
            for col in MARKET_NUMERIC_FEATURES:
                out[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float64)

        return out


def build_feature_pipeline(schema: Literal["shared", "full"] = "shared") -> Pipeline:
    """Build an sklearn-compatible preprocessing + feature engineering + encoding pipeline."""
    if schema not in ("shared", "full"):
        raise ValueError(f"Unsupported schema '{schema}'. Expected 'shared' or 'full'.")

    include_market = schema == "full"
    numeric_cols = list(CORE_NUMERIC_FEATURES) + (list(MARKET_NUMERIC_FEATURES) if include_market else [])

    encoder = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    encoder.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("preprocess", FreightPreprocessor(include_market_features=include_market)),
            ("engineer", FreightFeatureTransformer(include_market_features=include_market)),
            ("encode", encoder),
        ]
    )
