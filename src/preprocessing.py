from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CityCoordinateLookupImputer(BaseEstimator, TransformerMixin):
    """Learn deterministic city -> (lat, lon) mapping from training data only.

    Existing non-null coordinates (such as unseen cities in validation.csv) are
    preserved untouched; missing coordinate columns or values (such as in
    december-chart-inputs.csv) are filled using the training lookup.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "CityCoordinateLookupImputer":
        records: list[pd.DataFrame] = []
        for city_col, lat_col, lon_col in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if {city_col, lat_col, lon_col}.issubset(X.columns):
                sub = X[[city_col, lat_col, lon_col]].dropna().copy()
                sub.columns = ["city", "lat", "lon"]
                records.append(sub)

        if not records:
            raise ValueError("Training dataframe must contain city coordinate columns.")

        all_coords = pd.concat(records, ignore_index=True)
        grouped = all_coords.groupby("city", as_index=True)[["lat", "lon"]].median()
        self.city_coords_: dict[str, tuple[float, float]] = {
            str(city): (float(row["lat"]), float(row["lon"]))
            for city, row in grouped.iterrows()
        }
        self.fallback_lat_: float = float(all_coords["lat"].median())
        self.fallback_lon_: float = float(all_coords["lon"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "city_coords_"):
            raise RuntimeError("CityCoordinateLookupImputer must be fitted before transform.")

        df = X.copy()
        for city_col, lat_col, lon_col in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if lat_col not in df.columns:
                df[lat_col] = np.nan
            if lon_col not in df.columns:
                df[lon_col] = np.nan

            lat_vals = pd.to_numeric(df[lat_col], errors="coerce")
            lon_vals = pd.to_numeric(df[lon_col], errors="coerce")

            missing_mask = lat_vals.isna() | lon_vals.isna()
            if missing_mask.any():
                cities = df.loc[missing_mask, city_col].astype(str)
                mapped_lat = cities.map(
                    lambda c: self.city_coords_.get(c, (self.fallback_lat_, self.fallback_lon_))[0]
                )
                mapped_lon = cities.map(
                    lambda c: self.city_coords_.get(c, (self.fallback_lat_, self.fallback_lon_))[1]
                )
                lat_vals.loc[missing_mask] = lat_vals.loc[missing_mask].fillna(mapped_lat)
                lon_vals.loc[missing_mask] = lon_vals.loc[missing_mask].fillna(mapped_lon)

            df[lat_col] = lat_vals.astype(np.float64)
            df[lon_col] = lon_vals.astype(np.float64)

        return df


class WeightCleanerImputer(BaseEstimator, TransformerMixin):
    """Convert negative weights (sign-flip artifacts) to abs(weight) and impute nulls.

    Missingness indicator is created prior to imputation. Imputation medians are
    learned strictly from the training partition grouped by equipment type.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "WeightCleanerImputer":
        w_abs = pd.to_numeric(X["weight"], errors="coerce").abs()
        self.global_median_: float = float(w_abs.median())
        equip_medians = w_abs.groupby(X["equipment"].astype(str)).median()
        self.equipment_medians_: dict[str, float] = {
            str(k): float(v) for k, v in equip_medians.dropna().items()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "global_median_"):
            raise RuntimeError("WeightCleanerImputer must be fitted before transform.")

        df = X.copy()
        w_raw = pd.to_numeric(df["weight"], errors="coerce")
        df["weight_is_missing"] = w_raw.isna().astype(np.float64)
        w_abs = w_raw.abs()

        missing_mask = w_abs.isna()
        if missing_mask.any():
            fill_vals = (
                df.loc[missing_mask, "equipment"]
                .astype(str)
                .map(self.equipment_medians_)
                .fillna(self.global_median_)
            )
            w_abs.loc[missing_mask] = fill_vals

        df["weight_abs"] = w_abs.astype(np.float64)
        return df


class MarketFeaturesImputer(BaseEstimator, TransformerMixin):
    """Handle conditional market_index and quote_signal features for Full Schema.

    Never fabricates missing columns: raises if market_index or quote_signal are
    absent from the input dataframe.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "MarketFeaturesImputer":
        for col in ("market_index", "quote_signal"):
            if col not in X.columns:
                raise ValueError(f"Full schema requires column '{col}' during fit.")
        self.market_index_median_: float = float(
            pd.to_numeric(X["market_index"], errors="coerce").median()
        )
        self.quote_signal_median_: float = float(
            pd.to_numeric(X["quote_signal"], errors="coerce").median()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "market_index_median_"):
            raise RuntimeError("MarketFeaturesImputer must be fitted before transform.")

        df = X.copy()
        for col in ("market_index", "quote_signal"):
            if col not in df.columns:
                raise ValueError(
                    f"Full schema cannot transform dataframe missing '{col}'. "
                    "Use shared schema when market features are unavailable."
                )

        mkt = pd.to_numeric(df["market_index"], errors="coerce")
        df["market_index_is_missing"] = mkt.isna().astype(np.float64)
        df["market_index"] = mkt.fillna(self.market_index_median_).astype(np.float64)

        qs = pd.to_numeric(df["quote_signal"], errors="coerce")
        df["quote_signal"] = qs.fillna(self.quote_signal_median_).astype(np.float64)
        return df


class FreightPreprocessor(BaseEstimator, TransformerMixin):
    """Composable preprocessing step fitting all imputation strictly on train."""

    def __init__(self, include_market_features: bool = False) -> None:
        self.include_market_features = include_market_features

    def fit(self, X: pd.DataFrame, y=None) -> "FreightPreprocessor":
        self.city_imputer_ = CityCoordinateLookupImputer().fit(X, y)
        self.weight_imputer_ = WeightCleanerImputer().fit(X, y)
        if self.include_market_features:
            self.market_imputer_ = MarketFeaturesImputer().fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self.city_imputer_.transform(X)
        df = self.weight_imputer_.transform(df)
        if self.include_market_features:
            df = self.market_imputer_.transform(df)
        return df
