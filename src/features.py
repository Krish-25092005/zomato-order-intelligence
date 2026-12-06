"""Shared order-time features and preprocessing for ETA and cancellation models."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RAW_INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used",
]
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
    "promo_used", "hour", "peak_hour", "hour_sin", "hour_cos",
    "restaurant_frequency", "distance_rain", "rating", "avg_prep_min",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "price_tier", "distance_band"]


def build_features(df, freq_counts):
    """Return only allowed features; never fit statistics on input rows.

    freq_counts is learned from Part A training orders, then stored in the
    FunctionTransformer. Restaurant metadata is the fixed synthetic catalog.
    The simulator is assumed to expose prep_time_min as an estimate and
    rider_load as a current snapshot before dispatch, not post-outcome facts.
    """
    orders = df.loc[:, RAW_INPUTS].copy()
    restaurants = pd.read_csv("data/restaurants.csv")
    orders = orders.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one", sort=False)

    # Part A writes ISO timestamps; the API can also supply ISO timestamps.
    ts = pd.to_datetime(orders["order_ts"], format="ISO8601", errors="raise")
    orders["hour"] = ts.dt.hour
    orders["peak_hour"] = orders["hour"].between(19, 21).astype(int)
    angle = 2 * np.pi * orders["hour"] / 24
    orders["hour_sin"] = np.sin(angle)
    orders["hour_cos"] = np.cos(angle)

    orders["restaurant_frequency"] = orders["restaurant_id"].map(freq_counts).fillna(0)
    rainy = orders["weather"].isin(["rain", "heavy_rain"]).astype(float)
    rainy = rainy.where(orders["weather"].notna(), np.nan)
    orders["distance_rain"] = orders["distance_km"] * rainy
    orders["distance_band"] = pd.cut(
        orders["distance_km"], bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    )

    # Keep missing categorical values as np.nan for SimpleImputer.
    # Convert price tier to a string category rather than an ordinal number.
    for column in CATEGORICAL_FEATURES:
        values = orders[column].astype("object")
        orders[column] = values.map(lambda v: str(v) if pd.notna(v) else np.nan)
    return orders[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_feature_step(freq_counts):
    """First step of every saved prediction pipeline."""
    return FunctionTransformer(build_features, kw_args={"freq_counts": dict(freq_counts)})


def make_preprocessor(drop_first=True):
    """Create a fresh, unfitted preprocessor for fitting within each fold."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if drop_first else None,
                                  handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_pipeline(estimator, freq_counts, drop_first=True):
    """Return the common feature -> preprocess -> model pipeline."""
    return Pipeline([
        ("features", make_feature_step(freq_counts)),
        ("preprocess", make_preprocessor(drop_first)),
        ("model", estimator),
    ])
