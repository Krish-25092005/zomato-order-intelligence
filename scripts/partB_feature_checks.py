"""Verify reusable Part B features using training orders only."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features import (
    RAW_INPUTS, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    build_features, make_pipeline,
)


def main():
    train_path = Path("data/train.csv")
    train = pd.read_csv(train_path)
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    assert sum(freq_counts.values()) == len(train)
    features = build_features(train, freq_counts)
    assert len(features) == len(train)
    assert list(features.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert features["peak_hour"].equals(features["hour"].between(19, 21).astype(int))
    assert np.allclose(features["hour_sin"] ** 2 + features["hour_cos"] ** 2, 1)
    excluded = {"order_id", "customer_id", "restaurant_id", "order_ts", "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"}
    assert excluded.isdisjoint(features.columns)
    pipeline = make_pipeline(LinearRegression(), freq_counts, drop_first=True)
    pipeline[:-1].fit(train, train["delivery_time_min"])
    X = pipeline[:-1].transform(train)
    if hasattr(X, "toarray"):
        X = X.toarray()
    assert np.isfinite(X).all(), "Missing or infinite transformed features"
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
    expected_rank = X.shape[1] + 1
    assert rank == expected_rank, f"Rank-deficient design: {rank}/{expected_rank}"
    print("Training rows:", len(train))
    print("Raw serving inputs:", len(RAW_INPUTS))
    print("Engineered features:", len(features.columns))
    print("Numeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Transformed feature count (linear):", X.shape[1])
    print(f"Design matrix rank including intercept: {rank}/{expected_rank}")
    print("Training data SHA-256:", hashlib.sha256(train_path.read_bytes()).hexdigest())
    print("Feature leakage, missing values and full-rank checks passed.")
    print("No test data loaded or used.")


if __name__ == "__main__":
    main()
