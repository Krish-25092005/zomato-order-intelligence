
"""Clean raw synthetic orders and validate their structure."""

import pandas as pd


MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

EXPECTED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
}


def audit_counts(df, stage):
    """Return row count and missing cells in the audited columns."""

    return {
        "stage": stage,
        "rows": len(df),
        "missing_cells": int(
            df[MISSING_COLUMNS].isna().sum().sum()
        ),
    }


def clean_orders(df):
    """Apply the four prescribed cleaning steps."""

    df = df.copy()

    audit_log = [
        audit_counts(df, "Raw data")
    ]

    # STEP 1: Remove exact duplicates.

    df = df.drop_duplicates(keep="first").copy()

    audit_log.append(
        audit_counts(df, "1. Remove exact duplicates")
    )

    # STEP 2: Standardise strings.

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[column] = df[column].map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    df["city"] = (
        df["city"]
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    df["weather"] = df["weather"].replace("NA", pd.NA)

    audit_log.append(
        audit_counts(df, "2. Standardise strings")
    )

    # STEP 3: Correct currency and timestamp types.

    values = df["order_value_inr"].astype("string")

    values = (
        values
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(
        values,
        errors="raise"
    ).astype(float)

    # Identify both timestamp formats separately.

    timestamps = df["order_ts"].astype("string")

    year_first = timestamps.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}",
        na=False
    )

    day_first = timestamps.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}",
        na=False
    )

    assert (year_first | day_first).all(), (
        "Unexpected timestamp format"
    )

    parsed = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    parsed.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise"
    )

    parsed.loc[day_first] = pd.to_datetime(
        timestamps.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    df["order_ts"] = parsed

    audit_log.append(
        audit_counts(df, "3. Correct data types")
    )

    # STEP 4: Remove impossible values.
    # Missing distances must remain for later imputation.

    impossible = (
        df["items"].eq(0)
        | df["distance_km"].lt(0)
    )

    df = df.loc[~impossible].reset_index(drop=True)

    audit_log.append(
        audit_counts(df, "4. Remove impossible values")
    )

    # Attach the cleaning log to the returned DataFrame.

    df.attrs["cleaning_log"] = audit_log

    return df


def validate_clean_orders(df):
    """Fail loudly if any cleaning assertion is violated."""

    assert not df.duplicated().any(), (
        "Duplicate rows remain"
    )

    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        "Unexpected city values"
    )

    assert df["items"].ge(1).all(), (
        "Invalid item counts"
    )

    assert df["distance_km"].dropna().gt(0).all(), (
        "Non-positive distance"
    )

    assert pd.api.types.is_datetime64_any_dtype(
        df["order_ts"]
    ), "Timestamp is not datetime"

    assert df["order_ts"].notna().all(), (
        "Unparsed timestamps remain"
    )

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    ).all(), "Timestamp outside permitted window"

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric"



def value_outlier_fences(train):
    """Calculate IQR fences using training data only."""

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return float(lower), float(upper)


def flag_outliers(train, test):
    """Apply training-set IQR fences to both datasets."""

    train = train.copy()
    test = test.copy()

    lower, upper = value_outlier_fences(train)

    for df in (train, test):

        df["is_value_outlier"] = (
            (df["order_value_inr"] < lower)
            | (df["order_value_inr"] > upper)
        ).astype(int)

    return train, test


def get_imputation_values(train):
    """Learn missing-value replacement values from training data."""

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    values = {
        column: float(train[column].median())
        for column in numeric_columns
    }

    values["weather"] = train["weather"].mode().iloc[0]

    return values


def impute_train_test(train, test):
    """Impute both datasets using training-set statistics only."""

    train_imputed = train.copy()
    test_imputed = test.copy()

    values = get_imputation_values(train)

    for column, value in values.items():

        train_imputed[column] = (
            train_imputed[column].fillna(value)
        )

        test_imputed[column] = (
            test_imputed[column].fillna(value)
        )

    assert train_imputed.isna().sum().sum() == 0, (
        "Missing values remain in training data"
    )

    assert test_imputed.isna().sum().sum() == 0, (
        "Missing values remain in test data"
    )

    return train_imputed, test_imputed
