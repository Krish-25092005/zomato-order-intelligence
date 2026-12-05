
"""Part A: cleaning, validation, splitting and statistical audit."""

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from src.cleaning import (
    clean_orders,
    validate_clean_orders,
    audit_counts,
    value_outlier_fences,
    flag_outliers,
    get_imputation_values,
    impute_train_test,
)

from src.statistical_audit import (
    quality_audit,
    build_statistical_audit,
)
SEED = 42


def main():

    # TASK A2: Load and clean the raw orders.

    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )
    quality_rows = quality_audit(raw)

    cleaned = clean_orders(raw)

    audit_log = list(cleaned.attrs["cleaning_log"])

    # TASK A3: Validate cleaned data.

    validate_clean_orders(cleaned)

    print("Cleaned row count:", len(cleaned))
    print("All post-cleaning assertions passed.")

    # TASK A4: Stratified train-test split.

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=SEED,
        stratify=cleaned["cancelled"]
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    assert len(train) + len(test) == len(cleaned)

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    ), "Training and testing orders overlap"

    audit_log.append(
        audit_counts(train, "5a. Training split")
    )

    audit_log.append(
        audit_counts(test, "5b. Test split")
    )

    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("No overlapping order IDs.")

    # Calculate outlier fences from training only.

    lower, upper = value_outlier_fences(train)

    train, test = flag_outliers(train, test)

    train_outliers = int(
        train["is_value_outlier"].sum()
    )

    test_outliers = int(
        test["is_value_outlier"].sum()
    )

    audit_log.append(
        audit_counts(train, "6a. Flag training outliers")
    )

    audit_log.append(
        audit_counts(test, "6b. Flag test outliers")
    )

    print("Lower IQR fence:", lower)
    print("Upper IQR fence:", upper)
    print("Training outliers:", train_outliers)
    print("Testing outliers:", test_outliers)

    # Save split datasets BEFORE imputation.
    # These files are used by Part B pipelines.

    train.to_csv(
        "data/train.csv",
        index=False,
        lineterminator="\n"
    )

    test.to_csv(
        "data/test.csv",
        index=False,
        lineterminator="\n"
    )

    # Learn replacement values from training only.

    imputation_values = get_imputation_values(train)

    train_imputed, test_imputed = impute_train_test(
        train,
        test
    )

    assert len(train_imputed) == len(train)
    assert len(test_imputed) == len(test)

    audit_log.append(
        audit_counts(train_imputed, "7a. Impute training data")
    )

    audit_log.append(
        audit_counts(test_imputed, "7b. Impute test data")
    )

    # Save separate imputed datasets.

    train_imputed.to_csv(
        "data/train_imputed.csv",
        index=False,
        lineterminator="\n"
    )

    test_imputed.to_csv(
        "data/test_imputed.csv",
        index=False,
        lineterminator="\n"
    )

    print(
        "Training missing cells after imputation:",
        int(train_imputed.isna().sum().sum())
    )

    print(
        "Testing missing cells after imputation:",
        int(test_imputed.isna().sum().sum())
    )

    # Generate the Markdown report.

    lines = [
        "# Part A — Data Foundation and Statistical Audit",
        "",
        "## 1. Cleaning and preprocessing log",
        "",
        "Missing cells are counted across distance_km, "
        "prep_time_min, rider_load and weather.",
        "",
        "| Stage | Rows | Missing cells |",
        "| --- | ---: | ---: |",
    ]

    for entry in audit_log:

        lines.append(
            f"| {entry['stage']} "
            f"| {entry['rows']} "
            f"| {entry['missing_cells']} |"
        )

    lines.extend([
        "",
        "## 2. Validation assertions",
        "",
        f"Cleaned row count: {len(cleaned)}.",
        "",
        "All required post-cleaning assertions passed.",
        "No overlapping order IDs exist between "
        "the training and test datasets.",
        "",
        "## 3. Stratified train-test split",
        "",
        "The split was performed before calculating "
        "any exploratory or preprocessing statistics.",
        "",
        "| Dataset | Rows | Percentage |",
        "| --- | ---: | ---: |",
        f"| Training | {len(train)} | "
        f"{len(train) / len(cleaned):.2%} |",
        f"| Testing | {len(test)} | "
        f"{len(test) / len(cleaned):.2%} |",
        "",
        "Random seed: 42.",
        "Stratification column: cancelled.",
        "",
        "## 4. Outlier detection",
        "",
        "IQR fences were calculated exclusively "
        "from the training dataset.",
        "",
        "| Statistic | Value |",
        "| --- | ---: |",
        f"| Q1 | {train['order_value_inr'].quantile(0.25):.4f} |",
        f"| Q3 | {train['order_value_inr'].quantile(0.75):.4f} |",
        f"| Lower fence | {lower:.4f} |",
        f"| Upper fence | {upper:.4f} |",
        f"| Training outliers | {train_outliers} |",
        f"| Test outliers | {test_outliers} |",
        "",
        "All flagged rows were retained without "
        "removal or capping.",
        "",
        "## 5. Missing-value imputation",
        "",
        "All replacement values were learned "
        "from the training dataset only.",
        "",
        "| Column | Method | Replacement value |",
        "| --- | --- | --- |",
    ])

    for column, value in imputation_values.items():

        method = (
            "Mode" if column == "weather"
            else "Median"
        )

        lines.append(
            f"| {column} | {method} | {value} |"
        )

    lines.extend([
        "",
        "| Dataset | Missing cells after imputation |",
        "| --- | ---: |",
        f"| Training | {int(train_imputed.isna().sum().sum())} |",
        f"| Testing | {int(test_imputed.isna().sum().sum())} |",
        "",
        "The non-imputed split files preserve missing "
        "values for fold-level preprocessing in Part B.",
        "",
        "The test data was not used to calculate "
        "outlier fences, medians or modes.",
        "",
    ])

    # TASKS A5-A8: Training-only statistical analysis.

    lines.extend(
        build_statistical_audit(
            train_imputed,
            quality_rows
        )
    )

    report = Path("reports/partA_data_audit.md")

    report.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    print("Saved: data/train.csv")
    print("Saved: data/test.csv")
    print("Saved: data/train_imputed.csv")
    print("Saved: data/test_imputed.csv")

    print(f"Report saved: {report.as_posix()}")


if __name__ == "__main__":
    main()
