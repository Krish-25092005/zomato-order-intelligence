
"""Part A: run cleaning, validation and the data audit."""

from pathlib import Path

import pandas as pd

from src.cleaning import (
    clean_orders,
    validate_clean_orders,
)


def main():

    # Load raw data without automatically converting
    # the text "NA" into a missing value.

    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    # Clean and validate the orders.

    cleaned = clean_orders(raw)

    validate_clean_orders(cleaned)

    # Build the Markdown audit report.

    lines = [
        "# Part A — Data Foundation and Statistical Audit",
        "",
        "## Cleaning log",
        "",
        "Missing cells are counted across distance_km, "
        "prep_time_min, rider_load and weather.",
        "",
        "| Stage | Rows | Missing cells |",
        "| --- | ---: | ---: |",
    ]

    for entry in cleaned.attrs["cleaning_log"]:

        lines.append(
            f"| {entry['stage']} "
            f"| {entry['rows']} "
            f"| {entry['missing_cells']} |"
        )

    lines.extend([
        "",
        "## Validation assertions",
        "",
        f"Cleaned row count: {len(cleaned)}.",
        "All required post-cleaning assertions passed.",
        "Missing values and extreme baskets are "
        "preserved for later tasks.",
        "",
    ])

    # Save the report.

    report = Path(
        "reports/partA_data_audit.md"
    )

    report.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # Print the results to the terminal.

    print("\n".join(lines))

    print(
        f"Report saved: {report.as_posix()}"
    )


if __name__ == "__main__":
    main()
