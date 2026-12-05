# Part A — Data Foundation and Statistical Audit

## Cleaning log

Missing cells are counted across distance_km, prep_time_min, rider_load and weather.

| Stage | Rows | Missing cells |
| --- | ---: | ---: |
| Raw data | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Correct data types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |

## Validation assertions

Cleaned row count: 11960.
All required post-cleaning assertions passed.
Missing values and extreme baskets are preserved for later tasks.
