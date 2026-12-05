# Part A — Data Foundation and Statistical Audit

## 1. Cleaning and preprocessing log

Missing cells are counted across distance_km, prep_time_min, rider_load and weather.

| Stage | Rows | Missing cells |
| --- | ---: | ---: |
| Raw data | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Correct data types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |
| 5a. Training split | 9568 | 1148 |
| 5b. Test split | 2392 | 289 |
| 6a. Flag training outliers | 9568 | 1148 |
| 6b. Flag test outliers | 2392 | 289 |
| 7a. Impute training data | 9568 | 0 |
| 7b. Impute test data | 2392 | 0 |

## 2. Validation assertions

Cleaned row count: 11960.

All required post-cleaning assertions passed.
No overlapping order IDs exist between the training and test datasets.

## 3. Stratified train-test split

The split was performed before calculating any exploratory or preprocessing statistics.

| Dataset | Rows | Percentage |
| --- | ---: | ---: |
| Training | 9568 | 80.00% |
| Testing | 2392 | 20.00% |

Random seed: 42.
Stratification column: cancelled.

## 4. Outlier detection

IQR fences were calculated exclusively from the training dataset.

| Statistic | Value |
| --- | ---: |
| Q1 | 404.0000 |
| Q3 | 1066.0000 |
| Lower fence | -589.0000 |
| Upper fence | 2059.0000 |
| Training outliers | 124 |
| Test outliers | 30 |

All flagged rows were retained without removal or capping.

## 5. Missing-value imputation

All replacement values were learned from the training dataset only.

| Column | Method | Replacement value |
| --- | --- | --- |
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.2 |
| rider_load | Median | 2.0 |
| weather | Mode | clear |

| Dataset | Missing cells after imputation |
| --- | ---: |
| Training | 0 |
| Testing | 0 |

The non-imputed split files preserve missing values for fold-level preprocessing in Part B.

The test data was not used to calculate outlier fences, medians or modes.


## 6. Pandas joins and aggregation

Joined training rows: 9568. Unmatched restaurants: 0; unmatched customers: 0.
Both named merge indicators passed; the customer city was dropped to preserve the order city.

| City | Weather | Mean ETA (min) | Orders | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 5.930931% |
| Bengaluru | rain | 57.987857 | 420 | 5.238095% |
| Bengaluru | heavy_rain | 65.616429 | 140 | 16.428571% |
| Delhi | clear | 51.387730 | 1304 | 5.214724% |
| Delhi | rain | 57.213203 | 409 | 4.645477% |
| Delhi | heavy_rain | 64.714094 | 149 | 13.422819% |
| Hyderabad | clear | 51.418014 | 1249 | 5.684548% |
| Hyderabad | rain | 56.650411 | 365 | 6.301370% |
| Hyderabad | heavy_rain | 65.838655 | 119 | 11.764706% |
| Mumbai | clear | 51.495473 | 1502 | 7.323569% |
| Mumbai | rain | 58.149884 | 431 | 7.424594% |
| Mumbai | heavy_rain | 64.611290 | 186 | 13.440860% |
| Pune | clear | 51.621429 | 1372 | 5.102041% |
| Pune | rain | 57.215187 | 428 | 5.607477% |
| Pune | heavy_rain | 67.693827 | 162 | 16.049383% |

## 7. NumPy cross-check

Both calculations use Boolean broadcasting and axis reductions on the same imputed, merged training rows; no row-wise Python loops are used for the calculations.

| City | Pandas above 60 min (%) | NumPy above 60 min (%) |
| --- | --- | --- |
| Bengaluru | 30.285412 | 30.285412 |
| Delhi | 30.719656 | 30.719656 |
| Hyderabad | 29.197923 | 29.197923 |
| Mumbai | 30.108542 | 30.108542 |
| Pune | 30.020387 | 30.020387 |

| City (NumPy mean ETA) | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

Maximum absolute difference (city percentages): 3.5527136788e-15
Maximum absolute difference (5 x 3 mean matrix): 1.06581410364e-13
Both differences are within 1e-6; assertions passed.

## 8. Exploratory analysis

All exploratory statistics use imputed training data only. Natural log is used for the skewness comparison; the stored data are not transformed.

| Variable | Raw skewness | Log skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

Top three numeric input correlations with ETA, ranked by absolute Pearson correlation (excluding identifiers and outcome columns):

| Feature | Pearson r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

### Data-quality audit

These counts describe defects in the deduplicated raw source before splitting, not fitted statistics. Affected rows are counted as a union within each dimension, so overlapping defects are not double-counted. All model-related exploratory statistics above are training-only.

| Dimension | Concrete defect | Affected rows | Cleaning step / handling |
| --- | --- | --- | --- |
| Accuracy | Zero items: 25; negative distance: 15 | 40 | 4: remove impossible rows |
| Completeness | Rows with empty cells: 1165; text NA weather: 240 | 1382 | 2: recognise text NA; task 4: impute after split |
| Consistency | Day-first dates: 2400; noncanonical cities: 1438; INR text: 1200 | 4408 | 2: standardise strings; 3: parse dates and values |
| Timeliness | Unparsed: 0; outside window: 0; future: 0 | 0 | 3: parse timestamps; task 3: validate window (no repair needed if zero) |

## 9. Hypothesis testing

All tests use the imputed training set. Significance level alpha = 0.05. The Shapiro-Wilk checks use 500 randomly sampled rows per weather group (seed 42); group comparisons use all relevant training rows.

### 9.1 Normality and clear versus rain

Shapiro-Wilk H0: the sample is drawn from a normal distribution. H1: it is not.

| Weather | Sample size | W | p-value | Decision at 0.05 |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.965823493 | 2.17466749e-09 | Reject H0; normality not supported |
| rain | 500 | 0.982343812 | 9.23173874e-06 | Reject H0; normality not supported |

Choice: Mann-Whitney U. At least one normality check rejects H0, so the rank-based test is used; it is not directly a test of means.

H0: Clear and rain ETA distributions are identical.
H1: Clear and rain ETA distributions differ.

| Test | Statistic | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- |
| Mann-Whitney U | U=5216525 | 3.26991704e-65 | 0.05 | Reject H0: evidence that delivery-time distributions differ by weather. |

Descriptive mean ETA: clear 51.522903 min (n=6759); rain 57.468680 min (n=2053).

Type I error: concluding that ETA differs by weather when the null is true. Type II error: failing to detect a genuine weather-related ETA difference.

### 9.2 Comparison across five cities

Choice: Kruskal-Wallis, following the specified normality-based rule in 9.1.
H0: All five city ETA distributions are identical.
H1: At least one city ETA distribution differs.

| City | Orders | Mean ETA (min) |
| --- | --- | --- |
| Bengaluru | 1892 | 54.113636 |
| Delhi | 1862 | 53.733727 |
| Hyderabad | 1733 | 53.510271 |
| Mumbai | 2119 | 54.000236 |
| Pune | 1962 | 54.168756 |

| Test | Statistic | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- |
| Kruskal-Wallis | H=2.99359158 | 0.558898407 | 0.05 | Fail to reject H0: insufficient evidence of a city-level difference in ETA distribution. |

### 9.3 Payment mode and cancellation independence

H0: payment mode and cancellation are independent.
H1: payment mode and cancellation are associated.

Observed counts:

| Payment mode | Not cancelled | Cancelled |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| Payment mode | Not cancelled | Cancelled |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

| Test | Statistic | Degrees of freedom | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- | --- |
| Chi-square independence | chi2=182.224912 | 3 | 2.91723252e-39 | 0.05 | Reject H0: payment mode and cancellation are associated; investigate operational factors. |

Smallest expected frequency: 59.668896.
Even a significant association does not demonstrate causation; other order characteristics may explain the relationship.

### 9.4 Confidence interval for mean ETA

| n | Mean (min) | Sample SD | Standard error | 95% lower | 95% upper |
| --- | --- | --- | --- | --- | --- |
| 9568 | 53.916607 | 14.557477 | 0.148825 | 53.624911 | 54.208304 |

Formula: mean +/- 1.96 * sample standard deviation / sqrt(n). This interval has a nominal alpha of 0.05; it is an interval estimate, not a separate null-hypothesis test, so no test statistic or p-value applies.
If comparable random samples were repeatedly collected and intervals constructed this way, approximately 95% of those intervals would contain the true population mean ETA.
