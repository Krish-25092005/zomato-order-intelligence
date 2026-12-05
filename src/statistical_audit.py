"""Part A tasks 5–8: training-only analysis and cleaning diagnostics."""

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
ALPHA = 0.05
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]


def markdown_table(headers, rows):
    """Format results as Markdown without an additional dependency."""
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def quality_audit(raw):
    """Count source defects after deduplication, before any split is fitted."""
    d = raw.drop_duplicates(keep="first").copy()
    zero = d["items"].eq(0)
    negative = d["distance_km"].lt(0)
    missing_cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    missing = d[missing_cols].isna().any(axis=1)
    weather_na = d["weather"].eq("NA")
    city = d["city"].astype("string")
    canonical_city = city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    city_dirty = city.ne(canonical_city)
    dates = d["order_ts"].astype("string").str.strip()
    day_first = dates.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)
    year_first = dates.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    values = d["order_value_inr"].astype("string").str.strip()
    currency_text = values.str.contains(r"INR|,", regex=True, na=False)
    parsed = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    parsed.loc[day_first] = pd.to_datetime(dates.loc[day_first], format="%d/%m/%Y %H:%M", errors="coerce")
    parsed.loc[year_first] = pd.to_datetime(dates.loc[year_first], format="%Y-%m-%d %H:%M", errors="coerce")
    outside = parsed.notna() & ~parsed.between(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59"))
    future = parsed.gt(pd.Timestamp.now())
    bad_dates = parsed.isna() | outside | future
    return [
        ["Accuracy", f"Zero items: {int(zero.sum())}; negative distance: {int(negative.sum())}", int((zero | negative).sum()), "4: remove impossible rows"],
        ["Completeness", f"Rows with empty cells: {int(missing.sum())}; text NA weather: {int(weather_na.sum())}", int((missing | weather_na).sum()), "2: recognise text NA; task 4: impute after split"],
        ["Consistency", f"Day-first dates: {int(day_first.sum())}; noncanonical cities: {int(city_dirty.sum())}; INR text: {int(currency_text.sum())}", int((day_first | city_dirty | currency_text).sum()), "2: standardise strings; 3: parse dates and values"],
        ["Timeliness", f"Unparsed: {int(parsed.isna().sum())}; outside window: {int(outside.sum())}; future: {int(future.sum())}", int(bad_dates.sum()), "3: parse timestamps; task 3: validate window (no repair needed if zero)"],
    ]


def aggregation_audit(train_imputed):
    """Tasks 5–6: left joins, pandas aggregation and independent NumPy checks."""
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns="city")
    merged = train_imputed.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant", validate="many_to_one")
    merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer", validate="many_to_one")
    assert len(merged) == len(train_imputed), "Merge changed order count"
    unmatched_rest = int(merged["_merge_restaurant"].eq("left_only").sum())
    unmatched_cust = int(merged["_merge_customer"].eq("left_only").sum())
    assert unmatched_rest == unmatched_cust == 0, "Unmatched foreign keys"

    grouped = merged.groupby(["city", "weather"]).agg(
        mean_eta=("delivery_time_min", "mean"),
        order_count=("order_id", "size"),
        cancellation_rate=("cancelled", "mean"),
    ).reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"]))
    pandas_pct = (merged.assign(above_60=merged["delivery_time_min"].gt(60))
                  .groupby("city")["above_60"].mean().reindex(CITIES) * 100)
    pandas_matrix = grouped["mean_eta"].unstack().reindex(index=CITIES, columns=WEATHERS).to_numpy()

    # Broadcast masks: rows x cities; rows x cities x weather categories.
    eta = merged["delivery_time_min"].to_numpy(dtype=float)
    city = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()
    city_mask = city[:, None] == np.array(CITIES)[None, :]
    weather_mask = weather[:, None] == np.array(WEATHERS)[None, :]
    joint_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    assert city_mask.sum(axis=0).min() > 0 and joint_mask.sum(axis=0).min() > 0
    numpy_pct = 100 * (city_mask & (eta[:, None] > 60)).sum(axis=0) / city_mask.sum(axis=0)
    numpy_matrix = (joint_mask * eta[:, None, None]).sum(axis=0) / joint_mask.sum(axis=0)
    pct_error = float(np.max(np.abs(numpy_pct - pandas_pct.to_numpy())))
    matrix_error = float(np.max(np.abs(numpy_matrix - pandas_matrix)))
    assert pct_error <= 1e-6, "NumPy city percentages disagree"
    assert matrix_error <= 1e-6, "NumPy city-weather means disagree"

    lines = ["", "## 6. Pandas joins and aggregation", "", f"Joined training rows: {len(merged)}. Unmatched restaurants: {unmatched_rest}; unmatched customers: {unmatched_cust}.", "Both named merge indicators passed; the customer city was dropped to preserve the order city.", ""]
    lines += markdown_table(["City", "Weather", "Mean ETA (min)", "Orders", "Cancellation rate"], [[c, w, f"{r.mean_eta:.6f}", int(r.order_count), f"{r.cancellation_rate:.6%}"] for (c, w), r in grouped.iterrows()])
    lines += ["## 7. NumPy cross-check", "", "Both calculations use Boolean broadcasting and axis reductions on the same imputed, merged training rows; no row-wise Python loops are used for the calculations.", ""]
    lines += markdown_table(["City", "Pandas above 60 min (%)", "NumPy above 60 min (%)"], [[c, f"{p:.6f}", f"{n:.6f}"] for c, p, n in zip(CITIES, pandas_pct, numpy_pct)])
    lines += markdown_table(["City (NumPy mean ETA)", *WEATHERS], [[c, *[f"{v:.6f}" for v in row]] for c, row in zip(CITIES, numpy_matrix)])
    lines += [f"Maximum absolute difference (city percentages): {pct_error:.12g}", f"Maximum absolute difference (5 x 3 mean matrix): {matrix_error:.12g}", "Both differences are within 1e-6; assertions passed.", ""]
    return lines


def exploratory_audit(train_imputed, quality_rows):
    """Task 7: skewness, correlation and source-quality evidence."""
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        x = train_imputed[col]
        assert x.gt(0).all(), f"Natural log requires positive {col}"
        skew_rows.append([col, f"{x.skew():.6f}", f"{np.log(x).skew():.6f}"])
    features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "is_value_outlier"]
    correlations = train_imputed[features].corrwith(train_imputed["delivery_time_min"])
    top = correlations.abs().nlargest(3).index
    lines = ["## 8. Exploratory analysis", "", "All exploratory statistics use imputed training data only. Natural log is used for the skewness comparison; the stored data are not transformed.", ""]
    lines += markdown_table(["Variable", "Raw skewness", "Log skewness"], skew_rows)
    lines += ["Top three numeric input correlations with ETA, ranked by absolute Pearson correlation (excluding identifiers and outcome columns):", ""]
    lines += markdown_table(["Feature", "Pearson r"], [[col, f"{correlations[col]:.6f}"] for col in top])
    lines += ["### Data-quality audit", "", "These counts describe defects in the deduplicated raw source before splitting, not fitted statistics. Affected rows are counted as a union within each dimension, so overlapping defects are not double-counted. All model-related exploratory statistics above are training-only.", ""]
    lines += markdown_table(["Dimension", "Concrete defect", "Affected rows", "Cleaning step / handling"], quality_rows)
    return lines


def hypothesis_audit(train_imputed):
    """Task 8: tests and normal-approximation confidence interval."""
    clear = train_imputed.loc[train_imputed.weather.eq("clear"), "delivery_time_min"]
    rain = train_imputed.loc[train_imputed.weather.eq("rain"), "delivery_time_min"]
    shapiro = [(name, stats.shapiro(group.sample(500, random_state=SEED))) for name, group in [("clear", clear), ("rain", rain)]]
    normal = all(result.pvalue >= ALPHA for _, result in shapiro)
    lines = ["## 9. Hypothesis testing", "", "All tests use the imputed training set. Significance level alpha = 0.05. The Shapiro-Wilk checks use 500 randomly sampled rows per weather group (seed 42); group comparisons use all relevant training rows.", "", "### 9.1 Normality and clear versus rain", "", "Shapiro-Wilk H0: the sample is drawn from a normal distribution. H1: it is not.", ""]
    lines += markdown_table(["Weather", "Sample size", "W", "p-value", "Decision at 0.05"], [[name, 500, f"{r.statistic:.9g}", f"{r.pvalue:.9g}", "Reject H0; normality not supported" if r.pvalue < ALPHA else "Fail to reject H0; normality not ruled out"] for name, r in shapiro])
    if normal:
        weather_test = stats.ttest_ind(clear, rain, equal_var=False)
        weather_name, weather_stat = "Welch independent t-test", "t"
        weather_h0, weather_h1 = "Mean ETA is equal in clear and rain weather.", "Mean ETA differs between clear and rain weather."
        why = "Neither normality check rejects H0; Welch's t-test does not require equal variances."
        weather_effect = "mean delivery time"
    else:
        weather_test = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        weather_name, weather_stat = "Mann-Whitney U", "U"
        weather_h0, weather_h1 = "Clear and rain ETA distributions are identical.", "Clear and rain ETA distributions differ."
        why = "At least one normality check rejects H0, so the rank-based test is used; it is not directly a test of means."
        weather_effect = "delivery-time distributions"
    weather_decision = f"Reject H0: evidence that {weather_effect} differ by weather." if weather_test.pvalue < ALPHA else f"Fail to reject H0: insufficient evidence that {weather_effect} differ by weather."
    lines += [f"Choice: {weather_name}. {why}", "", f"H0: {weather_h0}", f"H1: {weather_h1}", ""]
    lines += markdown_table(["Test", "Statistic", "p-value", "Alpha", "Decision"], [[weather_name, f"{weather_stat}={weather_test.statistic:.9g}", f"{weather_test.pvalue:.9g}", ALPHA, weather_decision]])
    lines += [f"Descriptive mean ETA: clear {clear.mean():.6f} min (n={len(clear)}); rain {rain.mean():.6f} min (n={len(rain)}).", "", "Type I error: concluding that ETA differs by weather when the null is true. Type II error: failing to detect a genuine weather-related ETA difference.", "", "### 9.2 Comparison across five cities", ""]
    groups = [train_imputed.loc[train_imputed.city.eq(c), "delivery_time_min"] for c in CITIES]
    if normal:
        city_result = stats.f_oneway(*groups)
        city_test, city_stat = "One-way ANOVA", "F"
        city_h0, city_h1 = "All five city mean ETAs are equal.", "At least one city mean ETA differs."
        city_effect = "mean ETA"
    else:
        city_result = stats.kruskal(*groups)
        city_test, city_stat = "Kruskal-Wallis", "H"
        city_h0, city_h1 = "All five city ETA distributions are identical.", "At least one city ETA distribution differs."
        city_effect = "ETA distribution"
    city_decision = f"Reject H0: at least one city's {city_effect} differs; investigate city-specific operations." if city_result.pvalue < ALPHA else f"Fail to reject H0: insufficient evidence of a city-level difference in {city_effect}."
    lines += [f"Choice: {city_test}, following the specified normality-based rule in 9.1.", f"H0: {city_h0}", f"H1: {city_h1}", ""]
    lines += markdown_table(["City", "Orders", "Mean ETA (min)"], [[c, len(g), f"{g.mean():.6f}"] for c, g in zip(CITIES, groups)])
    lines += markdown_table(["Test", "Statistic", "p-value", "Alpha", "Decision"], [[city_test, f"{city_stat}={city_result.statistic:.9g}", f"{city_result.pvalue:.9g}", ALPHA, city_decision]])

    observed = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"]).reindex(columns=[0, 1], fill_value=0)
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    assert np.isclose(observed.to_numpy().sum(), expected.sum())
    chi_decision = "Reject H0: payment mode and cancellation are associated; investigate operational factors." if p < ALPHA else "Fail to reject H0: insufficient evidence of association between payment mode and cancellation."
    lines += ["### 9.3 Payment mode and cancellation independence", "", "H0: payment mode and cancellation are independent.", "H1: payment mode and cancellation are associated.", "", "Observed counts:", ""]
    lines += markdown_table(["Payment mode", "Not cancelled", "Cancelled"], [[idx, int(row[0]), int(row[1])] for idx, row in observed.iterrows()])
    lines += ["Expected counts under independence:", ""]
    lines += markdown_table(["Payment mode", "Not cancelled", "Cancelled"], [[idx, f"{row[0]:.6f}", f"{row[1]:.6f}"] for idx, row in zip(observed.index, expected)])
    lines += markdown_table(["Test", "Statistic", "Degrees of freedom", "p-value", "Alpha", "Decision"], [["Chi-square independence", f"chi2={chi2:.9g}", dof, f"{p:.9g}", ALPHA, chi_decision]])
    lines += [f"Smallest expected frequency: {expected.min():.6f}.", "Even a significant association does not demonstrate causation; other order characteristics may explain the relationship.", "", "### 9.4 Confidence interval for mean ETA", ""]
    eta = train_imputed["delivery_time_min"]
    n = len(eta)
    mean = eta.mean()
    s = eta.std(ddof=1)
    se = s / np.sqrt(n)
    margin = 1.96 * se
    lines += markdown_table(["n", "Mean (min)", "Sample SD", "Standard error", "95% lower", "95% upper"], [[n, f"{mean:.6f}", f"{s:.6f}", f"{se:.6f}", f"{mean-margin:.6f}", f"{mean+margin:.6f}"]])
    lines += ["Formula: mean +/- 1.96 * sample standard deviation / sqrt(n). This interval has a nominal alpha of 0.05; it is an interval estimate, not a separate null-hypothesis test, so no test statistic or p-value applies.", "If comparable random samples were repeatedly collected and intervals constructed this way, approximately 95% of those intervals would contain the true population mean ETA.", ""]
    return lines


def build_statistical_audit(train_imputed, quality_rows):
    """Return the report sections for tasks 5–8; test data are never passed in."""
    assert not train_imputed.isna().any().any(), "Training data must be imputed"
    return (aggregation_audit(train_imputed)
            + exploratory_audit(train_imputed, quality_rows)
            + hypothesis_audit(train_imputed))
