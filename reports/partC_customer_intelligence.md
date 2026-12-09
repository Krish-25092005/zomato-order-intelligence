# Part C — Customer intelligence

## 1. Customer segmentation

The four behavioral features are standardized using StandardScaler. Customer IDs and city are excluded. K-Means uses n_init=10 and seed 42. All distances are Euclidean in standardized feature space.

WCSS is the sum of squared distances of points to their assigned centroids. Dunn = minimum distance between any two points in different clusters / maximum distance between any two points in the same cluster. The exact pairwise distances are used, not distances between centroids.

| K | WCSS | Dunn index | Minimum separation | Maximum diameter |
| --- | --- | --- | --- | --- |
| 2 | 3587.042519 | 0.174048 | 1.027620 | 5.904245 |
| 3 | 900.642647 | 0.334182 | 1.027620 | 3.075028 |
| 4 | 811.790502 | 0.010842 | 0.033340 | 3.075028 |
| 5 | 741.751326 | 0.013770 | 0.033340 | 2.421254 |
| 6 | 702.148664 | 0.028165 | 0.068196 | 2.421254 |
| 7 | 667.213076 | 0.028165 | 0.068196 | 2.421254 |

The normalized WCSS elbow is K=3; the maximum Dunn index is at K=3. Selected K=3. Both criteria agree: this balances compactness and separation.

## 2. Customer profiles and PCA

| Cluster | Name | Size | Monthly orders | Average order value INR | Promo share | Late-night share | Business action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Premium late-night diners | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Show premium late-night restaurant collections. |
| 1 | Occasional budget diners | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Show affordable meal bundles and low-commitment offers. |
| 2 | Frequent promotion seekers | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Offer targeted loyalty bundles with relevant promotions. |

Means are reported in original units. Share values are fractions from zero to one. Segment names and actions are inferred from observed means, without using the generator's hidden labels.

| PC | Explained variance ratio | Cumulative variance |
| --- | --- | --- |
| 1 | 0.53410529 | 0.53410529 |
| 2 | 0.40457350 | 0.93867879 |
| 3 | 0.03369914 | 0.97237793 |
| 4 | 0.02762207 | 1.00000000 |

Components needed to retain at least 95% variance: 3. First two components retain 93.8679% of variance.

| Cluster | PC1 centroid | PC2 centroid |
| --- | --- | --- |
| 0 | 1.43395987 | 2.23046275 |
| 1 | -1.51057806 | 0.03980723 |
| 2 | 1.26972305 | -1.27002273 |

A two-dimensional PCA projection discards variation in later components and may hide separation or overlap visible in four dimensions. PCA preserves variance, not necessarily cluster boundaries, so the original standardized-space clustering and Dunn results remain authoritative.

## 3. Abnormal basket detection

The combined, cleaned Part A training and test files contain 11960 unique orders. This descriptive unsupervised analysis deliberately uses the full cleaned population, not the supervised model-selection pipeline. Missing numeric features are median-imputed on the combined data. Orders are sorted by ID for deterministic input ordering; previous model artifacts are untouched.

| Feature | Median |
| --- | --- |
| items | 4.000000 |
| order_value_inr | 710.000000 |
| distance_km | 3.550000 |
| prep_time_min | 18.200000 |
| rider_load | 2.000000 |

Z-score: (value - mean) / population SD, flag absolute z > 3. Mean 1019.227759; SD 2721.371324; implied bounds -7144.886212 and 9183.341730. IQR: Q1=405.000000, Q3=1064.000000; lower=-583.500000, upper=2052.500000. Isolation Forest uses the five listed features, 100 trees, seed 42, contamination 0.01.

Ground truth is joined by order ID after predictions. 120 of 120 injected IDs survive cleaning; 0 are outside the evaluated population. Recall uses surviving positives.

| Method | Flagged | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z-score abs(z) > 3 | 120 | 120 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 |
| IQR 1.5 fences | 156 | 120 | 36 | 0 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest 0.01 | 120 | 119 | 1 | 1 | 0.991667 | 0.991667 | 0.991667 |

## 4. Isolation Forest sensitivity and deployment recommendation

| Contamination | Flagged | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 0 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 119 | 1 | 1 | 0.991667 | 0.991667 | 0.991667 |
| 0.02 | 240 | 120 | 120 | 0 | 0.500000 | 1.000000 | 0.666667 |

Order value skewness: 10.456630. Population SD all orders: 2721.371324; SD excluding injected anomalies (oracle diagnostic only): 432.478557. Potential flags masked by inflated mean/SD: 34.

Recommend Z-score abs(z) > 3 for review of abnormal baskets on this synthetic benchmark: precision 1.000, recall 1.000, F1 1.000. Order value is right-skewed (skewness 10.46); extreme values inflate the standard deviation from 432.48 without injected anomalies to 2721.37 overall. This masks 34 potential z-score flags relative to the truth-excluded reference, and the actual z-score misses 0 retained injected anomalies. That reference is an explanatory oracle, not usable in production. The labels benchmark these detectors retrospectively; validate on fresh real orders before deployment.

## 5. Item-based restaurant recommender

The rating panel is separate from the order/customer dataset. A rating user ID is not a customer ID.

| Statistic | Value |
| --- | --- |
| Ratings | 19694 |
| Observed users | 2996 |
| Restaurants | 80 |
| Sparsity | 0.917832109 |
| Training ratings | 15755 |
| Test ratings | 3939 |
| Random seed | 42 |

Sparsity is 1 - observed ratings / (observed users x restaurants). The generator defines 3,000 possible users; the matrix uses the users with at least one observed rating.

### 5.1 Algorithm

Split rating rows 80/20 with seed 42. Fit each user mean and the global mean on training ratings only. Centre observed ratings by subtracting their user mean; fill missing centred entries with zero for cosine computation only.

For item vectors a and b, cosine = dot(a,b) / (norm(a)*norm(b)); zero-norm similarity is zero. The diagonal is excluded. For each target item, restrict candidates to restaurants already rated by the user and strictly positive similarity, then take up to 10 in descending similarity order, breaking exact ties by smaller restaurant ID.

Prediction = user mean + sum(similarity * centred rating) / sum(abs(similarity)). With no eligible neighbor, return the user mean; for an unseen user, return the fitting global mean. Predictions are not clipped or rounded for RMSE. No test ratings enter fitted means or similarities.

### 5.2 Held-out rating evaluation

Global mean of fitting ratings: 2.938432244.

| Model | Test RMSE |
| --- | --- |
| Training global-mean baseline | 1.175104762 |
| Item-based collaborative filtering | 1.005450194 |

RMSE reduction: 14.437399%.

| Prediction path | Test rating count |
| --- | --- |
| neighbors | 3356 |
| user mean | 573 |
| global mean | 10 |

The sparse rating matrix limits available neighbors. Fallbacks avoid undefined predictions, but cannot personalize recommendations for a new user. The synthetic ratings do not establish real-world relevance.

### 5.3 Top-five restaurant recommendations

After evaluation, refit on all ratings for these examples only. Exclude every restaurant the user has already rated in the full panel. Sort descending by predictions rounded to six decimals, then ascending restaurant ID.

| User ID | Rank | Restaurant ID | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

Assertions passed: disjoint rating splits, finite predictions, fallback behavior, unique recommendations, no rated items recommended, and deterministic ranking.
