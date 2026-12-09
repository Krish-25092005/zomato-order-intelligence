"""Part C tasks 1–4. Run from repository root; never change Part A/B artifacts."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

SEED = 42
CUSTOMER_COLS = ['monthly_orders', 'avg_order_value_inr', 'promo_share', 'late_night_share']
ANOMALY_COLS = ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']
REPORT = Path('reports/partC_customer_intelligence.md')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows])


def dunn_index(distances, labels):
    """Exact minimum cross-cluster point distance / maximum cluster diameter."""
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    diameter = max(float(distances[np.ix_(g, g)].max()) for g in groups)
    separation = min(float(distances[np.ix_(a, b)].min())
                     for a, b in itertools.combinations(groups, 2))
    assert diameter > 0 and separation >= 0
    return separation / diameter, separation, diameter


def segment():
    customers = pd.read_csv('data/customers.csv')
    assert customers.customer_id.is_unique and len(customers) == 1800
    assert customers[CUSTOMER_COLS].notna().all().all()
    scaler = StandardScaler()
    x = scaler.fit_transform(customers[CUSTOMER_COLS])
    assert np.allclose(x.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(x.std(axis=0), 1, atol=1e-9)
    distances = squareform(pdist(x, metric='euclidean'))
    models, scores = {}, []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x)
        models[k] = model
        dunn, separation, diameter = dunn_index(distances, model.labels_)
        scores.append((k, model.inertia_, dunn, separation, diameter))
        print(f'K={k}: WCSS={model.inertia_:.6f}; Dunn={dunn:.6f}')
    inertia = np.array([r[1] for r in scores])
    assert np.all(np.diff(inertia) <= 1e-8)
    # Normalized WCSS distance below the straight line between K=2 and K=7.
    # The maximum gap is the elbow heuristic; Dunn is independently maximized.
    normalized = (inertia - inertia[-1]) / (inertia[0] - inertia[-1])
    elbow = int(np.argmax(np.linspace(1, 0, len(scores)) - normalized) + 2)
    best_dunn = max(scores, key=lambda r: r[2])[0]
    chosen = best_dunn  # prefer the exact separation criterion if heuristics disagree
    model = models[chosen]
    print(f'Elbow K={elbow}; maximum Dunn K={best_dunn}; selected K={chosen}')
    profile = customers.assign(cluster=model.labels_).groupby('cluster')[CUSTOMER_COLS].mean()
    sizes = np.bincount(model.labels_, minlength=chosen)
    assert sizes.sum() == len(customers) and (sizes > 0).all()
    # Use observed profiles, not the generator's hidden segment labels.
    names, actions = {}, {}
    for i in profile.index:
        # Rank standardized centroid coordinates to characterize each group.
        c = model.cluster_centers_[i]
        if c[1] > 0 and c[3] > 0 and c[3] >= c[2]:
            name, action = 'Premium late-night diners', 'Show premium late-night restaurant collections.'
        elif c[0] > 0 and c[2] > 0:
            name, action = 'Frequent promotion seekers', 'Offer targeted loyalty bundles with relevant promotions.'
        elif c[0] < 0 and c[1] < 0:
            name, action = 'Occasional budget diners', 'Show affordable meal bundles and low-commitment offers.'
        else:
            j = int(np.argmax(np.abs(c)))
            name = ('High ' if c[j] >= 0 else 'Low ') + CUSTOMER_COLS[j].replace('_', ' ')
            action = ['Test visit-frequency offers.', 'Show value-matched menus.', 'Test targeted discounts.', 'Match offers to preferred ordering hours.'][j]
        names[i], actions[i] = name, action
    # Fit PCA to the four standardized features, then project the same centroids.
    pca = PCA(n_components=4, svd_solver='full').fit(x)
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    needed = int(np.searchsorted(cumulative, .95) + 1)
    centers_2d = pca.transform(model.cluster_centers_)[:, :2]
    print(f'Cluster sizes: {sizes.tolist()}; PCA components for 95%: {needed}')
    print('PCA variance ratios:', ratios)
    for i in profile.index:
        print(f'Cluster {i}: {names[i]}; n={sizes[i]}; PC1={centers_2d[i,0]:.6f}; PC2={centers_2d[i,1]:.6f}')
    return ['## 1. Customer segmentation', '',
            'The four behavioral features are standardized using StandardScaler. Customer IDs and city are excluded. K-Means uses n_init=10 and seed 42. All distances are Euclidean in standardized feature space.', '',
            'WCSS is the sum of squared distances of points to their assigned centroids. Dunn = minimum distance between any two points in different clusters / maximum distance between any two points in the same cluster. The exact pairwise distances are used, not distances between centroids.', '',
            table(['K', 'WCSS', 'Dunn index', 'Minimum separation', 'Maximum diameter'],
                  [(k, f'{w:.6f}', f'{d:.6f}', f'{s:.6f}', f'{a:.6f}') for k,w,d,s,a in scores]), '',
            f'The normalized WCSS elbow is K={elbow}; the maximum Dunn index is at K={best_dunn}. Selected K={chosen}. ' +
            ('Both criteria agree: this balances compactness and separation.' if elbow==best_dunn else 'The exact separation criterion is prioritized because it uses both cross-cluster separation and within-cluster diameter; the elbow disagreement is a limitation.'), '',
            '## 2. Customer profiles and PCA', '',
            table(['Cluster', 'Name', 'Size', 'Monthly orders', 'Average order value INR', 'Promo share', 'Late-night share', 'Business action'],
                  [(i, names[i], sizes[i], *[f'{profile.loc[i,c]:.6f}' for c in CUSTOMER_COLS], actions[i]) for i in profile.index]), '',
            'Means are reported in original units. Share values are fractions from zero to one. Segment names and actions are inferred from observed means, without using the generator\'s hidden labels.', '',
            table(['PC', 'Explained variance ratio', 'Cumulative variance'],
                  [(i+1, f'{v:.8f}', f'{cumulative[i]:.8f}') for i,v in enumerate(ratios)]), '',
            f'Components needed to retain at least 95% variance: {needed}. First two components retain {100*cumulative[1]:.4f}% of variance.', '',
            table(['Cluster', 'PC1 centroid', 'PC2 centroid'], [(i, f'{a:.8f}', f'{b:.8f}') for i,(a,b) in enumerate(centers_2d)]), '',
            'A two-dimensional PCA projection discards variation in later components and may hide separation or overlap visible in four dimensions. PCA preserves variance, not necessarily cluster boundaries, so the original standardized-space clustering and Dunn results remain authoritative.', '']


def metrics(flagged, truth):
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((flagged & truth).sum())
    fp = int((flagged & ~truth).sum())
    fn = int((~flagged & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    assert tp + fn == int(truth.sum()) and tp + fp == int(flagged.sum())
    return (int(flagged.sum()), tp, fp, fn, precision, recall, f1)


def anomaly():
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    assert set(train.order_id).isdisjoint(test.order_id)
    orders = pd.concat([train, test], ignore_index=True).sort_values('order_id').reset_index(drop=True)
    assert len(orders)==11960 and orders.order_id.is_unique
    x = orders[ANOMALY_COLS].copy()
    medians = x.median()
    x = x.fillna(medians)
    assert x.notna().all().all() and np.isfinite(x.to_numpy()).all()
    value = x.order_value_inr.to_numpy()
    mean, sd = value.mean(), value.std(ddof=0)
    assert sd > 0
    z = (value - mean)/sd
    q1, q3 = np.quantile(value, [.25, .75]); iqr = q3-q1
    lo, hi = q1-1.5*iqr, q3+1.5*iqr
    flags = {'Z-score abs(z) > 3': np.abs(z)>3, 'IQR 1.5 fences': (value<lo)|(value>hi)}
    # Fit all detectors before loading ground-truth labels. Use same data/order and seed.
    forest_flags = {}
    for contamination in [.005,.01,.02]:
        model = IsolationForest(n_estimators=100, contamination=contamination, random_state=SEED, n_jobs=1)
        forest_flags[contamination] = model.fit_predict(x) == -1
    flags['Isolation Forest 0.01'] = forest_flags[.01]
    truth_ids = pd.read_csv('data/anomaly_truth.csv').order_id
    assert truth_ids.is_unique and len(truth_ids)==120
    truth = orders.order_id.isin(truth_ids).to_numpy()
    rows = [(name,*metrics(flag,truth)) for name,flag in flags.items()]
    sensitivity = [(c,*metrics(flag,truth)) for c,flag in forest_flags.items()]
    print(f'Clean orders: {len(orders)}; truth IDs: {len(truth_ids)}; retained truth: {truth.sum()}')
    for row in rows+sensitivity:
        print(f'{row[0]}: flagged={row[1]}; TP={row[2]}; FP={row[3]}; FN={row[4]}; precision={row[5]:.6f}; recall={row[6]:.6f}; F1={row[7]:.6f}')
    # Oracle diagnostic after scoring, never a deployed detector or fit input.
    clean_sd = value[~truth].std(ddof=0)
    clean_mean = value[~truth].mean()
    masked = int(((np.abs(z)<=3)&(np.abs((value-clean_mean)/clean_sd)>3)).sum())
    missed_truth = int((truth & ~flags['Z-score abs(z) > 3']).sum())
    skew = float(pd.Series(value).skew())
    # Compare prescribed primary detectors at their specified operating points.
    best = max(rows, key=lambda row: (row[7], row[6], row[5]))
    recommendation = (f'Recommend {best[0]} for review of abnormal baskets on this synthetic benchmark: '
                      f'precision {best[5]:.3f}, recall {best[6]:.3f}, F1 {best[7]:.3f}. '
                      f'Order value is right-skewed (skewness {skew:.2f}); extreme values inflate the standard deviation '
                      f'from {clean_sd:.2f} without injected anomalies to {sd:.2f} overall. '
                      f'This masks {masked} potential z-score flags relative to the truth-excluded reference, '
                      f'and the actual z-score misses {missed_truth} retained injected anomalies. '
                      'That reference is an explanatory oracle, not usable in production. '
                      'The labels benchmark these detectors retrospectively; validate on fresh real orders before deployment.')
    assert len(recommendation.split())<=120
    headers = ['Method', 'Flagged', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1']
    fmt = lambda r: [*r[:5], *[f'{v:.6f}' for v in r[5:]]]
    return ['## 3. Abnormal basket detection', '',
            f'The combined, cleaned Part A training and test files contain {len(orders)} unique orders. This descriptive unsupervised analysis deliberately uses the full cleaned population, not the supervised model-selection pipeline. Missing numeric features are median-imputed on the combined data. Orders are sorted by ID for deterministic input ordering; previous model artifacts are untouched.', '',
            table(['Feature','Median'], [(c,f'{medians[c]:.6f}') for c in ANOMALY_COLS]), '',
            f'Z-score: (value - mean) / population SD, flag absolute z > 3. Mean {mean:.6f}; SD {sd:.6f}; implied bounds {mean-3*sd:.6f} and {mean+3*sd:.6f}. IQR: Q1={q1:.6f}, Q3={q3:.6f}; lower={lo:.6f}, upper={hi:.6f}. Isolation Forest uses the five listed features, 100 trees, seed 42, contamination 0.01.', '',
            f'Ground truth is joined by order ID after predictions. {int(truth.sum())} of {len(truth_ids)} injected IDs survive cleaning; {len(truth_ids)-int(truth.sum())} are outside the evaluated population. Recall uses surviving positives.', '',
            table(headers,[fmt(r) for r in rows]), '',
            '## 4. Isolation Forest sensitivity and deployment recommendation', '',
            table(['Contamination', *headers[1:]],[fmt(r) for r in sensitivity]), '',
            f'Order value skewness: {skew:.6f}. Population SD all orders: {sd:.6f}; SD excluding injected anomalies (oracle diagnostic only): {clean_sd:.6f}. Potential flags masked by inflated mean/SD: {masked}.', '',
            recommendation, '',
            'Task 5 (restaurant recommender) will be appended by the separate recommender script.', '']


def main():
    np.random.seed(SEED)
    with threadpool_limits(limits=1):
        lines = ['# Part C — Customer intelligence', '', *segment(), *anomaly()]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Saved: {REPORT}')
    print('PART C TASKS 1–4 COMPLETE. All assertions passed.')


if __name__ == '__main__':
    main()
