"""Part C task 5: deterministic item-based collaborative filtering.
Run after partC_segments_anomalies.py from the repository root.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

SEED = 42
REPORT = Path('reports/partC_customer_intelligence.md')
MARKER = '## 5. Item-based restaurant recommender'
PLACEHOLDER = 'Task 5 (restaurant recommender) will be appended by the separate recommender script.'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


class ItemRecommender:
    """Mean-centred item cosine, computed on observed fitting ratings only."""
    def fit(self, ratings, restaurant_ids):
        assert not ratings.duplicated(['user_id', 'restaurant_id']).any()
        self.items = np.array(sorted(restaurant_ids), dtype=int)
        self.item_index = {int(i): j for j, i in enumerate(self.items)}
        matrix = ratings.pivot(index='user_id', columns='restaurant_id', values='rating').reindex(columns=self.items)
        self.user_index = {int(u): j for j, u in enumerate(matrix.index)}
        self.user_mean = matrix.mean(axis=1).to_numpy(dtype=float)
        self.global_mean = float(ratings.rating.mean())
        self.observed = matrix.notna().to_numpy()
        self.centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0).to_numpy(dtype=float)
        # Missing ratings contribute zero to the centred vectors, not to user means.
        norms = np.linalg.norm(self.centered, axis=0)
        unit = np.divide(self.centered, norms, out=np.zeros_like(self.centered), where=norms > 0)
        self.similarity = np.clip(unit.T @ unit, -1, 1)
        np.fill_diagonal(self.similarity, 0)
        self.neighbors = [np.lexsort((self.items, -row)) for row in self.similarity]
        assert np.isfinite(self.similarity).all()
        assert np.allclose(self.similarity, self.similarity.T)
        return self

    def predict(self, user_id, restaurant_id, return_reason=False):
        u = self.user_index.get(int(user_id))
        i = self.item_index.get(int(restaurant_id))
        if u is None:
            score, reason = self.global_mean, 'global mean'
        elif i is None:
            score, reason = self.user_mean[u], 'user mean'
        else:
            row = self.similarity[i]
            candidates = self.neighbors[i]
            # Restrict to the user's rated items BEFORE taking the top ten.
            chosen = candidates[(row[candidates] > 0) & self.observed[u, candidates]][:10]
            if len(chosen) == 0:
                score, reason = self.user_mean[u], 'user mean'
            else:
                weights = row[chosen]
                score = self.user_mean[u] + np.dot(weights, self.centered[u, chosen]) / np.abs(weights).sum()
                reason = 'neighbors'
        return (float(score), reason) if return_reason else float(score)

    def top_five(self, user_id):
        u = self.user_index.get(int(user_id))
        rated = self.observed[u] if u is not None else np.zeros(len(self.items), dtype=bool)
        candidates = [(int(i), round(self.predict(user_id, i), 6)) for i in self.items[~rated]]
        # Ranking rule: descending rounded score, ascending numeric restaurant ID.
        return sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:5]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def main():
    np.random.seed(SEED)
    if not REPORT.exists():
        raise FileNotFoundError('Run scripts/partC_segments_anomalies.py first.')
    original_report = REPORT.read_text(encoding='utf-8')
    ratings = pd.read_csv('data/interactions.csv')
    assert set(['user_id', 'restaurant_id', 'rating']).issubset(ratings.columns)
    assert not ratings[['user_id', 'restaurant_id', 'rating']].isna().any().any()
    assert ratings.rating.between(1, 5).all()
    assert not ratings.duplicated(['user_id', 'restaurant_id']).any()
    items = sorted(ratings.restaurant_id.unique())
    users = ratings.user_id.nunique()
    sparsity = 1 - len(ratings) / (users * len(items))
    print(f'Ratings: {len(ratings)}; observed users: {users}; restaurants: {len(items)}; sparsity: {sparsity:.9f}')
    # Split rating rows, not order data; use no held-out rating in any fitted statistic.
    train, test = train_test_split(ratings, test_size=.2, random_state=SEED)
    assert len(train) + len(test) == len(ratings)
    assert not set(train.index).intersection(test.index)
    with threadpool_limits(limits=1):
        model = ItemRecommender().fit(train, items)
        scored = [model.predict(u, i, return_reason=True) for u, i in test[['user_id', 'restaurant_id']].itertuples(index=False, name=None)]
        pred = np.array([v for v, _ in scored])
        reasons = pd.Series([reason for _, reason in scored]).value_counts()
        baseline = rmse(test.rating, np.full(len(test), model.global_mean))
        cf = rmse(test.rating, pred)
        assert np.isfinite(pred).all()
        assert model.predict(-1, items[0]) == model.global_mean
        assert model.predict(int(train.user_id.iloc[0]), -1) == model.user_mean[model.user_index[int(train.user_id.iloc[0])]]
        print(f'Rating split: train={len(train)}; test={len(test)}; seed={SEED}')
        print(f'Training global mean: {model.global_mean:.9f}')
        print(f'Global-mean baseline RMSE: {baseline:.9f}')
        print(f'Item-based CF RMSE: {cf:.9f}')
        improvement = 100 * (baseline - cf) / baseline
        print(f'RMSE reduction: {improvement:.6f}%')
        print(f'Prediction paths: {dict(reasons)}')
        # Refit only after the held-out evaluation is finished. This is for serving examples.
        full = ItemRecommender().fit(ratings, items)
        recommendations = []
        for user in (1, 2, 3):
            top = full.top_five(user)
            rated = set(ratings.loc[ratings.user_id == user, 'restaurant_id'])
            assert len(top) == 5 and len({i for i, _ in top}) == 5
            assert not rated.intersection(i for i, _ in top)
            assert top == sorted(top, key=lambda pair: (-pair[1], pair[0]))
            print(f'User {user}: {[(i, f"{score:.6f}") for i, score in top]}')
            recommendations.extend((user, rank, i, f'{score:.6f}') for rank, (i, score) in enumerate(top, 1))
    lines = [MARKER, '',
             'The rating panel is separate from the order/customer dataset. A rating user ID is not a customer ID.', '',
             table(['Statistic', 'Value'], [('Ratings',len(ratings)),('Observed users',users),('Restaurants',len(items)),('Sparsity',f'{sparsity:.9f}'),('Training ratings',len(train)),('Test ratings',len(test)),('Random seed',SEED)]), '',
             'Sparsity is 1 - observed ratings / (observed users x restaurants). The generator defines 3,000 possible users; the matrix uses the users with at least one observed rating.', '',
             '### 5.1 Algorithm', '',
             'Split rating rows 80/20 with seed 42. Fit each user mean and the global mean on training ratings only. Centre observed ratings by subtracting their user mean; fill missing centred entries with zero for cosine computation only.', '',
             'For item vectors a and b, cosine = dot(a,b) / (norm(a)*norm(b)); zero-norm similarity is zero. The diagonal is excluded. For each target item, restrict candidates to restaurants already rated by the user and strictly positive similarity, then take up to 10 in descending similarity order, breaking exact ties by smaller restaurant ID.', '',
             'Prediction = user mean + sum(similarity * centred rating) / sum(abs(similarity)). With no eligible neighbor, return the user mean; for an unseen user, return the fitting global mean. Predictions are not clipped or rounded for RMSE. No test ratings enter fitted means or similarities.', '',
             '### 5.2 Held-out rating evaluation', '',
             f'Global mean of fitting ratings: {model.global_mean:.9f}.', '',
             table(['Model','Test RMSE'], [('Training global-mean baseline',f'{baseline:.9f}'),('Item-based collaborative filtering',f'{cf:.9f}')]), '',
             f'RMSE reduction: {improvement:.6f}%.', '',
             table(['Prediction path','Test rating count'], [(r,int(reasons.get(r,0))) for r in ('neighbors','user mean','global mean')]), '',
             'The sparse rating matrix limits available neighbors. Fallbacks avoid undefined predictions, but cannot personalize recommendations for a new user. The synthetic ratings do not establish real-world relevance.', '',
             '### 5.3 Top-five restaurant recommendations', '',
             'After evaluation, refit on all ratings for these examples only. Exclude every restaurant the user has already rated in the full panel. Sort descending by predictions rounded to six decimals, then ascending restaurant ID.', '',
             table(['User ID','Rank','Restaurant ID','Predicted rating'],recommendations), '',
             'Assertions passed: disjoint rating splits, finite predictions, fallback behavior, unique recommendations, no rated items recommended, and deterministic ranking.', '']
    # Preserve tasks 1–4 and replace only our own section on subsequent runs.
    prefix = original_report.split(MARKER, 1)[0].replace(PLACEHOLDER, '').rstrip()
    REPORT.write_text(prefix + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print(f'Saved: {REPORT}')
    print('PART C TASK 5 COMPLETE. All assertions passed.')


if __name__ == '__main__':
    main()
