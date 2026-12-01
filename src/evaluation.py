"""Leakage-aware leave-one-out ranking evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .recommender import HybridMovieRecommender


def evaluate_recommenders(
    recommender: HybridMovieRecommender,
    test: pd.DataFrame,
    *,
    k: int = 10,
    relevant_rating: float = 4.0,
    max_users: int | None = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare popularity, ALS, and hybrid rankings on held-out positive ratings."""
    if k < 1:
        raise ValueError("k must be positive")
    relevant = test.loc[test["rating"] >= relevant_rating, ["userId", "movieId"]].copy()
    relevant = relevant.loc[relevant["userId"].isin(recommender.user_to_idx_)]
    if relevant.empty:
        raise ValueError("No held-out ratings meet the relevance threshold")
    relevant = relevant.drop_duplicates("userId")
    if max_users is not None and len(relevant) > max_users:
        relevant = relevant.sample(n=max_users, random_state=random_state)

    rows = []
    catalog_size = len(recommender.movie_ids_)
    for strategy in ("popularity", "als", "hybrid"):
        hits = 0
        precision = []
        ndcg = []
        recommended_items: set[int] = set()
        for user_id, movie_id in relevant.itertuples(index=False, name=None):
            recs = recommender.recommend(int(user_id), n=k, strategy=strategy)
            rec_ids = recs["movieId"].astype(int).tolist()
            recommended_items.update(rec_ids)
            try:
                position = rec_ids.index(int(movie_id)) + 1
            except ValueError:
                position = 0
            hit = int(position > 0)
            hits += hit
            precision.append(hit / k)
            ndcg.append(1.0 / np.log2(position + 1) if hit else 0.0)
        rows.append({
            "Model": strategy.title(),
            f"Precision@{k}": float(np.mean(precision)),
            f"Recall@{k}": float(hits / len(relevant)),
            f"NDCG@{k}": float(np.mean(ndcg)),
            f"Catalog coverage@{k}": float(len(recommended_items) / catalog_size),
            "Evaluated users": int(len(relevant)),
        })
    return pd.DataFrame(rows)
