"""Hybrid movie recommendations using implicit ALS, genres, and popularity."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

Strategy = Literal["popularity", "als", "hybrid"]


def leave_one_out_split(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold each eligible user's latest rating out; users with one rating stay in train."""
    required = {"userId", "movieId", "rating", "timestamp"}
    missing = required.difference(ratings.columns)
    if missing:
        raise KeyError(f"Ratings are missing columns: {sorted(missing)}")
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Expected at most one rating per user and movie")

    counts = ratings.groupby("userId")["movieId"].transform("size")
    eligible = ratings.loc[counts >= 2].copy()
    if eligible.empty:
        raise ValueError("At least one user must have two or more ratings")
    eligible = eligible.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    test_indices = eligible.groupby("userId", sort=False).tail(1).index
    test = ratings.loc[test_indices].copy().reset_index(drop=True)
    train = ratings.drop(index=test_indices).copy().reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty partition")
    return train, test


class HybridMovieRecommender:
    """Train ALS on train-only feedback and blend it with genre and popularity ranks."""

    def __init__(
        self,
        *,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 20,
        random_state: int = 42,
        positive_rating: float = 4.0,
        negative_rating: float = 2.0,
    ) -> None:
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state
        self.positive_rating = positive_rating
        self.negative_rating = negative_rating

    def fit(self, train: pd.DataFrame, movies: pd.DataFrame, *, show_progress: bool = True) -> "HybridMovieRecommender":
        required_ratings = {"userId", "movieId", "rating"}
        required_movies = {"movieId", "title", "genres"}
        if required_ratings.difference(train.columns):
            raise KeyError(f"Training ratings need columns {sorted(required_ratings)}")
        if required_movies.difference(movies.columns):
            raise KeyError(f"Movie catalog needs columns {sorted(required_movies)}")
        if train.empty or movies.empty:
            raise ValueError("Training ratings and movie catalog must not be empty")

        self.movies_ = movies.drop_duplicates("movieId").set_index("movieId").copy()
        self.movie_ids_ = self.movies_.index.to_numpy()
        self.movie_to_idx_ = {int(movie_id): idx for idx, movie_id in enumerate(self.movie_ids_)}
        self.user_ids_ = np.sort(train["userId"].unique())
        self.user_to_idx_ = {int(user_id): idx for idx, user_id in enumerate(self.user_ids_)}
        unknown_movies = set(train["movieId"].unique()).difference(self.movie_to_idx_)
        if unknown_movies:
            raise ValueError(f"Ratings include {len(unknown_movies)} movies missing from the catalog")

        user_idx = train["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int32)
        item_idx = train["movieId"].map(self.movie_to_idx_).to_numpy(dtype=np.int32)
        rating = train["rating"].to_numpy(dtype=np.float32)
        # Positive ratings express preference; low ratings express dislike; 3-star ratings are neutral.
        feedback = np.where(rating >= self.positive_rating, rating, np.where(rating <= self.negative_rating, -rating, 0.0))
        self.preference_matrix_ = csr_matrix((feedback, (user_idx, item_idx)), shape=(len(self.user_ids_), len(self.movie_ids_)), dtype=np.float32)
        self.preference_matrix_.eliminate_zeros()
        seen = np.ones(len(train), dtype=np.float32)
        self.seen_matrix_ = csr_matrix((seen, (user_idx, item_idx)), shape=self.preference_matrix_.shape, dtype=np.float32)

        self.als_ = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
        self.als_.fit(self.preference_matrix_, show_progress=show_progress)

        genres = self.movies_["genres"].fillna("").replace("", "Unknown").astype(str)
        self.genre_vectorizer_ = TfidfVectorizer(token_pattern=r"[^|]+", lowercase=True)
        self.genre_matrix_ = self.genre_vectorizer_.fit_transform(genres.tolist()).tocsr()
        likes = train.loc[train["rating"] >= self.positive_rating]
        if likes.empty:
            self.user_profiles_ = csr_matrix((len(self.user_ids_), self.genre_matrix_.shape[1]), dtype=np.float32)
        else:
            like_users = likes["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int32)
            like_items = likes["movieId"].map(self.movie_to_idx_).to_numpy(dtype=np.int32)
            weights = (likes["rating"].to_numpy(dtype=np.float32) - 3.0)
            like_matrix = csr_matrix((weights, (like_users, like_items)), shape=self.preference_matrix_.shape, dtype=np.float32)
            self.user_profiles_ = normalize(like_matrix @ self.genre_matrix_, norm="l2").tocsr()

        stats = train.groupby("movieId")["rating"].agg(["mean", "count"])
        global_mean = float(train["rating"].mean())
        prior_strength = 25.0
        self.popularity_scores_ = np.full(len(self.movie_ids_), global_mean, dtype=np.float32)
        for movie_id, row in stats.iterrows():
            idx = self.movie_to_idx_[int(movie_id)]
            count = float(row["count"])
            self.popularity_scores_[idx] = (count / (count + prior_strength) * row["mean"] + prior_strength / (count + prior_strength) * global_mean)
        return self

    def _top_unseen(self, scores: np.ndarray, seen_indices: Iterable[int], n: int) -> list[int]:
        scores = np.asarray(scores, dtype=np.float64).copy()
        if scores.ndim != 1 or len(scores) != len(self.movie_ids_):
            raise ValueError("Score vector must match the movie catalog")
        seen = np.fromiter(seen_indices, dtype=np.int64)
        if seen.size:
            scores[seen] = -np.inf
        n = min(max(int(n), 0), int(np.isfinite(scores).sum()))
        if n == 0:
            return []
        candidates = np.argpartition(scores, -n)[-n:]
        candidates = candidates[np.argsort(scores[candidates])[::-1]]
        return candidates.tolist()

    def _als_rank(self, user_idx: int, n: int) -> tuple[list[int], list[float]]:
        n = min(n, len(self.movie_ids_))
        item_ids, scores = self.als_.recommend(
            user_idx,
            self.seen_matrix_[user_idx],
            N=n,
            filter_already_liked_items=True,
        )
        return (
            np.asarray(item_ids, dtype=int).tolist(),
            np.asarray(scores, dtype=float).tolist(),
        )

    def recommend(self, user_id: int, *, n: int = 10, strategy: Strategy = "hybrid") -> pd.DataFrame:
        """Return unseen recommendations for a raw MovieLens user ID."""
        if n < 1:
            raise ValueError("n must be positive")
        if strategy not in {"popularity", "als", "hybrid"}:
            raise ValueError("strategy must be 'popularity', 'als', or 'hybrid'")
        user_idx = self.user_to_idx_.get(int(user_id))
        seen_indices = [] if user_idx is None else self.seen_matrix_[user_idx].indices
        candidate_n = min(len(self.movie_ids_), max(100, n * 20))

        if strategy == "popularity" or user_idx is None:
            ranking = self._top_unseen(self.popularity_scores_, seen_indices, n)
            result_scores = {idx: float(self.popularity_scores_[idx]) for idx in ranking}
        elif strategy == "als":
            als_ids, als_scores = self._als_rank(user_idx, candidate_n)
            ranking = als_ids[:n]
            result_scores = dict(zip(als_ids, als_scores))
        else:
            channel_rankings: list[tuple[float, list[int]]] = []
            als_ids, _ = self._als_rank(user_idx, candidate_n)
            channel_rankings.append((0.55, als_ids))
            profile = self.user_profiles_.getrow(user_idx)
            if profile.nnz:
                content_scores = (self.genre_matrix_ @ profile.T).toarray().ravel()
                channel_rankings.append((0.30, self._top_unseen(content_scores, seen_indices, candidate_n)))
            channel_rankings.append((0.15, self._top_unseen(self.popularity_scores_, seen_indices, candidate_n)))
            fused: dict[int, float] = {}
            for weight, candidate_ids in channel_rankings:
                for rank, item_idx in enumerate(candidate_ids, start=1):
                    fused[item_idx] = fused.get(item_idx, 0.0) + weight / (60.0 + rank)
            ranking = sorted(fused, key=fused.get, reverse=True)[:n]
            result_scores = fused

        result = self.movies_.iloc[ranking].reset_index().rename(columns={"index": "movieId"})
        result.insert(0, "rank", np.arange(1, len(result) + 1))
        result["score"] = [float(result_scores.get(idx, 0.0)) for idx in ranking]
        result["strategy"] = strategy if user_idx is not None else "popularity_fallback"
        return result[["rank", "movieId", "title", "genres", "score", "strategy"]]
