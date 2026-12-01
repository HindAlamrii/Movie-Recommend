# Hybrid Movie Recommender System

A reproducible movie-ranking project built around the public [MovieLens 1M benchmark](https://grouplens.org/datasets/movielens/1m/). The maintained workflow blends collaborative filtering with movie-genre similarity and a popularity fallback. It is designed for top-N recommendation, not rating prediction.

## What it does

- Downloads the ratings and movie catalog files from GroupLens when they are not present locally. User demographic records are not loaded.
- Holds out each eligible user's latest timestamped rating, then fits all recommendation components on the remaining interactions.
- Trains implicit-feedback ALS using high ratings as positive preference, low ratings as negative preference, and neutral ratings as unobserved.
- Builds genre profiles from training ratings and combines ALS, content, and popularity rankings with reciprocal-rank fusion.
- Compares popularity, ALS, and hybrid rankings with Precision@K, Recall@K, NDCG@K, and catalog coverage on held-out positive ratings.

The test set is never used to fit ALS, genre profiles, or popularity scores. Evaluation treats held-out ratings of 4 stars or higher as relevant. This is a top-N ranking evaluation; the project does not claim RMSE or rating-prediction accuracy.

## Quick start

Use Python 3.10 or later. In a terminal from the repository root:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/MovieRecommender.ipynb
```

The notebook downloads the public MovieLens 1M archive into `data/ml-1m/` when needed. The dataset is excluded from Git by `.gitignore`. You can also download it from the official [GroupLens MovieLens 1M page](https://grouplens.org/datasets/movielens/1m/).

For Google Colab, open the notebook with the badge below. The repository code is cloned automatically and the notebook fetches the dataset into the temporary Colab runtime.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HindAlamrii/Hybrid-Movie-Recommender-System/blob/main/notebooks/MovieRecommender.ipynb)

## Project structure

- `notebooks/MovieRecommender.ipynb` - end-to-end data review, chronological holdout, model fitting, evaluation, and example recommendations.
- `src/data.py` - MovieLens data download and loading.
- `src/recommender.py` - leave-one-out split and hybrid ranking model.
- `src/evaluation.py` - ranking metric calculations.
- `report/MovieRecommendationSystem.pdf` - project method, evaluation protocol, and limitations.

## Reproducibility and interpretation

The notebook uses a fixed seed for the ALS model and for selecting up to 1,000 evaluation users. It reports the evaluation sample size alongside ranking metrics. Run the notebook to generate current measurements; no unverified model scores are hard-coded in this repository.

ALS is an implicit-feedback ranking component here. The hybrid score is a weighted reciprocal-rank fusion of ALS, content, and popularity lists. The model is not a causal or user-study evaluation, and offline ranking metrics do not guarantee that users will prefer the recommendations.
