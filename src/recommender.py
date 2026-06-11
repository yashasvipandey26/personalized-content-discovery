"""End-to-end recommendation pipeline for Netflix Prize-style ratings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_data(users: int = 300, movies: int = 180, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic sparse ratings set with latent user preferences."""
    rng = np.random.default_rng(seed)
    genres = np.array(["Drama", "Comedy", "Action", "Sci-Fi", "Romance", "Thriller"])
    movie_factors = rng.normal(0, 1, (movies, 8))
    user_factors = rng.normal(0, 1, (users, 8))
    movie_bias = rng.normal(0, 0.35, movies)
    user_bias = rng.normal(0, 0.30, users)
    popularity = rng.zipf(1.55, movies).astype(float)
    popularity /= popularity.sum()

    rows = []
    start = np.datetime64("2004-01-01")
    for user in range(users):
        count = int(rng.integers(18, 46))
        chosen = rng.choice(movies, size=min(count, movies), replace=False, p=popularity)
        for order, movie in enumerate(chosen):
            raw = 3.35 + user_bias[user] + movie_bias[movie]
            raw += 0.48 * np.dot(user_factors[user], movie_factors[movie]) / np.sqrt(8)
            raw += rng.normal(0, 0.48)
            rating = float(np.clip(np.round(raw * 2) / 2, 1, 5))
            date = start + np.timedelta64(int(user * 3 + order * rng.integers(2, 11)), "D")
            rows.append((user + 1, movie + 1, rating, str(date)))

    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "date"])
    metadata = pd.DataFrame(
        {
            "movie_id": np.arange(1, movies + 1),
            "title": [f"Demo Film {i:03d}" for i in range(1, movies + 1)],
            "year": rng.integers(1980, 2006, movies),
            "genre": genres[np.argmax(movie_factors[:, : len(genres)], axis=1)],
        }
    )
    return ratings, metadata


def load_netflix(directory: Path, max_ratings: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Netflix combined_data_*.txt files and movie_titles.csv."""
    rows: list[tuple[int, int, float, str]] = []
    for file in sorted(directory.glob("combined_data_*.txt")):
        movie_id = None
        with file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line.endswith(":"):
                    movie_id = int(line[:-1])
                    continue
                user_id, rating, date = line.split(",")
                rows.append((int(user_id), int(movie_id), float(rating), date))
                if max_ratings and len(rows) >= max_ratings:
                    break
        if max_ratings and len(rows) >= max_ratings:
            break
    if not rows:
        raise FileNotFoundError("No combined_data_*.txt files found.")
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "date"])
    title_path = directory / "movie_titles.csv"
    metadata = pd.read_csv(
        title_path,
        names=["movie_id", "year", "title"],
        encoding="latin-1",
        on_bad_lines="skip",
    )
    metadata["genre"] = "Unknown"
    return ratings, metadata


def temporal_split(ratings: pd.DataFrame, holdout: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = ratings.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["user_id", "date"])
    rank = data.groupby("user_id").cumcount(ascending=False)
    test = data[rank < holdout].copy()
    train = data[rank >= holdout].copy()
    return train, test


class BiasModel:
    def fit(self, train: pd.DataFrame) -> "BiasModel":
        self.global_mean = float(train.rating.mean())
        self.user_bias = (train.groupby("user_id").rating.mean() - self.global_mean).to_dict()
        self.item_bias = (train.groupby("movie_id").rating.mean() - self.global_mean).to_dict()
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        score = self.global_mean + 0.55 * self.user_bias.get(user_id, 0) + 0.65 * self.item_bias.get(movie_id, 0)
        return float(np.clip(score, 1, 5))


class SVDModel:
    def __init__(self, factors: int = 24):
        self.factors = factors

    def fit(self, train: pd.DataFrame) -> "SVDModel":
        self.users = np.sort(train.user_id.unique())
        self.movies = np.sort(train.movie_id.unique())
        self.user_index = {v: i for i, v in enumerate(self.users)}
        self.movie_index = {v: i for i, v in enumerate(self.movies)}
        self.global_mean = float(train.rating.mean())
        matrix = np.full((len(self.users), len(self.movies)), np.nan)
        for row in train.itertuples():
            matrix[self.user_index[row.user_id], self.movie_index[row.movie_id]] = row.rating
        user_mean = np.nanmean(matrix, axis=1)
        filled = np.where(np.isnan(matrix), user_mean[:, None], matrix)
        centered = filled - user_mean[:, None]
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.factors, len(s))
        self.reconstructed = (u[:, :k] * s[:k]) @ vt[:k, :] + user_mean[:, None]
        self.fallback = BiasModel().fit(train)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        if user_id in self.user_index and movie_id in self.movie_index:
            return float(np.clip(self.reconstructed[self.user_index[user_id], self.movie_index[movie_id]], 1, 5))
        return self.fallback.predict(user_id, movie_id)


def rmse(model, test: pd.DataFrame) -> float:
    pred = np.array([model.predict(r.user_id, r.movie_id) for r in test.itertuples()])
    return float(np.sqrt(np.mean((test.rating.to_numpy() - pred) ** 2)))


def recommend(model, train: pd.DataFrame, user_id: int, movie_ids: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
    seen = set(train.loc[train.user_id == user_id, "movie_id"])
    candidates = [int(m) for m in movie_ids if m not in seen]
    scored = sorted(((m, model.predict(user_id, m)) for m in candidates), key=lambda x: x[1], reverse=True)
    return scored[:k]


def map_at_k(model, train: pd.DataFrame, test: pd.DataFrame, movie_ids: np.ndarray, k: int = 10) -> float:
    scores = []
    for user_id, group in test.groupby("user_id"):
        relevant = set(group.loc[group.rating >= 3.5, "movie_id"])
        if not relevant:
            continue
        recs = [movie for movie, _ in recommend(model, train, int(user_id), movie_ids, k)]
        hits = 0
        precision_sum = 0.0
        for rank, movie in enumerate(recs, 1):
            if movie in relevant:
                hits += 1
                precision_sum += hits / rank
        scores.append(precision_sum / min(len(relevant), k))
    return float(np.mean(scores)) if scores else 0.0


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    movie_ids = np.sort(pd.concat([train.movie_id, test.movie_id]).unique())
    models = {"Bias baseline": BiasModel(), "Truncated SVD": SVDModel(factors=24)}
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(train)
        fitted[name] = model
        results[name] = {
            "rmse": round(rmse(model, test), 4),
            "map_at_10": round(map_at_k(model, train, test, movie_ids), 4),
        }
    return results, fitted


def eda_summary(ratings: pd.DataFrame) -> dict:
    users = ratings.user_id.nunique()
    movies = ratings.movie_id.nunique()
    density = len(ratings) / (users * movies)
    return {
        "ratings": int(len(ratings)),
        "users": int(users),
        "movies": int(movies),
        "density_pct": round(100 * density, 3),
        "sparsity_pct": round(100 * (1 - density), 3),
        "mean_rating": round(float(ratings.rating.mean()), 3),
        "median_user_ratings": int(ratings.groupby("user_id").size().median()),
        "top_10_movie_share_pct": round(
            100 * ratings.movie_id.value_counts().head(10).sum() / len(ratings), 2
        ),
    }


def run(output: Path, data_dir: Path | None = None, max_ratings: int | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if data_dir:
        ratings, metadata = load_netflix(data_dir, max_ratings=max_ratings)
        mode = "netflix_subset"
    else:
        ratings, metadata = generate_demo_data()
        mode = "synthetic_demo"
    train, test = temporal_split(ratings)
    results, models = evaluate_models(train, test)
    best_name = max(results, key=lambda n: results[n]["map_at_10"])
    movie_ids = np.sort(ratings.movie_id.unique())
    sample_users = list(test.user_id.unique()[:3])
    samples = []
    for user in sample_users:
        for rank, (movie, score) in enumerate(recommend(models[best_name], train, int(user), movie_ids), 1):
            meta = metadata.loc[metadata.movie_id == movie].iloc[0]
            samples.append(
                {
                    "user_id": int(user),
                    "rank": rank,
                    "movie_id": int(movie),
                    "title": str(meta.title),
                    "predicted_rating": round(score, 3),
                }
            )
    summary = {
        "mode": mode,
        "split": "Per-user temporal holdout: latest 2 ratings",
        "relevance": "actual rating >= 3.5",
        "eda": eda_summary(ratings),
        "models": results,
        "best_ranking_model": best_name,
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(samples).to_csv(output / "sample_recommendations.csv", index=False)
    ratings.to_csv(output / "ratings_demo.csv", index=False)
    metadata.to_csv(output / "movies_demo.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--max-ratings", type=int)
    args = parser.parse_args()
    run(args.output, args.data_dir, args.max_ratings)
