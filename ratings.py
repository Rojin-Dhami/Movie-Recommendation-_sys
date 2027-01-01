"""Connect MovieLens ratings to the TMDB movies.

Run `python ratings.py` for a coverage report, or pass another MovieLens
folder: `python ratings.py ml-32m`.
"""
import sys
from pathlib import Path

import pandas as pd


def load_ratings(movielens_dir, movie_ids):
    """Return userId, movie_id (TMDB), rating and timestamp for the given movies."""
    folder = Path(movielens_dir)

    links = pd.read_csv(folder / "links.csv", usecols=["movieId", "tmdbId"]).dropna()
    links["tmdbId"] = links["tmdbId"].astype("int32")
    links = links[links["tmdbId"].isin(movie_ids)]
    to_tmdb = links.set_index("movieId")["tmdbId"]

    # Filter in chunks so the 32M dataset does not have to fit in memory at once
    chunks = pd.read_csv(
        folder / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
        chunksize=2_000_000,
    )
    ratings = pd.concat(
        [chunk[chunk["movieId"].isin(to_tmdb.index)] for chunk in chunks],
        ignore_index=True,
    )
    ratings["movie_id"] = ratings["movieId"].map(to_tmdb).astype("int32")

    # Several MovieLens ids can share one TMDB id, so keep each user's latest rating
    ratings = ratings.sort_values("timestamp").drop_duplicates(["userId", "movie_id"], keep="last")
    return ratings[["userId", "movie_id", "rating", "timestamp"]].reset_index(drop=True)


def print_coverage(ratings, total_movies):
    counts = ratings.groupby("movie_id").size()
    print(f"Ratings kept:        {len(ratings):,}")
    print(f"Users:               {ratings['userId'].nunique():,}")
    print(f"Movies with ratings: {len(counts):,} of {total_movies:,}")
    print(f"Median per movie:    {counts.median():.0f}")
    for minimum in (5, 20, 50):
        print(f"Movies with {minimum}+ ratings: {(counts >= minimum).sum():,}")


if __name__ == "__main__":
    movielens_dir = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
    movies = pd.read_csv("tmdb_5000_movies.csv", usecols=["id", "overview"]).dropna()
    print_coverage(load_ratings(movielens_dir, movies["id"]), len(movies))
