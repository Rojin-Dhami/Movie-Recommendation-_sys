"""Build the recommendations file that the app loads.

Run `python -m recommender.build`, or pass another MovieLens folder inside data:
`python -m recommender.build ml-32m`.
"""
import sys

import pandas as pd

from recommender.collaborative import find_neighbours
from recommender.content import content_neighbours, content_similarity, load_movies
from recommender.hybrid import blend_neighbours, count_likes
from recommender.paths import DATA_DIR
from recommender.ratings import load_ratings

RECOMMENDATIONS_FILE = DATA_DIR / "recommendations.parquet"


def build_recommendations(movielens_dir="ml-latest-small"):
    """Return the hybrid neighbour table for every movie."""
    movies = load_movies()
    ratings = load_ratings(movielens_dir, movies["movie_id"])
    content = content_neighbours(content_similarity(movies), movies["movie_id"])
    table = blend_neighbours(content, find_neighbours(ratings), count_likes(ratings))
    return table.astype({"movie_id": "int32", "neighbour_id": "int32", "score": "float32"})


def load_titles():
    """Return a label like 'Batman (1989)' for each movie_id."""
    movies = pd.read_csv(
        DATA_DIR / "tmdb_5000_movies.csv", usecols=["id", "title", "overview", "release_date"]
    ).dropna(subset=["overview"])
    year = movies["release_date"].str[:4]
    labels = movies["title"] + (" (" + year + ")").fillna("")
    return pd.Series(labels.to_numpy(), index=movies["id"]).sort_values()


if __name__ == "__main__":
    table = build_recommendations(*sys.argv[1:2])
    table.to_parquet(RECOMMENDATIONS_FILE, index=False)
    size = RECOMMENDATIONS_FILE.stat().st_size / 1e6
    print(f"Saved {len(table):,} rows for {table['movie_id'].nunique():,} movies "
          f"to {RECOMMENDATIONS_FILE} ({size:.1f} MB)")
