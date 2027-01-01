"""Build the recommendations file that the app loads.

Run `python -m recommender.build`, or use the small MovieLens dataset:
`python -m recommender.build ml-latest-small`.
"""
import json
import sys

import pandas as pd

from recommender.collaborative import find_neighbours
from recommender.content import content_neighbours, content_similarity, load_movies
from recommender.hybrid import blend_neighbours, count_likes
from recommender.paths import DATA_DIR
from recommender.ratings import load_ratings

RECOMMENDATIONS_FILE = DATA_DIR / "recommendations.parquet"
# Shared fans needed to trust a pair of movies, chosen on validation data for each dataset
MIN_COMMON = {"ml-latest-small": 5, "ml-32m": 50}


def build_recommendations(movielens_dir="ml-32m"):
    """Return the hybrid neighbour table for every movie."""
    movies = load_movies()
    ratings = load_ratings(movielens_dir, movies["movie_id"])
    content = content_neighbours(content_similarity(movies), movies["movie_id"])
    collaborative = find_neighbours(ratings, min_common=MIN_COMMON[movielens_dir])
    table = blend_neighbours(content, collaborative, count_likes(ratings))
    return table.astype({"movie_id": "int32", "neighbour_id": "int32", "score": "float32"})


def load_movie_details():
    """Return what the app shows for each movie_id, most voted first.

    Columns: title, label ('Batman (1989)'), year, rating, votes, genres, overview.
    Missing years and ratings with under 10 votes are empty.
    """
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv").dropna(subset=["overview"])
    movies = movies.sort_values("vote_count", ascending=False).set_index("id")
    year = movies["release_date"].str[:4].fillna("")
    return pd.DataFrame({
        "title": movies["title"],
        "label": movies["title"] + year.map(lambda value: f" ({value})" if value else ""),
        "year": year,
        "rating": movies["vote_average"].where(movies["vote_count"] >= 10),
        "votes": movies["vote_count"],
        "genres": movies["genres"].map(lambda text: [genre["name"] for genre in json.loads(text)]),
        "overview": movies["overview"],
    })


if __name__ == "__main__":
    table = build_recommendations(*sys.argv[1:2])
    table.to_parquet(RECOMMENDATIONS_FILE, index=False)
    size = RECOMMENDATIONS_FILE.stat().st_size / 1e6
    print(f"Saved {len(table):,} rows for {table['movie_id'].nunique():,} movies "
          f"to {RECOMMENDATIONS_FILE} ({size:.1f} MB)")
