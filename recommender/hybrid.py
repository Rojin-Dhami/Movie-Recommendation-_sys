"""Hybrid model: blend content and collaborative neighbours."""
import pandas as pd

from recommender.collaborative import LIKE_THRESHOLD

MAX_PICKS = 5
# A movie with this many likes trusts both models equally; more likes favour collaborative
HALF_TRUST = 2


def count_likes(ratings, like_threshold=LIKE_THRESHOLD):
    """Return the number of likes per movie_id."""
    return ratings.loc[ratings["rating"] >= like_threshold, "movie_id"].value_counts()


def blend_neighbours(content, collaborative, likes, half_trust=HALF_TRUST):
    """Combine two neighbour tables into one, best first.

    score = trust * collaborative + (1 - trust) * content
    trust = likes / (likes + half_trust)

    Movies without collaborative neighbours use content only.
    Columns: movie_id, neighbour_id, score.
    """
    trust = likes / (likes + half_trust)
    trust = trust[trust.index.isin(collaborative["movie_id"])]

    def weighted(table, weight):
        return table[["movie_id", "neighbour_id"]].assign(score=table["score"] * weight)

    content_trust = content["movie_id"].map(trust).fillna(0)
    collaborative_trust = collaborative["movie_id"].map(trust).fillna(0)
    combined = pd.concat([
        weighted(content, 1 - content_trust),
        weighted(collaborative, collaborative_trust),
    ])
    combined = combined.groupby(["movie_id", "neighbour_id"], as_index=False)["score"].sum()
    return combined.sort_values(
        ["movie_id", "score", "neighbour_id"], ascending=[True, False, True], ignore_index=True
    )


def recommend(neighbours, picked_ids, n=5):
    """Return the n best neighbour_id and score for 1 to MAX_PICKS picked movies."""
    picked_ids = set(picked_ids)
    if not 1 <= len(picked_ids) <= MAX_PICKS:
        raise ValueError(f"Pick between 1 and {MAX_PICKS} movies")
    rows = neighbours[
        neighbours["movie_id"].isin(picked_ids) & ~neighbours["neighbour_id"].isin(picked_ids)
    ]
    totals = rows.groupby("neighbour_id", as_index=False)["score"].sum()
    return totals.sort_values(
        ["score", "neighbour_id"], ascending=[False, True], ignore_index=True
    ).head(n)


def main_reasons(neighbours, picked_ids, recommended_ids):
    """Return, for each recommended movie, the picked movie that contributed most."""
    rows = neighbours[
        neighbours["movie_id"].isin(picked_ids) & neighbours["neighbour_id"].isin(recommended_ids)
    ]
    best = rows.sort_values("score", ascending=False).drop_duplicates("neighbour_id")
    return dict(zip(best["neighbour_id"], best["movie_id"]))
