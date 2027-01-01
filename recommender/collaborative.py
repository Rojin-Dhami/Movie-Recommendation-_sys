"""Item-based collaborative filtering: people who liked X also liked Y."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

LIKE_THRESHOLD = 4.0
MIN_COMMON = 5
TOP_K = 50


def build_like_matrix(ratings, like_threshold=LIKE_THRESHOLD):
    """Return a user x movie matrix (1 = liked) and the movie_id of each column."""
    likes = ratings[ratings["rating"] >= like_threshold]
    user_codes, _ = pd.factorize(likes["userId"])
    movie_codes, movie_ids = pd.factorize(likes["movie_id"], sort=True)
    values = np.ones(len(likes), dtype="float32")
    matrix = csr_matrix(
        (values, (user_codes, movie_codes)),
        shape=(likes["userId"].nunique(), len(movie_ids)),
    )
    return matrix, np.asarray(movie_ids)


def find_neighbours(ratings, like_threshold=LIKE_THRESHOLD, min_common=MIN_COMMON, top_k=TOP_K):
    """Return each movie's most similar movies, best first.

    Columns: movie_id, neighbour_id, score (0 to 1), common_likes.
    Movies without a reliable neighbour are left out.
    """
    matrix, movie_ids = build_like_matrix(ratings, like_threshold)
    common = (matrix.T @ matrix).tocsr()
    likes = common.diagonal()

    tables = []
    for i, movie_id in enumerate(movie_ids):
        row = common[i]
        keep = (row.indices != i) & (row.data >= min_common)
        others, shared = row.indices[keep], row.data[keep]
        # Cosine similarity: dividing by popularity stops hits from matching everything
        scores = shared / np.sqrt(likes[i] * likes[others])
        best = np.lexsort((movie_ids[others], -scores))[:top_k]
        tables.append(pd.DataFrame({
            "movie_id": movie_id,
            "neighbour_id": movie_ids[others[best]],
            "score": scores[best],
            "common_likes": shared[best].astype("int32"),
        }))

    columns = ["movie_id", "neighbour_id", "score", "common_likes"]
    tables = [table for table in tables if len(table)]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=columns)
