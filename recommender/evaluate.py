"""Test recommenders: hide movies each user liked, then see which model finds them."""
import numpy as np
import pandas as pd

LIKE_THRESHOLD = 4.0


def split_by_time(ratings, validation=0.2, test=0.2):
    """Split each user's ratings into oldest (train), newer (validation) and newest (test)."""
    ratings = ratings.sort_values(["userId", "timestamp", "movie_id"])
    by_user = ratings.groupby("userId")
    # The tiny offset keeps float rounding from moving a rating across a boundary
    position = by_user.cumcount() / by_user["movie_id"].transform("size") + 1e-9
    in_test = position >= 1 - test
    in_validation = (position >= 1 - test - validation) & ~in_test
    return ratings[~in_test & ~in_validation], ratings[in_validation], ratings[in_test]


def neighbours_to_matrix(neighbours, movie_ids):
    """Turn a neighbour table into a movie x movie score matrix ordered by `movie_ids`."""
    index = pd.Index(movie_ids)
    matrix = np.zeros((len(index), len(index)), dtype="float32")
    rows = index.get_indexer(neighbours["movie_id"])
    columns = index.get_indexer(neighbours["neighbour_id"])
    matrix[rows, columns] = neighbours["score"]
    return matrix


def popularity_matrix(ratings, movie_ids):
    """Baseline: recommend the most liked movies, whatever the user picked."""
    likes = ratings.loc[ratings["rating"] >= LIKE_THRESHOLD, "movie_id"].value_counts()
    counts = likes.reindex(movie_ids, fill_value=0).to_numpy(dtype="float32")
    return np.broadcast_to(counts, (len(counts), len(counts)))


def evaluate(similarity, known, hidden, movie_ids, k=10, per_movie=False, picks=None, draws=10):
    """Score a movie x movie matrix on each user's hidden likes.

    Movies the user already rated in `known` are never recommended.
    By default, recommend from all the user's liked movies together.
    per_movie=True: recommend from one liked movie at a time and average the results.
    picks=5:        recommend from up to 5 random liked movies, like the app's picker,
                    and average over `draws` random choices.

    Returns (one row of metrics per user, share of the catalogue recommended).
    """
    index = pd.Index(movie_ids)
    k = min(k, len(index))
    known = known.assign(column=index.get_indexer(known["movie_id"]))
    hidden = hidden.assign(column=index.get_indexer(hidden["movie_id"]))
    hidden_likes = hidden[hidden["rating"] >= LIKE_THRESHOLD].groupby("userId")["column"]
    targets = {user: columns.to_numpy() for user, columns in hidden_likes}

    discounts = 1 / np.log2(np.arange(2, k + 2))
    recommended = np.zeros(len(index), dtype=bool)
    results = []
    for user, history in known.groupby("userId"):
        liked = history.loc[history["rating"] >= LIKE_THRESHOLD, "column"].to_numpy()
        if user not in targets or len(liked) == 0:
            continue
        target = np.zeros(len(index), dtype=bool)
        target[targets[user]] = True

        if per_movie:
            scores = np.array(similarity[liked], dtype="float32")
        elif picks:
            # Seeding by user gives every model the same random picks
            rng = np.random.default_rng([0, user])
            size = min(picks, len(liked))
            scores = np.stack([
                similarity[rng.choice(liked, size, replace=False)].sum(axis=0)
                for _ in range(draws)
            ])
        else:
            scores = np.array(similarity[liked], dtype="float32").sum(axis=0, keepdims=True)
        scores[:, history["column"].to_numpy()] = -np.inf

        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        # A score of 0 means the model has no opinion, so it is not a recommendation
        valid = np.take_along_axis(scores, top, axis=1) > 0
        hits = target[top] & valid
        recommended[top[valid]] = True

        ideal = discounts[:target.sum()].sum()
        results.append({
            "userId": user,
            "recall": (hits.sum(axis=1) / target.sum()).mean(),
            "ndcg": ((hits * discounts).sum(axis=1) / ideal).mean(),
        })
    return pd.DataFrame(results, columns=["userId", "recall", "ndcg"]), recommended.mean()
