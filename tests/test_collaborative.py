import unittest

import pandas as pd

from recommender.collaborative import find_neighbours


def make_ratings(fans, rating=5.0):
    rows = [(user, movie, rating) for movie, users in fans.items() for user in users]
    return pd.DataFrame(rows, columns=["userId", "movie_id", "rating"])


class FindNeighboursTest(unittest.TestCase):
    def test_score_is_shared_fans_adjusted_for_popularity(self):
        # Movies 20 and 30 both share 2 fans with movie 10, but 30 is far more popular
        ratings = make_ratings({10: [1, 2], 20: [1, 2], 30: [1, 2, 3, 4, 5, 6, 7, 8]})
        result = find_neighbours(ratings, min_common=1)
        result = result[result["movie_id"] == 10]
        self.assertEqual(result["neighbour_id"].tolist(), [20, 30])
        self.assertAlmostEqual(result["score"].iloc[0], 1.0, places=5)
        self.assertAlmostEqual(result["score"].iloc[1], 0.5, places=5)

    def test_pairs_with_too_few_shared_fans_are_ignored(self):
        ratings = make_ratings({10: [1, 2, 3], 20: [1, 2, 3], 30: [1, 2]})
        result = find_neighbours(ratings, min_common=3)
        pairs = set(zip(result["movie_id"], result["neighbour_id"]))
        self.assertEqual(pairs, {(10, 20), (20, 10)})

    def test_low_ratings_do_not_count_as_likes(self):
        liked = make_ratings({10: [1, 2]})
        disliked = make_ratings({20: [1, 2]}, rating=2.0)
        result = find_neighbours(pd.concat([liked, disliked]), min_common=1)
        self.assertTrue(result.empty)

    def test_top_k_keeps_the_best_neighbours(self):
        ratings = make_ratings({10: [1, 2, 3], 20: [1, 2, 3], 30: [1, 2], 40: [1]})
        result = find_neighbours(ratings, min_common=1, top_k=1)
        self.assertEqual(result.loc[result["movie_id"] == 10, "neighbour_id"].tolist(), [20])


if __name__ == "__main__":
    unittest.main()
