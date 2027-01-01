import unittest

import numpy as np
import pandas as pd

from recommender.evaluate import evaluate, split_by_time

MOVIES = [10, 20, 30, 40]


def make_ratings(rows):
    return pd.DataFrame(rows, columns=["userId", "movie_id", "rating"])


def make_similarity(pairs):
    matrix = np.zeros((len(MOVIES), len(MOVIES)))
    for (movie, other), score in pairs.items():
        matrix[MOVIES.index(movie), MOVIES.index(other)] = score
    return matrix


class SplitByTimeTest(unittest.TestCase):
    def test_newest_ratings_are_hidden(self):
        ratings = pd.DataFrame({
            "userId": 1,
            "movie_id": range(10),
            "rating": 5.0,
            "timestamp": range(10, 0, -1),
        })
        train, validation, test = split_by_time(ratings)
        self.assertEqual(sorted(train["timestamp"]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(sorted(validation["timestamp"]), [7, 8])
        self.assertEqual(sorted(test["timestamp"]), [9, 10])


class EvaluateTest(unittest.TestCase):
    def test_rank_of_the_hit_affects_ndcg_but_not_recall(self):
        similarity = make_similarity({(10, 20): 0.9, (10, 30): 0.5})
        known = make_ratings([(1, 10, 5)])
        first, _ = evaluate(similarity, known, make_ratings([(1, 20, 5)]), MOVIES, k=2)
        second, _ = evaluate(similarity, known, make_ratings([(1, 30, 5)]), MOVIES, k=2)
        self.assertEqual((first["recall"][0], second["recall"][0]), (1, 1))
        self.assertAlmostEqual(first["ndcg"][0], 1)
        self.assertAlmostEqual(second["ndcg"][0], 1 / np.log2(3))

    def test_movies_already_rated_are_not_recommended(self):
        similarity = make_similarity({(10, 20): 0.9, (10, 30): 0.5})
        known = make_ratings([(1, 10, 5), (1, 20, 1)])
        result, _ = evaluate(similarity, known, make_ratings([(1, 30, 5)]), MOVIES, k=1)
        self.assertEqual(result["recall"][0], 1)

    def test_zero_scores_are_not_recommendations(self):
        similarity = np.zeros((4, 4))
        known = make_ratings([(1, 10, 5)])
        result, coverage = evaluate(similarity, known, make_ratings([(1, 20, 5)]), MOVIES)
        self.assertEqual(result["recall"][0], 0)
        self.assertEqual(coverage, 0)

    def test_per_movie_averages_over_each_liked_movie(self):
        similarity = make_similarity({(10, 30): 0.9})
        known = make_ratings([(1, 10, 5), (1, 20, 5)])
        hidden = make_ratings([(1, 30, 5)])
        together, _ = evaluate(similarity, known, hidden, MOVIES)
        separate, _ = evaluate(similarity, known, hidden, MOVIES, per_movie=True)
        self.assertEqual(together["recall"][0], 1)
        self.assertEqual(separate["recall"][0], 0.5)

    def test_picks_uses_everything_when_the_user_has_fewer_likes(self):
        similarity = make_similarity({(10, 30): 0.9})
        known = make_ratings([(1, 10, 5), (1, 20, 5)])
        hidden = make_ratings([(1, 30, 5)])
        one, _ = evaluate(similarity, known, hidden, MOVIES, picks=1, draws=50)
        five, _ = evaluate(similarity, known, hidden, MOVIES, picks=5)
        self.assertTrue(0 < one["recall"][0] < 1)
        self.assertEqual(five["recall"][0], 1)


if __name__ == "__main__":
    unittest.main()
