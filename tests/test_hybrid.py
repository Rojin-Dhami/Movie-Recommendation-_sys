import unittest

import numpy as np
import pandas as pd

from recommender.content import content_neighbours
from recommender.hybrid import blend_neighbours, main_reasons, recommend


def make_table(rows):
    return pd.DataFrame(rows, columns=["movie_id", "neighbour_id", "score"])


def scores_for(table, movie_id):
    rows = table[table["movie_id"] == movie_id]
    return dict(zip(rows["neighbour_id"], rows["score"]))


class ContentNeighboursTest(unittest.TestCase):
    def test_keeps_best_other_movies_with_a_score(self):
        similarity = np.array([[1, 0.2, 0.8], [0.2, 1, 0], [0.8, 0, 1]])
        table = content_neighbours(similarity, [10, 20, 30], top_k=2)
        pairs = list(zip(table["movie_id"], table["neighbour_id"]))
        self.assertEqual(pairs, [(10, 30), (10, 20), (20, 10), (30, 10)])


class BlendNeighboursTest(unittest.TestCase):
    def setUp(self):
        self.content = make_table([(1, 7, 0.4), (1, 8, 0.4), (2, 7, 0.4)])
        self.collaborative = make_table([(1, 8, 0.8), (1, 9, 0.8)])

    def test_trust_sets_the_mix(self):
        # 6 likes with half_trust=2 gives trust 0.75
        result = scores_for(
            blend_neighbours(self.content, self.collaborative, pd.Series({1: 6}), half_trust=2), 1
        )
        self.assertAlmostEqual(result[7], 0.1)
        self.assertAlmostEqual(result[8], 0.7)
        self.assertAlmostEqual(result[9], 0.6)

    def test_content_keeps_full_weight_without_collaborative_neighbours(self):
        # Movie 2 has likes, but not enough shared fans to have neighbours
        likes = pd.Series({1: 6, 2: 6})
        result = scores_for(blend_neighbours(self.content, self.collaborative, likes), 2)
        self.assertEqual(result, {7: 0.4})


class RecommendTest(unittest.TestCase):
    def setUp(self):
        self.neighbours = make_table([(1, 2, 0.9), (1, 7, 0.5), (1, 8, 0.3), (2, 1, 0.9), (2, 8, 0.3)])

    def test_scores_add_up_and_picks_are_excluded(self):
        result = recommend(self.neighbours, [1, 2])
        self.assertEqual(result["neighbour_id"].tolist(), [8, 7])
        self.assertAlmostEqual(result["score"][0], 0.6)

    def test_main_reason_is_the_strongest_pick(self):
        neighbours = make_table([(1, 7, 0.2), (2, 7, 0.6), (3, 7, 0.9), (1, 8, 0.1)])
        self.assertEqual(main_reasons(neighbours, [1, 2], [7, 8]), {7: 2, 8: 1})

    def test_rejects_no_picks_and_too_many_picks(self):
        for picks in ([], [1, 2, 3, 4, 5, 6]):
            with self.assertRaises(ValueError):
                recommend(self.neighbours, picks)


if __name__ == "__main__":
    unittest.main()
