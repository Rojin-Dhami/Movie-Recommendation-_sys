import unittest

import pandas as pd

from recommender.genres import list_genres, top_in_genre

MOVIES = pd.DataFrame(
    [
        (1, ["Comedy"], 9.5, 12),
        (2, ["Comedy", "Drama"], 8.0, 9000),
        (3, ["Comedy"], 5.0, 9000),
        (4, ["Drama"], 9.0, 9000),
        (5, ["Comedy"], None, 3),
    ],
    columns=["id", "genres", "rating", "votes"],
).set_index("id")


class GenresTest(unittest.TestCase):
    def test_small_genres_are_left_out(self):
        self.assertEqual(list_genres(MOVIES, min_movies=2), ["Comedy", "Drama"])
        self.assertEqual(list_genres(MOVIES, min_movies=3), ["Comedy"])

    def test_widely_loved_movie_beats_a_few_perfect_votes(self):
        self.assertEqual(top_in_genre(MOVIES, "Comedy", n=2), [2, 1])

    def test_unrated_movies_rank_between_good_and_bad(self):
        self.assertEqual(top_in_genre(MOVIES, "Comedy"), [2, 1, 5, 3])


if __name__ == "__main__":
    unittest.main()
