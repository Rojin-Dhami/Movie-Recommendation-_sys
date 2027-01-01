import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from recommender.paths import DATA_DIR

APP = str(DATA_DIR.parent / "app.py")
TITLES = pd.Series({1: "Batman (1966)", 2: "Batman (1989)", 3: "Up (2009)", 4: "Jaws (1975)"})
NEIGHBOURS = pd.DataFrame(
    [(1, 2, 0.9), (1, 3, 0.5), (2, 1, 0.9), (2, 4, 0.7)],
    columns=["movie_id", "neighbour_id", "score"],
)


class AppTestCase(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "recommendations.parquet"
        NEIGHBOURS.to_parquet(self.file)
        for target in (
            patch("recommender.build.load_titles", return_value=TITLES),
            patch("recommender.build.RECOMMENDATIONS_FILE", self.file),
        ):
            target.start()
            self.addCleanup(target.stop)

    def run_app(self, picks=(), key=None):
        app = AppTest.from_file(APP)
        if key:
            app.secrets["TMDB_API_KEY"] = key
        app.run()
        if picks:
            app.multiselect[0].set_value(list(picks))
            app.button[0].click().run()
        self.assertFalse(app.exception)
        return app

    def shown(self, app):
        return [m.value.strip("*") for m in app.markdown if m.value.startswith("**")]

    def test_movies_sharing_a_title_are_separate_picks(self):
        self.assertEqual(self.shown(self.run_app([1])), ["Batman (1989)", "Up (2009)"])
        self.assertEqual(self.shown(self.run_app([1, 2])), ["Jaws (1975)", "Up (2009)"])

    def test_poster_is_requested_by_movie_id(self):
        response = Mock(json=Mock(return_value={"poster_path": "/p.jpg"}))
        with patch("requests.get", return_value=response) as get:
            self.run_app([1], key="test-key")
        urls = {call.args[0] for call in get.call_args_list}
        self.assertEqual(urls, {
            "https://api.themoviedb.org/3/movie/2", "https://api.themoviedb.org/3/movie/3"
        })

    def test_recommendations_still_show_when_posters_fail(self):
        with patch("requests.get", side_effect=requests.ConnectionError):
            app = self.run_app([1], key="test-key")
        self.assertEqual(self.shown(app), ["Batman (1989)", "Up (2009)"])

    def test_missing_file_explains_how_to_build_it(self):
        self.file.unlink()
        app = self.run_app()
        self.assertIn("python -m recommender.build", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
