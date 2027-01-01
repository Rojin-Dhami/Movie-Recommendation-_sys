import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup

from recommender.paths import DATA_DIR
from recommender.posters import request_poster

APP = str(DATA_DIR.parent / "app.py")
NEIGHBOURS = pd.DataFrame(
    [(268, 2661, 0.9), (268, 862, 0.5), (2661, 268, 0.9), (2661, 578, 0.7)],
    columns=["movie_id", "neighbour_id", "score"],
)
BATMAN_1989, BATMAN_1966, TOY_STORY, JAWS = 268, 2661, 862, 578


def selected_pill(group):
    """Streamlit 1.46's test tool expects a list, but single-choice pills hold one value or None."""
    labels = [option.content for option in group.options]
    return [] if group.value is None else [labels.index(group.value)]


class AppTestCase(unittest.TestCase):
    def setUp(self):
        pills_patch = patch.object(ButtonGroup, "indices", property(selected_pill))
        pills_patch.start()
        self.addCleanup(pills_patch.stop)
        st.cache_data.clear()
        request_poster.cache_clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "recommendations.parquet"
        NEIGHBOURS.to_parquet(self.file)
        file_patch = patch("recommender.build.RECOMMENDATIONS_FILE", self.file)
        file_patch.start()
        self.addCleanup(file_patch.stop)

    def run_app(self, picks=(), key=""):
        app = AppTest.from_file(APP)
        app.secrets["TMDB_API_KEY"] = key
        app.run()
        if picks:
            app.multiselect[0].set_value(list(picks)).run()
        self.assertFalse(app.exception)
        return app

    def html(self, app):
        return "".join(element.proto.body for element in app.get("html"))

    def test_movies_sharing_a_title_are_separate_picks(self):
        page = self.html(self.run_app([BATMAN_1989]))
        self.assertIn("<h3>Batman</h3><p class=\"facts\">1966", page)
        page = self.html(self.run_app([BATMAN_1989, BATMAN_1966]))
        self.assertNotIn("<h3>Batman</h3>", page)
        self.assertIn("<h3>Jaws</h3>", page)

    def test_poster_is_requested_by_movie_id(self):
        response = Mock(json=Mock(return_value={"poster_path": "/p.jpg"}))
        with patch("requests.get", return_value=response) as get:
            app = self.run_app()
            get.reset_mock()
            app.secrets["TMDB_API_KEY"] = "test-key"
            app.multiselect[0].set_value([BATMAN_1989]).run()
        self.assertEqual({call.args[0] for call in get.call_args_list}, {
            f"https://api.themoviedb.org/3/movie/{BATMAN_1966}",
            f"https://api.themoviedb.org/3/movie/{TOY_STORY}",
        })
        self.assertIn("/p.jpg", self.html(app))

    def test_recommendations_still_show_when_posters_fail(self):
        with patch("requests.get", side_effect=requests.ConnectionError):
            app = self.run_app([BATMAN_1989], key="test-key")
        self.assertIn("<h3>Toy Story</h3>", self.html(app))

    def test_starter_button_fills_the_picks(self):
        app = self.run_app()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect[0].value, [862, 12, 14160])
        self.assertEqual(len(app.button), 0)

    def test_filter_narrows_suggestions_and_resets_when_unavailable(self):
        app = self.run_app([BATMAN_1989])
        app.session_state["only"] = "Animation"
        app.run()
        page = self.html(app)
        self.assertIn("<h3>Toy Story</h3>", page)
        self.assertNotIn("<h3>Batman</h3>", page)
        # Neither suggestion for the 1966 Batman is an animation
        app.multiselect[0].set_value([BATMAN_1966]).run()
        self.assertFalse(app.exception)
        self.assertIn("<h3>Jaws</h3>", self.html(app))

    def test_genre_shows_matching_movies_and_more_on_request(self):
        app = self.run_app()
        app.session_state["genre"] = "Western"
        app.run()
        self.assertEqual(self.html(app).count('class="movie"'), 10)
        app.button[-1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.html(app).count('class="movie"'), 20)

    def test_missing_file_explains_how_to_build_it(self):
        self.file.unlink()
        app = self.run_app()
        self.assertIn("python -m recommender.build", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
