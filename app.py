from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from recommender import build
from recommender.hybrid import MAX_PICKS, main_reasons, recommend
from recommender.posters import fetch_posters

RESULTS = 10
STARTERS = {
    "Family favourites": [862, 12, 14160],  # Toy Story, Finding Nemo, Up
    "Mind-bending sci-fi": [27205, 603, 157336],  # Inception, The Matrix, Interstellar
    "Love stories": [11036, 4348, 508],  # The Notebook, Pride & Prejudice, Love Actually
    "Scary night in": [694, 348, 539],  # The Shining, Alien, Psycho
}

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# --------------------------
# Load Data
# --------------------------
@st.cache_data
def load_movies():
    return build.load_movie_details()

@st.cache_data
def load_recommendations(modified_time):
    # A rebuilt file has a new modified time, which refreshes the cache
    return pd.read_parquet(build.RECOMMENDATIONS_FILE)

def get_api_key():
    try:
        return st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:
        return None

# --------------------------
# HTML Pieces
# --------------------------
def poster_html(movie, url):
    if url:
        return f'<div class="poster"><img src="{escape(url)}" alt="Poster of {escape(movie.title)}"></div>'
    return f'<div class="poster"><div class="blank">{escape(movie.title)}</div></div>'

def movie_html(movie, url, reason):
    rating = f"★ {movie.rating:.1f}" if pd.notna(movie.rating) else ""
    facts = " · ".join(filter(None, [movie.year, rating, ", ".join(movie.genres[:2])]))
    why = f'<p class="why">Suggested by <b>{escape(reason)}</b></p>' if reason else ""
    return (
        f'<article class="movie">{poster_html(movie, url)}'
        f'<h3>{escape(movie.title)}</h3><p class="facts">{escape(facts)}</p>{why}'
        f'<details><summary>Story</summary><p>{escape(movie.overview)}</p></details></article>'
    )

# --------------------------
# Page Sections
# --------------------------
def show_starters(movies, api_key):
    st.html('<h2 class="section-title">Not sure where to start?</h2>')
    posters = fetch_posters([i for ids in STARTERS.values() for i in ids], api_key)
    for column, (name, ids) in zip(st.columns(len(STARTERS), gap="medium"), STARTERS.items()):
        with column:
            strip = "".join(poster_html(movies.loc[i], posters.get(i)) for i in ids)
            st.html(f'<div class="strip">{strip}</div>')
            st.button(
                name, use_container_width=True, on_click=st.session_state.update, args=({"picks": ids},)
            )

def show_recommendations(movies, neighbours, picked, api_key):
    results = recommend(neighbours, picked, n=RESULTS)["neighbour_id"].tolist()
    # With one pick, every reason would be the same
    reasons = main_reasons(neighbours, picked, results) if len(picked) > 1 else {}
    with st.spinner("Finding movies..."):
        posters = fetch_posters(results, api_key)
    cards = "".join(
        movie_html(movies.loc[i], posters.get(i), movies.title.get(reasons.get(i))) for i in results
    )
    st.html(f'<h2 class="section-title">Watch next</h2><div class="movies">{cards}</div>')
    if len(picked) < 3:
        st.caption("Add another movie you like for better suggestions.")

# --------------------------
# Page
# --------------------------
st.html(
    '<div class="masthead"><h1>Movie Recommendation System</h1>'
    f"<p>Pick up to {MAX_PICKS} movies you like and get {RESULTS} to watch next.</p></div>"
)

if not build.RECOMMENDATIONS_FILE.exists():
    st.error("No recommendations found. Run `python -m recommender.build` first, then reload this page.")
    st.stop()

movies = load_movies()
neighbours = load_recommendations(build.RECOMMENDATIONS_FILE.stat().st_mtime)
api_key = get_api_key()

picked = st.multiselect(
    "Movies you like",
    options=movies.index.tolist(),
    format_func=movies["label"].get,
    max_selections=MAX_PICKS,
    placeholder="Type a movie name",
    key="picks",
)
if picked:
    show_recommendations(movies, neighbours, picked, api_key)
else:
    show_starters(movies, api_key)

st.html(
    '<div class="credits">This product uses the TMDB API but is not endorsed or certified by TMDB. '
    "Ratings data from MovieLens.</div>"
)
