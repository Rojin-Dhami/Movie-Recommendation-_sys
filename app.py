import pandas as pd
import requests
import streamlit as st

from recommender import build
from recommender.hybrid import MAX_PICKS, recommend

# --------------------------
# 🎬 Streamlit Configuration
# --------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    body {
        background-color: #0e1117;
        color: white;
    }
    .title {
        text-align: center;
        font-size: 2.5em;
        color: #1DB954;
        font-weight: bold;
    }
    .stButton>button {
        background-color: #1DB954;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5em 1.2em;
    }
    .stButton>button:hover {
        background-color: #17a34a;
        color: white;
    }
    .no-poster {
        aspect-ratio: 2 / 3;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid #444;
        border-radius: 8px;
        color: #888;
        margin-bottom: 1em;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)

# --------------------------
# Load Data
# --------------------------
@st.cache_data
def load_movie_titles():
    return build.load_titles()

@st.cache_data
def load_recommendations(modified_time):
    # A rebuilt file has a new modified time, which refreshes the cache
    return pd.read_parquet(build.RECOMMENDATIONS_FILE)

if not build.RECOMMENDATIONS_FILE.exists():
    st.error("No recommendations found. Run `python -m recommender.build` first, then reload this page.")
    st.stop()

titles = load_movie_titles()
neighbours = load_recommendations(build.RECOMMENDATIONS_FILE.stat().st_mtime)

# --------------------------
# Movie Posters
# --------------------------
def get_api_key():
    try:
        return st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:
        return None

@st.cache_data(ttl="1d", show_spinner=False)
def request_poster(movie_id, _api_key):
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}", params={"api_key": _api_key}, timeout=5
    )
    response.raise_for_status()
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w500{path}" if path else None

def fetch_poster(movie_id):
    """Return a poster URL, or None if there is no key, no poster or no connection."""
    api_key = get_api_key()
    if not api_key:
        return None
    try:
        return request_poster(movie_id, api_key)
    except requests.RequestException:
        return None

# --------------------------
# Streamlit UI Layout
# --------------------------
picked = st.multiselect(
    f"🎥 Pick up to {MAX_PICKS} movies you like:",
    options=titles.index.tolist(),
    format_func=lambda movie_id: titles[movie_id],
    max_selections=MAX_PICKS,
    placeholder="Type a movie name",
)
st.caption("More picks give better recommendations.")

if st.button("🔍 Recommend", disabled=not picked):
    results = recommend(neighbours, picked)["neighbour_id"].tolist()
    st.markdown("### ✅ Top 5 Recommended Movies:")
    for col, movie_id in zip(st.columns(5, gap="medium"), results):
        with col:
            poster = fetch_poster(movie_id)
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown('<div class="no-poster">No poster</div>', unsafe_allow_html=True)
            st.markdown(f"**{titles[movie_id]}**")
