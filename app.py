import streamlit as st
import requests

from recommender.content import content_similarity, load_movies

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
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)

# --------------------------
# 📦 Load and Preprocess Data
# --------------------------
@st.cache_data
def load_data():
    return load_movies()

movies = load_data()

# --------------------------
# 🧠 Feature Engineering
# --------------------------
similarity = content_similarity(movies)

# --------------------------
# 🖼️ Fetch Movie Poster
# --------------------------
TMDB_API_KEY = "b783d96acb639eaf1e1d8ef2aad208af"

def fetch_poster(title):
    """Fetch movie poster from TMDB API"""
    try:
        query = title.replace(" ", "%20")
        url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={query}"
        response = requests.get(url)
        data = response.json()
        poster_path = data['results'][0]['poster_path']
        full_path = "https://image.tmdb.org/t/p/w500/" + poster_path
        return full_path
    except:
        return "https://via.placeholder.com/300x450?text=No+Poster"

# --------------------------
# 🎯 Recommendation Function
# --------------------------
def recommend(movie):
    if movie not in movies['title'].values:
        return [], []
    index = movies[movies['title'] == movie].index[0]
    distances = similarity[index]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    titles = [movies.iloc[i[0]].title for i in movie_list]
    posters = [fetch_poster(title) for title in titles]
    return titles, posters

# --------------------------
# 🧩 Streamlit UI Layout
# --------------------------
movie_list = movies['title'].values
selected_movie = st.selectbox("🎥 Select a movie to get recommendations:", movie_list)

if st.button("🔍 Recommend"):
    names, posters = recommend(selected_movie)
    if names:
        st.markdown("### ✅ Top 5 Recommended Movies:")
        cols = st.columns(5, gap="medium")
        for idx, col in enumerate(cols):
            with col:
                st.image(posters[idx], use_container_width=True)
                st.markdown(f"**{names[idx]}**", unsafe_allow_html=True)
    else:
        st.warning("Movie not found in the dataset.")
