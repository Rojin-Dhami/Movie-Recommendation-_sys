"""Content-based model: movies with similar genres, people, story and keywords."""
import ast

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from recommender.paths import DATA_DIR


def load_movies():
    """Return movie_id, title and the two text tags for each movie."""
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")
    movies = movies.merge(credits.drop(columns="title"), left_on="id", right_on="movie_id")
    movies = movies[['genres', 'movie_id', 'cast', 'overview', 'title', 'keywords', 'crew']]
    movies.dropna(inplace=True)
    # Row labels must match positions in the similarity matrix
    movies.reset_index(drop=True, inplace=True)

    def convert(obj):
        return [i['name'] for i in ast.literal_eval(obj)]

    def convert1(obj):
        return [i['name'] for i in ast.literal_eval(obj)[:3]]

    def fetch_director(obj):
        for i in ast.literal_eval(obj):
            if i['job'] == 'Director':
                return [i['name']]
        return []

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert1)
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())
    movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['tag1'] = movies.genres + movies.cast + movies.crew
    movies['tag2'] = movies.overview + movies.keywords
    movies = movies[['movie_id', 'title', 'tag1', 'tag2']]
    movies['tag1'] = movies['tag1'].apply(lambda x: " ".join(x))
    movies['tag2'] = movies['tag2'].apply(lambda x: " ".join(x))
    movies['tag1'] = movies['tag1'].apply(lambda x: x.lower())
    movies['tag2'] = movies['tag2'].apply(lambda x: x.lower())

    ps = PorterStemmer()
    def stem(text):
        return " ".join([ps.stem(i) for i in text.split()])

    movies['tag1'] = movies['tag1'].apply(stem)
    movies['tag2'] = movies['tag2'].apply(stem)

    return movies


def content_similarity(movies):
    """Return a movie x movie similarity matrix, in the same order as `movies`."""
    cv = CountVectorizer(max_features=5000, stop_words='english')
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

    vector1 = normalize(cv.fit_transform(movies['tag1']))
    vector2 = normalize(tfidf.fit_transform(movies['tag2']))
    vectors = hstack([vector1, vector2])
    return cosine_similarity(vectors)


def content_neighbours(similarity, movie_ids, top_k=50):
    """Return each movie's most similar movies as movie_id, neighbour_id, score."""
    movie_ids = np.asarray(movie_ids)
    scores = np.array(similarity, dtype="float32")
    np.fill_diagonal(scores, 0)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    table = pd.DataFrame({
        "movie_id": np.repeat(movie_ids, top.shape[1]),
        "neighbour_id": movie_ids[top].ravel(),
        "score": np.take_along_axis(scores, top, axis=1).ravel(),
    })
    return table[table["score"] > 0].reset_index(drop=True)
