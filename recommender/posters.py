"""Movie posters from the TMDB API."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests


@lru_cache(maxsize=5000)
def request_poster(movie_id, api_key):
    """Return a poster URL, or None if the movie has none. Failed requests are not cached."""
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}", params={"api_key": api_key}, timeout=5
    )
    response.raise_for_status()
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w342{path}" if path else None


def fetch_posters(movie_ids, api_key):
    """Return {movie_id: poster URL}, leaving out movies whose poster is unavailable."""
    if not api_key:
        return {}

    def fetch(movie_id):
        try:
            return request_poster(movie_id, api_key)
        except requests.RequestException:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        posters = dict(zip(movie_ids, pool.map(fetch, movie_ids)))
    return {movie_id: url for movie_id, url in posters.items() if url}
