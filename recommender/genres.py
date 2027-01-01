"""Browse movies by genre."""

MIN_MOVIES = 50
# A movie's rating counts fully only when it has many more votes than this
TYPICAL_VOTES = 500


def list_genres(movies, min_movies=MIN_MOVIES):
    """Return the genres with enough movies to browse, in alphabetical order."""
    counts = movies["genres"].explode().value_counts()
    return sorted(counts[counts >= min_movies].index)


def genres_among(movies, movie_ids, min_movies=MIN_MOVIES):
    """Return the browsable genres that at least one of the given movies has."""
    present = set(movies.loc[movie_ids, "genres"].explode().dropna())
    return [genre for genre in list_genres(movies, min_movies) if genre in present]


def keep_genre(movies, movie_ids, genre):
    """Return the given movie_ids that have the genre, in the same order."""
    return [movie_id for movie_id in movie_ids if genre in movies.at[movie_id, "genres"]]


def top_in_genre(movies, genre, n=10):
    """Return the movie_id of the n best rated movies in a genre.

    Ratings with few votes are pulled towards the average, so a movie with
    three perfect votes does not beat a widely loved one.
    """
    average = movies["rating"].mean()
    in_genre = movies[movies["genres"].map(lambda genres: genre in genres)]
    votes = in_genre["votes"]
    score = (
        votes * in_genre["rating"].fillna(average) + TYPICAL_VOTES * average
    ) / (votes + TYPICAL_VOTES)
    return score.sort_values(ascending=False, kind="stable").head(n).index.tolist()
