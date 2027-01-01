# AGENTS.md

Guide for AI coding agents working in this repository.

## Project

A hybrid movie recommender. Users pick 1 to 5 movies and get 10 recommendations.

| Model | Idea | Data |
|---|---|---|
| Content | Similar genres, cast, director, story and keywords | TMDB 5000 |
| Collaborative | Liked by the same people | MovieLens ratings |
| Hybrid | Blend both, trusting ratings more when a movie has many likes | Both |

The app does not compute anything heavy. It loads `data/recommendations.parquet`, which `recommender/build.py` creates.

## Structure

- `app.py`: Streamlit page. Keep model code out of it, and `escape()` any movie text put into HTML.
- `assets/style.css`: page styling. Base colours are in `.streamlit/config.toml`.
- `recommender/content.py`: loads the TMDB movies and builds content similarity.
- `recommender/ratings.py`: joins MovieLens ratings to TMDB movies.
- `recommender/collaborative.py`: item-based collaborative filtering.
- `recommender/hybrid.py`: blends both models and recommends from 1 to 5 picked movies.
- `recommender/build.py`: saves the hybrid table for the app, and loads the movie details it shows.
- `recommender/genres.py`: genre list, the best rated movies in each genre, and the genre filter for recommendations.
- `recommender/posters.py`: fetches posters from TMDB by movie ID.
- `recommender/evaluate.py`: time-based split, Recall@10, NDCG@10 and coverage.
- `recommender/paths.py`: `DATA_DIR`. Use it instead of hardcoded paths.
- `notebooks/`: explanations and experiments. Reusable code belongs in `recommender/`.
- `tests/`: `unittest` tests.
- `data/`: TMDB CSVs, plus MovieLens folders that git ignores: `ml-latest-small/` (100K ratings, for quick tests) and `ml-32m/` (32M ratings).

## Commands

Run from the repository root, with the virtual environment active (`.venv\Scripts\activate` on Windows). Create it once with `python -m venv .venv`, using Python 3.13.

```
pip install -r requirements.txt
python -m recommender.build
streamlit run app.py
python -m unittest
python -m recommender.ratings
```

`build` uses `data/ml-32m/` (https://grouplens.org/datasets/movielens/32m/) and takes about 90 seconds. `ratings` uses `data/ml-latest-small/` (https://grouplens.org/datasets/movielens/latest/). Both accept the other folder name as an argument.

Posters need `TMDB_API_KEY` in `.streamlit/secrets.toml`. The app must keep working without it. Git ignores everything in `.streamlit/` except `config.toml`.

## Rules that are easy to break

- **Rebuild after model changes.** The app shows old results until `python -m recommender.build` runs again.
- **Join on IDs, never titles.** Some different movies share a title. TMDB `id` equals `movie_id`; MovieLens `movieId` is different and maps through `tmdbId` in `links.csv`.
- **Keep rows and matrices aligned.** Row `i` of the movies table must be row `i` of every similarity matrix. Call `reset_index(drop=True)` after dropping or filtering rows.
- **Do not tune on test data.** Choose settings on validation, then score once on test.
- **Always compare with the popularity baseline.** Report results for 5 picks and for 1 pick.
- **Settings depend on the dataset.** `MIN_COMMON` in `recommender/build.py` is 5 for the small dataset and 50 for the large one. Check lesser-known movies too, because overall scores hide problems there.
- **Plan for the 32M dataset.** Avoid loading all ratings at once or building a dense user x movie matrix.

## Working agreement

- The owner makes all commits and pushes. Do not stage, commit or push; suggest small commits with the exact commands instead.
- Explain changes in simple language. The owner is learning.
- Add focused tests when behaviour changes, and re-run any notebook whose results change.
- `requirements.txt` lists only packages this project uses, with exact versions. Update it when an import is added or removed.
- Never commit MovieLens data, API keys or other secrets.

## Known issues

- An old TMDB API key is still in the git history. Treat it as compromised and never reuse it.
- Very popular movies still appear often. Stronger popularity penalties were tested on validation data and lowered accuracy.
