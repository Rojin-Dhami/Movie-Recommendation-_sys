# AGENTS.md

Guide for AI coding agents working in this repository.

## Project

A hybrid movie recommender. Users pick 1 to 5 movies and get 5 recommendations.

| Model | Idea | Data |
|---|---|---|
| Content | Similar genres, cast, director, story and keywords | TMDB 5000 |
| Collaborative | Liked by the same people | MovieLens ratings |
| Hybrid | Blend both, trusting ratings more when a movie has many likes | Both |

The app does not compute anything heavy. It loads `data/recommendations.parquet`, which `recommender/build.py` creates.

## Structure

- `app.py`: Streamlit page. Keep model code out of it.
- `recommender/content.py`: loads the TMDB movies and builds content similarity.
- `recommender/ratings.py`: joins MovieLens ratings to TMDB movies.
- `recommender/collaborative.py`: item-based collaborative filtering.
- `recommender/hybrid.py`: blends both models and recommends from 1 to 5 picked movies.
- `recommender/build.py`: saves the hybrid table for the app, and builds the movie labels.
- `recommender/evaluate.py`: time-based split, Recall@10, NDCG@10 and coverage.
- `recommender/paths.py`: `DATA_DIR`. Use it instead of hardcoded paths.
- `notebooks/`: explanations and experiments. Reusable code belongs in `recommender/`.
- `tests/`: `unittest` tests.
- `data/`: TMDB CSVs, plus MovieLens folders that git ignores.

## Commands

Run from the repository root:

```
pip install -r requirements.txt
python -m recommender.build
streamlit run app.py
python -m unittest
python -m recommender.ratings
```

`build` and `ratings` need `data/ml-latest-small/`, from https://grouplens.org/datasets/movielens/latest/.

Posters need `TMDB_API_KEY` in `.streamlit/secrets.toml`. The app must keep working without it.

## Rules that are easy to break

- **Rebuild after model changes.** The app shows old results until `python -m recommender.build` runs again.
- **Join on IDs, never titles.** Some different movies share a title. TMDB `id` equals `movie_id`; MovieLens `movieId` is different and maps through `tmdbId` in `links.csv`.
- **Keep rows and matrices aligned.** Row `i` of the movies table must be row `i` of every similarity matrix. Call `reset_index(drop=True)` after dropping or filtering rows.
- **Do not tune on test data.** Choose settings on validation, then score once on test.
- **Always compare with the popularity baseline.** Report results for 5 picks and for 1 pick.
- **Plan for the 32M dataset.** Avoid loading all ratings at once or building a dense user x movie matrix.

## Working agreement

- The owner makes all commits and pushes. Do not stage, commit or push; suggest small commits with the exact commands instead.
- Explain changes in simple language. The owner is learning.
- Add focused tests when behaviour changes, and re-run any notebook whose results change.
- Never commit MovieLens data, API keys or other secrets.

## Known issues

- An old TMDB API key is still in the git history. Treat it as compromised and never reuse it.
- Popular movies are recommended often, because the small MovieLens dataset has the most evidence for them.
