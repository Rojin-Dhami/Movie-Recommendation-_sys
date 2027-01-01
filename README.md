🎬 Movie Recommendation System

A smart and interactive hybrid movie recommender that suggests movies based on up to 5 of your favorites, using TMDB and MovieLens data — deployed with Streamlit for a seamless user experience.

🧠 Overview

This project blends two models. The content model finds movies with similar genres, cast, director, story and keywords. The collaborative model finds movies liked by the same people. The more people liked a movie, the more the blend trusts the collaborative model.

🚀 Features

✅ Pick up to 5 movies and get 10 recommendations instantly

✅ Blends content-based and collaborative filtering, so every movie gets suggestions

✅ Filter your recommendations by genre

✅ Browse the best movies in 18 genres

✅ Interactive Streamlit interface

✅ Tested on hidden ratings against a popularity baseline

✅ Built using the TMDB 5000 and MovieLens datasets

✅ Simple, fast, and easily deployable

🧰 Tech Stack

| Category    | Tools/Frameworks                                             |
| ----------- | ------------------------------------------------------------ |
| Programming | Python 🐍                                                    |
| Libraries   | Pandas, NumPy, Scikit-learn, NLTK, Requests, Streamlit       |
| Techniques  | Count and TF-IDF Vectorization, Collaborative Filtering      |
| Dataset     | TMDB 5000 Movies, MovieLens                                  |
| Deployment  | Streamlit Cloud / Localhost                                  |

⚙️ Installation
# Clone this repository
git clone https://github.com/Rojin-Dhami/Movie-Recommendation-_sys.git
cd Movie-Recommendation-_sys

# Create and activate a virtual environment (Python 3.13)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac or Linux

# Install dependencies
pip install -r requirements.txt

# Download ml-32m.zip (239 MB) from https://grouplens.org/datasets/movielens/32m/
# and unzip it in the data folder, then build the recommendations (once)
python -m recommender.build

# Or use the smaller, less accurate ml-latest-small.zip (1 MB)
# from https://grouplens.org/datasets/movielens/latest/
python -m recommender.build ml-latest-small

# Run the Streamlit app
streamlit run app.py


Then open your browser and go to:
👉 [http://localhost:8501/](http://192.168.101.7:8501)

🖼️ Movie Posters (optional)

Posters need a free TMDB API key. Create the file `.streamlit/secrets.toml` with this line. Git ignores this file, so your key stays private:

```
TMDB_API_KEY = "your key"
```

📁 Project Structure

```
app.py          Streamlit app
assets/         Page styling
recommender/    Models, rating data and evaluation code
notebooks/      Step-by-step experiments and explanations
tests/          Automated tests
data/           TMDB files (MovieLens goes here too, but is not in git)
```

🎯 How It Works

Content model: turns each movie's details into numbers with CountVectorizer and TF-IDF, then compares movies with cosine similarity

Collaborative model: compares movies by how many people liked both

Hybrid: blends the two scores, then adds them up across your picked movies

`python -m recommender.build` does the heavy work once and saves the result, so the app stays fast

📓 Learn More

`notebooks/collaborative_filtering.ipynb` explains collaborative filtering step by step

`notebooks/evaluation.ipynb` compares the models on hidden ratings

`notebooks/hybrid.ipynb` shows how the two models are blended

`notebooks/large_dataset.ipynb` shows what changed with 32 million ratings

Run `python -m recommender.ratings` to see how many movies have ratings, and `python -m unittest` to run the tests

🖼️ Demo Preview

Pick a few movies you like and get recommendations, with a genre filter:

<img alt="Ten recommendations for Inception, The Matrix and Interstellar" src="assets/demo-recommendations.jpg" />

Start from a ready-made set, or browse the best movies in each genre:

<img alt="Start page with starter sets and genres" src="assets/demo-home.jpg" />


📊 Dataset Source

TMDB 5000 Movies Dataset (Kaggle)

[MovieLens](https://grouplens.org/datasets/movielens/) ratings: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

📈 Future Enhancements

🔹 Deploy publicly via Streamlit Cloud or Hugging Face Spaces

🤝 Contributing

Pull requests are welcome!

For major changes, please open an issue first to discuss what you’d like to improve.

🧑‍💻 Author

Rojin Dhami

💼 Aspiring Data Scientist & ML Engineer

🌐 Turning data into insights and AI-powered solutions
