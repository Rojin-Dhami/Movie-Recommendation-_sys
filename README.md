🎬 Movie Recommendation System

A smart and interactive Content-Based Movie Recommender that suggests movies similar to your favorites using the TMDB dataset — deployed with Streamlit for a seamless user experience.

🧠 Overview

This project is a Content-Based Recommendation System that recommends movies based on their similarity in content, such as genre, cast, crew, and keywords. It leverages Natural Language Processing (NLP) and cosine similarity to identify how closely related two movies are.

🚀 Features

✅ Suggests top 5 similar movies instantly

✅ Combines CountVectorizer + TF-IDF Vectorizer for hybrid text representation

✅ Interactive Streamlit interface

✅ Uses cosine similarity and bag-of-words model

✅ Built using TMDB 5000 movies dataset

✅ Simple, fast, and easily deployable

🧰 Tech Stack

| Category    | Tools/Frameworks                                             |
| ----------- | ------------------------------------------------------------ |
| Programming | Python 🐍                                                    |
| Libraries   | Pandas, NumPy, Scikit-learn, NLTK, Requests, Streamlit       |
| Techniques  | Count Vectorization, TF-IDF Vectorization, Cosine Similarity |
| Dataset     | TMDB 5000 Movies                                             |
| Deployment  | Streamlit Cloud / Localhost                                  |

⚙️ Installation
# Clone this repository
git clone https://github.com/Rojin-Dhami/Movie-Recommendation-_sys.git
cd Movie-Recommendation-System

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py


Then open your browser and go to:
👉 [http://localhost:8501/](http://192.168.101.7:8501)

🎯 How It Works

Loads and cleans the TMDB 5000 dataset

Combines metadata (overview, cast, crew, genres, keywords)

Converts textual data into numerical vectors using both TF-IDF Vectorizer and CountVectorizer

Computes cosine similarity between movie vectors

Displays the top recommended movies similar to the selected one

🖼️ Demo Preview


Example:

<img width="1865" height="857" alt="image" src="https://github.com/user-attachments/assets/a5be2c3b-e8f7-4a3c-9740-70ae11196821" />


📊 Dataset Source

TMDB 5000 Movies Dataset (Kaggle)

📈 Future Enhancements

🔹 Add hybrid recommendation using collaborative filtering

🔹 Include user ratings and preferences

🔹 Deploy publicly via Streamlit Cloud or Hugging Face Spaces

🤝 Contributing

Pull requests are welcome!

For major changes, please open an issue first to discuss what you’d like to improve.

🧑‍💻 Author

Rojin Dhami

💼 Aspiring Data Scientist & ML Engineer

🌐 Turning data into insights and AI-powered solutions
