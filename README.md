
# 🎬 CinePredict — AI Movie Audience Rating Predictor

<div align="center">

![CinePredict Banner](assets/cinepredict-banner.png)

### 🍿 Predict the Audience. Discover the Movie Experience.

**An AI-powered movie audience rating prediction system built using Python, Machine Learning, and Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange?style=for-the-badge)](https://scikit-learn.org/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Random_Forest-F7931E?style=for-the-badge&logo=scikitlearn)](https://scikit-learn.org/)

</div>

---

## 🚀 About The Project

**CinePredict** is an interactive machine learning application designed to predict the likely audience suitability of a movie based on its characteristics.

Using Netflix movie catalogue data and a trained **Random Forest Classifier**, CinePredict analyzes movie attributes such as:

- 🎭 Movie Genres
- 🌍 Country of Origin
- 📅 Release Year
- ⏱️ Movie Runtime

The application predicts the most likely audience category and displays confidence probabilities for all three categories.

Whether you're exploring a family movie night or analyzing movie content, CinePredict makes audience classification smarter and more interactive.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🤖 AI Prediction | Random Forest machine learning classification |
| 🎬 Netflix Dataset | Movie information from Netflix catalogue data |
| 🎭 Genre Selection | Select up to four movie genres |
| 🌍 Country Selection | Analyze movies by country of origin |
| 📅 Release Year | Customize the movie release year |
| ⏱️ Runtime Analysis | Select movie duration |
| 📊 Prediction Probabilities | View confidence scores for each audience group |
| 🍿 Movie Recommendations | Discover similar movies from the dataset |
| 🖼️ Movie Posters | Dynamic poster retrieval using external sources |
| 🎨 Modern Interface | Cinematic dark theme with Netflix-inspired styling |

## 🎯 Prediction Categories

### 🟢 Family
Suitable for children and general family audiences.

**Ratings:** G, PG, TV-G, TV-Y, TV-Y7, TV-PG

### 🟡 Teen
Suitable for teenage audiences.

**Ratings:** PG-13, TV-14

### 🔴 Mature
Intended for mature audiences.

**Ratings:** R, TV-MA, NC-17

## 🧠 Machine Learning Workflow

The project uses a supervised machine learning pipeline.

1. Load the Netflix titles dataset.
2. Filter movie records with valid rating, duration, and genre information.
3. Convert movie ratings into three audience categories.
4. Extract runtime, release year, genres, and country information.
5. Apply feature encoding to categorical variables.
6. Split the dataset into training and testing sets.
7. Train a Random Forest Classifier.
8. Generate audience predictions and probability scores.
9. Recommend similar movies based on the prediction.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of Estimators | 300 |
| Test Size | 20% |
| Random State | 42 |
| Minimum Samples per Leaf | 2 |
| Class Weight | Balanced |
| Prediction Method | Probability-based classification |

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Web Application:** Streamlit
- **Model Persistence:** Joblib
- **UI Design:** Custom HTML and CSS
- **Movie Poster Sources:** IMDb, iTunes, Wikipedia
- **Optional API Integration:** TMDB

## 📂 Project Structure

```text
CinePredict/
│
├── assets/
│   └── cinepredict-banner.png
│
├── netflix_predictor_app.py
├── netflix_predictor_app(1).ipynb
├── netflix_titles.csv
├── README.md
├── requirements.txt
│
└── netflix_model.pkl
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/CinePredict.git
```

### 2. Navigate to the Project

```bash
cd CinePredict
```

### 3. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib certifi truststore
```

### 4. Run the Application

```bash
streamlit run netflix_predictor_app.py
```

### 5. Open in Your Browser

```text
http://localhost:8501
```

## 📊 Dataset Information

The project uses a Netflix titles dataset containing:

- 7,787 total titles
- 5,377 movies
- 2,410 TV shows
- 12 dataset columns

The model filters eligible movie records with supported ratings, runtime, and genre information before training.

**Dataset fields include:**

`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, and `description`.

## 🔮 Future Improvements

- [ ] Deploy the application online.
- [ ] Add advanced movie recommendation algorithms.
- [ ] Integrate more movie metadata APIs.
- [ ] Add interactive analytics and visual dashboards.
- [ ] Improve model evaluation with additional metrics.
- [ ] Add user accounts and personalized movie preferences.
- [ ] Explore deep learning approaches for movie classification.

## ⚠️ Disclaimer

CinePredict provides statistical audience-category predictions based on historical Netflix catalogue data. Predictions are not official movie ratings or guaranteed content classifications.

## 👨‍💻 Author

**Developed with ❤️ and Machine Learning.**

If you find this project interesting, consider giving the repository a ⭐!

---

<div align="center">

### 🎬 CINEPREDICT

**Smarter Choices. Better Entertainment.**

*Turning movie data into intelligent predictions.*

⭐ Don't forget to star the repository!

</div>
