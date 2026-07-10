# 📰 Fake News Detection System

A Machine Learning based Fake News Detection System that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) techniques.

The project uses **TF-IDF Vectorization** for feature extraction and **Logistic Regression** for classification. A simple and interactive **Streamlit** web application allows users to test news articles in real time.

---

## 📌 Project Overview

With the rapid growth of online news platforms, misinformation spreads quickly and influences public opinion.

This project aims to automatically classify news articles into:

- ✅ REAL News
- ❌ FAKE News

using Machine Learning.

---

## 🎯 Objectives

- Detect fake news automatically
- Convert text into numerical features using TF-IDF
- Train a Machine Learning classifier
- Predict REAL or FAKE news
- Deploy using Streamlit

---

## 🛠 Technologies Used

| Technology | Purpose |
|------------|----------|
| Python | Programming Language |
| Pandas | Data Processing |
| Scikit-Learn | Machine Learning |
| TF-IDF | Feature Extraction |
| Logistic Regression | Classification |
| Joblib | Model Serialization |
| Streamlit | Web Application |

---

## 📂 Dataset

The project uses two datasets.

- Fake.csv
- True.csv

Each dataset contains:

- News Title
- News Text
- Label

The datasets are merged before preprocessing.

---

## ⚙️ Machine Learning Workflow

```text
Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Text Preprocessing
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Logistic Regression Model
      │
      ▼
Model Saved (.pkl)
      │
      ▼
Streamlit Application
      │
      ▼
Prediction
```

---

## 📁 Project Structure

```text
fake-news-detector/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
├── screenshots/
└── dataset/
```

---

## ✨ Features

- Real-time Fake News Prediction
- Interactive Streamlit Interface
- TF-IDF Text Vectorization
- Logistic Regression Classifier
- Confidence Score Display
- Lightweight and Fast

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
```

Move into the project

```bash
cd fake-news-detector
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 💻 Usage

1. Open the Streamlit application.
2. Enter the news article text.
3. Click **Predict**.
4. View whether the article is **REAL** or **FAKE**.
5. Check the confidence score.

---

## 📸 Screenshots

### Home Page

(Add Screenshot Here)

---

### Prediction Result

(Add Screenshot Here)

---

## 📊 Model Information

| Algorithm | Logistic Regression |
|------------|---------------------|
| Vectorizer | TF-IDF |
| Language | Python |
| Framework | Streamlit |

---

## ⚠️ Limitations

- Depends on dataset quality.
- Binary classification only.
- May struggle with sarcasm or very short news articles.
- Does not verify information from external sources.

---

## 🚀 Future Enhancements

- BERT Model
- LSTM Model
- Multilingual Support
- Better UI
- Explainable AI
- News Source Verification
- API Integration

---

## 👨‍💻 Author

**Roy Alexander**

MBA (Operations Management)

Computer Science Engineer

Machine Learning & Data Analytics Enthusiast

GitHub: https://github.com/RoyAI175

---

## 📄 License

This project is licensed under the MIT License.
