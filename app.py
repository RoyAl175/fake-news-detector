import pandas as pd
import re
import streamlit as st
import joblib


st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: white;
}

.stTextArea textarea {
    background-color: #1E1E1E;
    color: white;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# -------- PAGE CONFIG --------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# -------- LOAD DATA --------
@st.cache_data
def load_data():
    fake_df = pd.read_csv("Fake.csv")
    true_df = pd.read_csv("True.csv")

    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"

    fake_df = fake_df[["text", "label"]]
    true_df = true_df[["text", "label"]]

    df = pd.concat([fake_df, true_df])
    df = df.sample(frac=1)

    return df

df = load_data()

# -------- CLEAN TEXT --------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# -------- LOAD MODEL --------
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -------- UI --------
st.title("📰 Fake News Detector")
st.markdown("### Detect whether a news article is **Real or Fake** using AI 🤖")

st.divider()

user_input = st.text_area("✍️ Enter News Text", height=200)

col1, col2 = st.columns([1,1])

with col1:
    predict_btn = st.button("🔍 Predict")

with col2:
    clear_btn = st.button("🧹 Clear")

if clear_btn:
    st.rerun()

if predict_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        with st.spinner("Analyzing... 🤖"):
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])

            result = model.predict(vector)[0]
            prob = model.predict_proba(vector).max()

        st.divider()

        if result == "REAL":
            st.success("✅ This news is REAL")
        else:
            st.error("🚨 This news is FAKE")

        st.info(f"📊 Confidence: {prob*100:.2f}%")

st.divider()
st.markdown("Made with ❤️ using Machine Learning & Streamlit")