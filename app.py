import streamlit as st
import re
import joblib

# -------- PAGE CONFIG --------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# -------- DARK THEME STYLE --------
st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: white;
}

.stTextArea textarea {
    background-color: #1E1E1E;
    color: white;
    border-radius: 10px;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 100%;
}

.stButton>button:hover {
    background-color: #45a049;
}
</style>
""", unsafe_allow_html=True)

# -------- LOAD MODEL --------
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -------- CLEAN TEXT --------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# -------- UI --------
st.markdown("""
<h1 style='text-align: center; color: #00ADB5;'>
📰 Fake News Detection System
</h1>
""", unsafe_allow_html=True)

st.markdown("### Detect whether a news article is **Real or Fake** using AI 🤖")
st.divider()

# -------- INPUT --------
user_input = st.text_area("✍️ Enter News Text", height=200)

col1, col2 = st.columns(2)

with col1:
    predict_btn = st.button("🔍 Predict")

with col2:
    clear_btn = st.button("🧹 Clear")

# -------- CLEAR --------
if clear_btn:
    st.rerun()

# -------- PREDICTION --------
if predict_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        with st.spinner("Analyzing... 🤖"):
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])

            result = model.predict(vector)[0]
            prob = model.predict_proba(vector)[0].max()

        st.divider()

        if result == "REAL":
            st.markdown("### 🟢 REAL NEWS")
            st.success("This news appears to be authentic ✅")
        else:
            st.markdown("### 🔴 FAKE NEWS")
            st.error("This news appears to be misleading 🚨")

        st.markdown(f"### 📊 Confidence: {prob*100:.2f}%")

# -------- FOOTER --------
st.divider()
st.markdown("Made with ❤️ using Machine Learning & Streamlit")
