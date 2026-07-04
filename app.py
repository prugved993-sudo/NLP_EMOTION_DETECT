import streamlit as st
import joblib
import re
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Emotion Detection App",
    page_icon="😊",
    layout="centered"
)

# ---------------- Load Model & Vectorizer ----------------
model = joblib.load("NLP_MODEL.pkl")
tfidf_vectorizer = joblib.load("TFIDF.pkl")

# ---------------- Stop Words ----------------
stop_words = ENGLISH_STOP_WORDS

# ---------------- Text Cleaning Function ----------------
def clean_text(txt):
    # Convert to lowercase
    txt = txt.lower()

    # Remove URLs
    txt = re.sub(r'https?://\S+|www\.\S+', '', txt)

    # Remove punctuation
    txt = txt.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    txt = ''.join(ch for ch in txt if not ch.isdigit())

    # Remove emojis / non-ASCII characters
    txt = ''.join(ch for ch in txt if ch.isascii())

    # Remove extra spaces
    txt = re.sub(r'\s+', ' ', txt).strip()

    # Remove stopwords
    words = txt.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# ---------------- Emotion Mapping ----------------
emotion_map = {
    0: "😢 Sadness",
    1: "😊 Joy",
    2: "❤️ Love",
    3: "😠 Anger",
    4: "😨 Fear",
    5: "😲 Surprise"
}

# ---------------- UI ----------------
st.title("😊 Emotion Detection using NLP")
st.write("Enter any sentence and click Predict.")

user_input = st.text_area(
    "Enter Text",
    placeholder="Example: I am feeling very happy today!"
)

if st.button("Predict Emotion"):

    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        # Clean input
        cleaned_text = clean_text(user_input)

        # Convert to TF-IDF
        vector = tfidf_vectorizer.transform([cleaned_text])

        # Predict
        prediction = model.predict(vector)[0]

        # Display result
        st.success(f"Predicted Emotion: {emotion_map.get(prediction, prediction)}")

        st.subheader("Processed Text")
        st.write(cleaned_text)
