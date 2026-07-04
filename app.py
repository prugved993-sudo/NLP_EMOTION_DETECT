
import streamlit as st
import joblib
import re
import string
from nltk.corpus import stopwords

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
stop_words = set(stopwords.words("english"))

# ---------------- Text Cleaning Functions ----------------
def clean_text(txt):
    # Lowercase
    txt = txt.lower()

    # Remove URLs
    txt = re.sub(r'https?://\S+|www\.\S+', '', txt)

    # Remove punctuation
    txt = txt.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    txt = ''.join(ch for ch in txt if not ch.isdigit())

    # Remove emojis / non-ASCII characters
    txt = ''.join(ch for ch in txt if ch.isascii())

    # Remove stopwords
    words = txt.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# ---------------- Emotion Mapping ----------------
# CHANGE THIS DICTIONARY TO MATCH YOUR DATASET
emotion_map = {
    0: "😢 Sadness",
    1: "😊 Joy",
    2: "❤️ Love",
    3: "😠 Anger",
    4: "😨 Fear",
    5: "😲 Surprise"
}

# ---------------- Title ----------------
st.title("😊 Emotion Detection using NLP")
st.write("Enter any sentence and the model will predict the emotion.")

# ---------------- Input ----------------
user_input = st.text_area(
    "Enter Text",
    placeholder="Example: I am feeling very happy today!"
)

# ---------------- Prediction ----------------
if st.button("Predict Emotion"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Clean text
        cleaned_text = clean_text(user_input)

        # TF-IDF Vector
        vector = tfidf_vectorizer.transform([cleaned_text])

        # Prediction
        prediction = model.predict(vector)[0]

        # Display
        emotion = emotion_map.get(prediction, prediction)

        st.success(f"Predicted Emotion: **{emotion}**")

        st.subheader("Processed Text")
        st.write(cleaned_text)
 
