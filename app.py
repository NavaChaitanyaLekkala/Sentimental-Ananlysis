import streamlit as st
import pickle
import spacy
import re
import emoji
import pandas as pd
import matplotlib.pyplot as plt

# Load model and vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Load spacy model
nlp = spacy.load("en_core_web_sm")

# Page configuration
st.set_page_config(
    page_title="Amazon Sentiment Analyzer",
    page_icon="🛒",
    layout="wide"
)

# Preprocessing function
def spacy_preprocess(text):
    text = str(text).lower()
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop]

    return " ".join(tokens)

# Header
st.title("🛒 Amazon Review Sentiment Analyzer")
st.markdown("Analyze customer review sentiment using an NLP model built with **TF-IDF + Machine Learning**.")

# Layout
col1, col2 = st.columns([2,1])

with col1:
    review = st.text_area(
        "✍️ Enter a product review",
        placeholder="Example: This product is amazing and works perfectly..."
    )

    predict_btn = st.button("🔍 Analyze Sentiment")

with col2:
    st.markdown("### 📊 Review Info")

    if review:
        word_count = len(review.split())
        char_count = len(review)

        st.metric("Words", word_count)
        st.metric("Characters", char_count)

# Prediction
if predict_btn and review:

    clean_review = spacy_preprocess(review)

    vector = vectorizer.transform([clean_review])
    prediction = model.predict(vector)[0]

    # Display sentiment nicely
    st.markdown("---")
    st.subheader("📌 Prediction Result")

    if prediction == "Positive":
        st.success(f"Sentiment: {prediction} 😊")
    elif prediction == "Negative":
        st.error(f"Sentiment: {prediction} 😠")
    else:
        st.warning(f"Sentiment: {prediction} 😐")

    # Show processed text
    st.markdown("### 🔧 Processed Review (after NLP cleaning)")
    st.code(clean_review)

    # Probability chart (if model supports it)
    try:
        probs = model.predict_proba(vector)[0]
        labels = model.classes_

        prob_df = pd.DataFrame({
            "Sentiment": labels,
            "Probability": probs
        })

        st.markdown("### 📊 Sentiment Confidence")

        fig, ax = plt.subplots()
        ax.bar(prob_df["Sentiment"], prob_df["Probability"])
        ax.set_ylabel("Probability")
        ax.set_title("Model Confidence")

        st.pyplot(fig)

    except:
        st.info("Probability scores not available for this model.")

# Footer
st.markdown("---")
st.caption("Built with Streamlit • NLP preprocessing with spaCy • TF-IDF + ML model")