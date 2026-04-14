import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
import re

MAX_FEATURES = 10000
MAX_LEN = 500

# Load the pretrained model 
model = load_model("sentiment_rnn_model.h5")

# Helper functions to process the reviews
def decode_review(encoded_review):
    word_index = imdb.get_word_index()
    reverse_word_index = {value: key for key, value in word_index.items()}
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])


def preprocess_review(review):
    # Normalize text and tokenize the review
    review = review.lower()
    review = re.sub(r"[^a-z0-9\s]", "", review)
    tokens = review.split()

    # Convert words to indices based on the IMDb word index
    word_index = imdb.get_word_index()
    encoded_review = []
    for word in tokens:
        index = word_index.get(word, None)
        if index is None or index >= MAX_FEATURES:
            encoded_review.append(2)  # 2 is the IMDb OOV/unknown token
        else:
            encoded_review.append(index + 3)

    # Pad the sequence to the same length as training data
    padded_review = pad_sequences([encoded_review], maxlen=MAX_LEN)
    return padded_review

# Prediction function
def predict_sentiment(review):
    preprocessed_review = preprocess_review(review)
    prediction = model.predict(preprocessed_review)[0][0]
    sentiment = "Positive" if prediction >= 0.5 else "Negative"
    return sentiment, prediction

# Streamlit app
st.title("Movie Review Sentiment Analysis")
st.write("Enter a movie review to predict its sentiment (positive or negative).")   
review_input = st.text_area("Movie Review", height=150)
if st.button("Predict Sentiment"):
    if review_input:
        sentiment, confidence = predict_sentiment(review_input)
        st.write(f"Sentiment: **{sentiment}**")
        st.write(f"Confidence: {confidence:.4f}")
    else:
        st.write("Please enter a movie review to analyze.")
