import streamlit as st
import sys
import os 

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.predict import predict_sentiment

st.title("Kindle Review Sentiment Analysis")

review = st.text_area("Enter a review")

if st.button("Analyze"):
    if review.strip():
        result = predict_sentiment(review)
        st.write("Sentiment:", result)
