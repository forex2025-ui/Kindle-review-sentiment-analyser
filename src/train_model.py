import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.text_cleaning import clean_text
from src.feature_extraction import create_vectorizer


DATA_FILE = "data/interim/sampled_reviews.csv"
MODEL_FILE = "models/sentiment_model.pkl"
VECTORIZER_FILE = "models/vectorizer.pkl"


def train():
    df = pd.read_csv(DATA_FILE)

    cleaned_texts = []
    for text in df["reviewText"]:
        cleaned_texts.append(clean_text(text))

    df["cleanText"] = cleaned_texts

    X = df["cleanText"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = create_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)

    pickle.dump(model, open(MODEL_FILE, "wb"))
    pickle.dump(vectorizer, open(VECTORIZER_FILE, "wb"))


if __name__ == "__main__":
    train()
