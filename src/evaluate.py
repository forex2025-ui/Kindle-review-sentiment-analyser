import pandas as pd
import pickle
from sklearn.metrics import classification_report
from src.text_cleaning import clean_text


def evaluate():
    df = pd.read_csv("data/interim/sampled_reviews.csv")

    df["cleanText"] = df["reviewText"].apply(clean_text)

    model = pickle.load(open("models/sentiment_model.pkl", "rb"))
    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

    X_vec = vectorizer.transform(df["cleanText"])
    predictions = model.predict(X_vec)

    report = classification_report(df["sentiment"], predictions)
    print(report)

    with open("reports/evaluation_report.txt", "w") as file:
        file.write(report)


if __name__ == "__main__":
    evaluate()
