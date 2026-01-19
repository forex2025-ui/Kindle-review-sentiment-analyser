import pickle
from src.text_cleaning import clean_text

model = pickle.load(open("models/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))


def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    probs = model.predict_proba(vector)[0]
    confidence = max(probs)

    prediction = model.predict(vector)[0]

    if confidence < 0.6:
        return "uncertain"
    return prediction


if __name__ == "__main__":
    print(predict_sentiment("This book was extremely engaging"))
