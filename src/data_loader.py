import gzip
import json
import pandas as pd

RAW_FILE = "data/raw/reviews_Kindle_Store_5.json.gz"
OUTPUT_FILE = "data/interim/sampled_reviews.csv"


def load_reviews(max_rows=50000):
    rows = []

    with gzip.open(RAW_FILE, "rt", encoding="utf-8") as file:
        for i, line in enumerate(file):

            if i >= max_rows:
                break

            review = json.loads(line)

            text = review.get("reviewText")
            rating = review.get("overall")

            if text and rating:
                rows.append({
                    "reviewText": text,
                    "rating": rating
                })

    return pd.DataFrame(rows)


def add_sentiment(df):
    sentiment_list = []

    for rating in df["rating"]:
        if rating >= 4:
            sentiment_list.append("positive")
        elif rating <= 2:
            sentiment_list.append("negative")
        else:
            sentiment_list.append("neutral")

    df["sentiment"] = sentiment_list

    # remove neutral reviews
    df = df[df["sentiment"] != "neutral"]

    return df


if __name__ == "__main__":
    df = load_reviews()
    df = add_sentiment(df)
    df.to_csv(OUTPUT_FILE, index=False)
    print("Saved:", OUTPUT_FILE)
