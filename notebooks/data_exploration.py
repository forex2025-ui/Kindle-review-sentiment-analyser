import gzip

with gzip.open("data/raw/reviews_Kindle_Store_5.json.gz", "rt") as f:
    print(f.readline())
