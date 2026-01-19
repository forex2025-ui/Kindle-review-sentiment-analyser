import re
import string


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)

    for symbol in string.punctuation:
        text = text.replace(symbol, "")

    return text
