import re
from functools import lru_cache
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english")) | {"reuters"}
lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=None)   # remembers words, to run faster
def lemmatize(word):
    return lemmatizer.lemmatize(word)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # remove links
    tokens = word_tokenize(text)
    words = [lemmatize(t) for t in tokens
             if t.isalpha() and t not in STOP_WORDS]
    return " ".join(words)


# This part runs only when you test this file directly
if __name__ == "__main__":
    sample = ("BREAKING: The Senators are NOT happy with these "
              "new policies!!! Read more at https://example.com")
    print("Before:", sample)
    print("After: ", clean_text(sample))