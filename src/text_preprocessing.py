import re
from sklearn.feature_extraction.text import TfidfVectorizer


def def clean_text(text: str) -> str:
    if pd_isna(text := text if text is not None else ""):
        return ""
    text = str(text)
    text = text.lower()
    # keep alphanumerics, basic punctuation could be retained but we simplify
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# helper local pd_isna to avoid importing pandas in this module top-level
def pd_isna(x):
    try:
        import pandas as _pd
        return _pd.isna(x)
    except Exception:
        return x is None


def build_tfidf(texts, max_features=5000, ngram_range=(1,2), stop_words='english'):
    """Fit a TfidfVectorizer on texts and return (X_tfidf, vectorizer)."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)
    X = vectorizer.fit_transform(texts)
    return X, vectorizer