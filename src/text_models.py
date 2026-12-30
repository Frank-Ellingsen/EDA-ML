"""Predict a label from text, and find texts that resemble each other."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from src import viz_style as ft
from src.model_pipeline import split_data
from src.nlp_engine import _need_words, _stop_words

MODELS = {"Naïve Bayes": lambda: MultinomialNB(alpha=0.5),
          "Logistic Regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced")}
MAX_CLASSES = 20


def label_columns(df: pd.DataFrame, text: str) -> list:
    """Columns that can be predicted from the text: few values, each seen several times."""
    out = []
    for c in df.columns:
        counts = df.loc[df[text].notna(), c].value_counts()
        if c != text and 2 <= len(counts) <= MAX_CLASSES and counts.iloc[1] >= 5:
            out.append(c)
    return out


def _vectorizer(texts: pd.Series) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2 if len(texts) > 50 else 1, stop_words=_stop_words(texts),
                           sublinear_tf=True)


def classify(df: pd.DataFrame, text: str, label: str, model: str = "Naïve Bayes") -> dict:
    """Trains on 80 % of the rows, scores the rest. `words` = the words that speak most for each class."""
    d = df[[text, label]].dropna()
    counts = d[label].value_counts()
    d = d[d[label].isin(counts[counts >= 2].index)]
    if d[label].nunique() < 2 or len(d) < 20:
        raise ValueError("Needs at least 20 texts and two classes with several texts in each.")
    texts, y = d[text].astype(str), d[label].astype(str)
    _need_words(texts)
    X_tr, X_te, y_tr, y_te = split_data(texts, y, stratify=True)
    pipe = make_pipeline(_vectorizer(X_tr), MODELS[model]()).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    names, est = pipe[0].get_feature_names_out(), pipe[1]
    if hasattr(est, "coef_"):
        w = est.coef_ if len(est.classes_) > 2 else np.vstack([-est.coef_[0], est.coef_[0]])
    else:
        p = est.feature_log_prob_
        w = p - (p.sum(axis=0) - p) / (len(p) - 1)
    words = pd.DataFrame({"Class": est.classes_, "Words that point to the class": [", ".join(names[np.argsort(-r)[:10]]) for r in w]})
    labels = list(est.classes_)
    accuracy, base = float((pred == y_te).mean()), float(y_te.value_counts(normalize=True).max())
    wrong = pd.DataFrame({"Text": X_te, "True class": y_te, "The model": pred})[pred != y_te]
    return {"accuracy": accuracy, "baseline": base, "f1": float(f1_score(y_te, pred, average="macro")), "words": words, "wrong": wrong,
            "n_test": len(y_te), "model": pipe,
            "fig": ft.confusion_matrix_plot(confusion_matrix(y_te, pred, labels=labels), labels,
                                            subtitle=f"{model} on TF-IDF · rows = actual, columns = predicted · n = {len(y_te):,}")}


def similar(texts: pd.Series, query: str, top: int = 10) -> pd.DataFrame:
    """The texts that share most of their distinctive words with `query`. 1 = the same words, 0 = none in common."""
    t = texts.dropna().astype(str)
    _need_words(t)
    v = _vectorizer(t)
    m = v.fit_transform(t)
    score = pd.Series((m @ v.transform([query]).T).toarray().ravel(), index=t.index).sort_values(ascending=False)
    score = score[score > 0].head(top)
    return pd.DataFrame({"Similarity": score.round(3), "Text": t[score.index]})
