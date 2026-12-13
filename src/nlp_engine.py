import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF


# =============================================================================
# 1. TEXT VECTORIZATION & DOCUMENT-TERM MATRIX (DTM)
# =============================================================================
def build_dtm_matrix(series: pd.Series, method="tfidf", max_features=30, ngram_range=(1, 1), stop_words="english"):
    """
    Renser tekst, vektoriserer og genererer Document-Term Matrix (DTM).
    Ref: Natural Language Processing in Python.pdf
    """
    clean_series = series.dropna().astype(str)

    if method == "word_count":
        vectorizer = CountVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)
    else:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)

    dtm_sparse = vectorizer.fit_transform(clean_series)
    feature_names = vectorizer.get_feature_names_out()

    dtm_df = pd.DataFrame(dtm_sparse.toarray(), columns=feature_names, index=clean_series.index)

    # Calculate term frequency sum / average TF-IDF
    term_sums = dtm_df.sum(axis=0).sort_values(ascending=True)

    fig_terms, ax = plt.subplots(figsize=(8, max(4, len(term_sums) * 0.25)))
    term_sums.plot(kind="barh", color="#008080", ax=ax)
    title_label = "Word Frequency (Count)" if method == "word_count" else "Average TF-IDF Importance"
    ax.set_title(f"Top {len(term_sums)} Terms ({title_label})", fontweight="bold")
    ax.set_xlabel("Score / Count")
    plt.tight_layout()

    return dtm_df, vectorizer, fig_terms


# =============================================================================
# 2. LEXICON-BASED SENTIMENT ANALYSIS (FINANCIAL & GENERAL)
# =============================================================================
# Financial and General Sentiment Lexicon
POSITIVE_WORDS = {
    "growth", "profit", "gain", "increase", "surge", "strong", "positive", "excellent",
    "success", "successful", "good", "great", "outperform", "bullish", "revenue", "up",
    "improved", "improvement", "high", "higher", "benefit", "efficient", "opportunity",
    "favorable", "value", "reward", "win", "winner", "solid", "thrive", "optimistic"
}

NEGATIVE_WORDS = {
    "loss", "decline", "drop", "decrease", "fall", "bad", "poor", "negative", "terrible",
    "risk", "debt", "deficit", "error", "fail", "failure", "crisis", "bearish", "down",
    "bankrupt", "bankruptcy", "warning", "threat", "weak", "weakness", "unfavorable",
    "adverse", "concern", "problem", "penalty", "default", "cut", "downgrade"
}


def analyze_lexicon_sentiment(series: pd.Series):
    """
    Kjører leksikonbasert sentimentanalyse (støtter finans- og generell tekst).
    Beregner polaritetsscore fra -1.0 til +1.0 og klassifiserer som Positive / Neutral / Negative.
    Ref: Natural Language Processing in Python.pdf
    """
    clean_series = series.dropna().astype(str)

    results = []
    for idx, text in clean_series.items():
        tokens = re.findall(r'\w+', text.lower())
        pos_count = sum(1 for word in tokens if word in POSITIVE_WORDS)
        neg_count = sum(1 for word in tokens if word in NEGATIVE_WORDS)
        total = len(tokens) if len(tokens) > 0 else 1

        # Calculate normalized score between -1 and 1
        score = (pos_count - neg_count) / max(1, pos_count + neg_count) if (pos_count + neg_count) > 0 else 0.0

        if score > 0.05:
            sentiment = "Positive"
        elif score < -0.05:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        results.append({
            "Text": text,
            "Compound": round(score, 3),
            "Pos_Words": pos_count,
            "Neg_Words": neg_count,
            "Total_Words": len(tokens),
            "Sentiment": sentiment
        })

    df_res = pd.DataFrame(results, index=clean_series.index)

    # Visualisering av Sentimentfordeling
    fig_sent, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    sns.set_theme(style="whitegrid")

    # Histogram av compound scores
    sns.histplot(df_res["Compound"], kde=True, ax=ax1, color="#1f77b4", bins=15)
    ax1.axvline(0.05, color="green", linestyle="--", label="Positive (> 0.05)")
    ax1.axvline(-0.05, color="red", linestyle="--", label="Negative (< -0.05)")
    ax1.set_title("Polarity Score Distribution (-1 to +1)", fontweight="bold")
    ax1.legend()

    # Pie/Bar chart av sentiment-klasser
    counts = df_res["Sentiment"].value_counts()
    colors_map = {"Positive": "#5cb85c", "Neutral": "#f0ad4e", "Negative": "#d9534f"}
    bar_colors = [colors_map.get(cat, "#333333") for cat in counts.index]

    counts.plot(kind="bar", color=bar_colors, ax=ax2)
    ax2.set_title("Sentiment Classification Counts", fontweight="bold")
    ax2.set_ylabel("Count")
    plt.xticks(rotation=0)

    plt.tight_layout()

    return df_res, fig_sent


# =============================================================================
# 3. TOPIC MODELING (NMF - NON-NEGATIVE MATRIX FACTORIZATION)
# =============================================================================
def run_nmf_topic_modeling(series: pd.Series, n_topics=3, top_n_words=8, max_features=500):
    """
    Ekstraherer temaer/emner fra en tekstkorpus ved hjelp av Non-Negative Matrix Factorization (NMF).
    Ref: Natural Language Processing in Python.pdf
    """
    clean_series = series.dropna().astype(str)

    tfidf = TfidfVectorizer(max_features=max_features, stop_words="english")
    dtm = tfidf.fit_transform(clean_series)
    feature_names = tfidf.get_feature_names_out()

    nmf = NMF(n_components=n_topics, random_state=42)
    topic_matrix = nmf.fit_transform(dtm)

    # Ekstraher toppord per tema
    topic_summary = []
    for topic_idx, topic in enumerate(nmf.components_):
        top_features_ind = topic.argsort()[:-top_n_words - 1:-1]
        top_words = [feature_names[i] for i in top_features_ind]
        topic_summary.append({
            "Topic": f"Topic {topic_idx + 1}",
            "Top Keywords": ", ".join(top_words)
        })

    df_topics = pd.DataFrame(topic_summary)

    # Tildel dominerende tema per dokument
    dominant_topics = topic_matrix.argmax(axis=1)
    df_docs = pd.DataFrame({
        "Text": clean_series,
        "Assigned_Topic": [f"Topic {t + 1}" for t in dominant_topics]
    }, index=clean_series.index)

    return df_topics, df_docs, nmf, tfidf
