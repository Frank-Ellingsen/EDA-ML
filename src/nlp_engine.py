import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from functools import lru_cache
from pathlib import Path

from src import viz_style as ft

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF


def _stop_words(texts: pd.Series):
    """English stop words for English text; for other languages the short words that are found in many of the texts."""
    words = texts.head(500).str.lower().str.findall(r"\w+")
    if words.map(lambda w: bool({"the", "and", "is", "of"} & set(w))).mean() > 0.3:
        return "english"
    seen = words.map(set).explode().value_counts() / max(len(words), 1)
    return [w for w, share in seen.items() if isinstance(w, str) and len(w) <= 4 and share > 0.1] or None


def _need_words(texts: pd.Series):
    if texts.str.count(r"\w\w+").sum() == 0:
        raise ValueError("The column has no words to analyse. Choose a column with text.")


# =============================================================================
# 1. TEXT VECTORIZATION & DOCUMENT-TERM MATRIX (DTM)
# =============================================================================
def build_dtm_matrix(series: pd.Series, method="tfidf", max_features=30, ngram_range=(1, 1), stop_words="auto"):
    """
    Renser tekst, vektoriserer og genererer Document-Term Matrix (DTM).
    Ref: Natural Language Processing in Python.pdf
    """
    clean_series = series.dropna().astype(str)
    _need_words(clean_series)
    if stop_words == "auto":
        stop_words = _stop_words(clean_series)

    if method == "word_count":
        vectorizer = CountVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)
    else:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words=stop_words)

    dtm_sparse = vectorizer.fit_transform(clean_series)
    feature_names = vectorizer.get_feature_names_out()

    dtm_df = pd.DataFrame(dtm_sparse.toarray(), columns=feature_names, index=clean_series.index)

    # Calculate term frequency sum / average TF-IDF
    term_sums = dtm_df.sum(axis=0).sort_values(ascending=True)

    title_label = "word count" if method == "word_count" else "summed TF-IDF weight"
    fig_terms = ft.ranked_barh(
        term_sums,
        title=f"“{term_sums.idxmax()}” is the most prominent term" if len(term_sums) else "Top terms",
        subtitle=f"Top {len(term_sums)} terms by {title_label} across {len(clean_series):,} documents",
        xlabel="Count" if method == "word_count" else "TF-IDF", fmt="{:,.0f}" if method == "word_count" else "{:.2f}",
        top_n=None
    )

    return dtm_df, vectorizer, fig_terms


# =============================================================================
# 2. SENTIMENT ANALYSIS (VADER)
# =============================================================================
VADER_HOME = Path(__file__).resolve().parents[1] / "data" / "cache" / "nltk"


@lru_cache(maxsize=1)
def _vader():
    """VADER with its word list. The list (0.1 MB) is fetched the first time, and kept on this machine. No text is sent."""
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    if str(VADER_HOME) not in nltk.data.path:
        nltk.data.path.insert(0, str(VADER_HOME))
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        try:
            fetched = nltk.download("vader_lexicon", download_dir=str(VADER_HOME), quiet=True)
        except OSError:
            fetched = False
        if not fetched:
            raise ValueError("The VADER word list could not be fetched. Connect to the internet and run this once more. After that it works without a connection.") from None
        return SentimentIntensityAnalyzer()


def analyze_lexicon_sentiment(series: pd.Series):
    """
    VADER score per text from -1 to +1, made for English reviews and social media. It allows for negation, strong words, capitals and
    exclamation marks. Positive from 0.05 and negative from -0.05, the limits its authors use. The words are counted as they stand in the list.
    """
    clean_series = series.dropna().astype(str)
    _need_words(clean_series)
    vader = _vader()

    def score(text: str) -> dict:
        tokens = re.findall(r"\w+(?:['’-]\w+)*", text.lower())
        felt = [vader.lexicon[w] for w in tokens if w in vader.lexicon]
        compound = vader.polarity_scores(text)["compound"]
        return {"Text": text, "Compound": round(compound, 3), "Pos_Words": sum(v > 0 for v in felt), "Neg_Words": sum(v < 0 for v in felt), "Total_Words": len(tokens),
                "Sentiment": "Positive" if compound >= 0.05 else "Negative" if compound <= -0.05 else "Neutral"}
    known = {text: score(text) for text in clean_series.unique()}
    results = [known[text] for text in clean_series]

    df_res = pd.DataFrame(results, index=clean_series.index)

    # Sentiment distribution
    counts = df_res["Sentiment"].value_counts().reindex(["Negative", "Neutral", "Positive"]).fillna(0).astype(int)
    total = max(int(counts.sum()), 1)
    dominant = counts.idxmax()

    fig_sent, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})

    # Distribution of compound scores
    sns.histplot(df_res["Compound"], kde=df_res["Compound"].nunique() > 1, ax=ax1,
                 color=ft.TEAL, edgecolor="white", bins=15)
    ax1.axvspan(-1, -0.05, color=ft.NEGATIVE, alpha=0.06)
    ax1.axvspan(0.05, 1, color=ft.POSITIVE, alpha=0.06)
    ft.reference_line(ax1, 0, "x", "Neutral", color=ft.REFERENCE)
    ax1.set_xlim(-1.05, 1.05)
    ft.style_axes(ax1, f"Mean polarity {df_res['Compound'].mean():+.2f}",
                  "Compound score per document (−1 negative … +1 positive)",
                  xlabel="Compound score", ylabel="Documents", grid_axis="y")

    # Part-to-whole: sentiment class counts, zero-baseline, direct labels
    colors_map = {"Positive": ft.POSITIVE, "Neutral": ft.WARNING, "Negative": ft.NEGATIVE}
    ax2.bar(counts.index, counts.values, color=[colors_map[c] for c in counts.index], width=0.6)
    for i, v in enumerate(counts.values):
        ax2.annotate(f"{v:,}\n{v / total:.0%}", (i, v), xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9)
    ft.ensure_zero_baseline(ax2, "y", pad=0.2)
    ft.style_axes(ax2, f"{counts[dominant] / total:.0%} of documents are {dominant.lower()}",
                  "Documents per sentiment class", xlabel="", ylabel="", grid_axis="y")

    fig_sent.tight_layout()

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

    _need_words(clean_series)
    tfidf = TfidfVectorizer(max_features=max_features, stop_words=_stop_words(clean_series))
    dtm = tfidf.fit_transform(clean_series)
    feature_names = tfidf.get_feature_names_out()
    if min(dtm.shape) < n_topics:
        raise ValueError(f"The text has too few different words or rows for {n_topics} topics. Choose fewer topics or a column with more text.")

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
        "Assigned_Topic": [f"Topic {t + 1}" if known else "No topic" for t, known in zip(dominant_topics, topic_matrix.max(axis=1) > 0)]
    }, index=clean_series.index)

    return df_topics, df_docs, nmf, tfidf


# =============================================================================
# 4. THE RESULTS AS COLUMNS
# =============================================================================
def sentiment_column(result: pd.DataFrame) -> pd.Series:
    """The score per row. Empty where no word is in the list: unknown is not the same as neutral."""
    return result["Compound"].where((result["Pos_Words"] + result["Neg_Words"] > 0) | (result["Compound"] != 0)).astype(float)      # smileys count, but are not words


def topic_column(topics: pd.DataFrame, docs: pd.DataFrame, words: int = 3) -> pd.Series:
    """The topic per row, named after its most important words. Empty for texts that share no words with the topics."""
    names = {t: f"{t}: {', '.join(k.split(', ')[:words])}" for t, k in zip(topics["Topic"], topics["Top Keywords"])}
    return docs["Assigned_Topic"].map(names)
