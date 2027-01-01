"""The three text analyses in the running app, on a file made for the test."""
import pandas as pd
import pytest

from src import nlp_engine as nlp
from test_app import PARTS, clean, open_app


def test_text_buttons(monkeypatch, tmp_path):
    good, bad = "the service was great and the soup was excellent", "a terrible wait and the bill had an error"
    df = pd.DataFrame({"kind": ["a", "b"] * 20, "note": [f"{good} table {i}" if i % 2 else f"{bad} table {i}" for i in range(40)]})
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", PARTS[3])
    assert at.selectbox(key="nlp_dtm_text_col").value == "note"
    for b in ("btn_run_dtm", "btn_run_sentiment", "btn_run_topic"):
        clean(at.button(key=b).click().run())
        assert at.success


def test_other_languages_drop_their_own_small_words():
    texts = pd.Series(["suppen er god og varm", "maten er kald og dyr", "kaffen er sterk og billig"] * 10)
    terms = nlp.build_dtm_matrix(texts, method="word_count")[0].columns
    assert not {"er", "og"} & set(terms) and "suppen" in terms


def reviews():
    good, bad, other = "the service was great and the soup was excellent", "a terrible wait and the bill had an error", "we sat by the window near a lamp"
    return pd.DataFrame({"kind": ["a", "b", "c"] * 20, "stars": [5, 1, 3] * 20, "extra": range(60), "note": [f"{(good, bad, other)[i % 3]} table {i}" for i in range(60)]})


def test_unknown_words_give_no_score_and_topics_are_named_by_their_words():
    d = reviews()
    d.loc[0, "note"] = None
    score = nlp.sentiment_column(nlp.analyze_lexicon_sentiment(d.note)[0])
    assert score[3] > 0.5 and score[1] < -0.3 and pd.isna(score[2]) and 0 not in score.index
    topics, docs, *_ = nlp.run_nmf_topic_modeling(d.note, n_topics=3)
    column = nlp.topic_column(topics, docs)
    assert column.nunique() == 3 and column[1] == column[4] and column[1].startswith("Topic ") and ": " in column[1]


def test_a_text_without_known_words_has_no_topic():
    s = pd.Series(["noodle noodle salads", "noodle salads", "whisky brandy", "brandy whisky whisky", "9 8"] * 4)
    topics, docs, *_ = nlp.run_nmf_topic_modeling(s, n_topics=2)
    assert docs.Assigned_Topic[4] == "No topic" and pd.isna(nlp.topic_column(topics, docs)[4])


def has(elements, text):
    return any(text in str(e.value) for e in elements)


def test_sentiment_and_topic_become_columns_on_all_pages(monkeypatch, tmp_path):
    df = reviews()
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    at = clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Text analysis"))
    clean(at.button(key="btn_run_sentiment").click().run())
    clean(at.button(key="btn_label_sentiment").click().run())
    assert has(at.success, "“Sentiment of note” is now a column") and has(at.caption, "Columns made from text: Sentiment of note")
    assert any(b.key == "btn_label_sentiment" for b in at.button)                    # the result is still on the screen
    clean(at.button(key="btn_run_topic").click().run())
    clean(at.button(key="btn_label_train_topic").click().run())
    assert "Machine learning" in at.title[0].value and at.selectbox(key="ml_cls_target").value == "Topic of note"
    assert "Sentiment of note" in at.multiselect(key="ml_cls_features").options       # the score can be used to predict other columns
    clean(at.button(key="menu_Text analysis").click().run())
    clean(at.button(key="btn_run_sentiment").click().run())
    clean(at.button(key="btn_label_train_sentiment").click().run())
    assert at.selectbox(key="ml_reg_target").value == "Sentiment of note" and at.session_state["open_ml"].endswith("Regression")
    clean(at.button(key="menu_Text analysis").click().run())
    clean(at.button(key="btn_run_sentiment").click().run())
    clean(at.button(key="btn_label_remove_sentiment_1").click().run())
    assert has(at.caption, "Columns made from text: Topic of note.")                 # only the one that was removed is gone


def test_the_score_reads_negation_strength_and_smileys():
    found = nlp.analyze_lexicon_sentiment(pd.Series(["The soup was good.", "The soup was not good.", "The soup was VERY good!!!", "The table is brown.", ":)", "The soup was good."], index=list("abcdef")))[0]
    score = nlp.sentiment_column(found)
    assert score["c"] > score["a"] > 0 > score["b"] and pd.isna(score["d"]) and score["e"] > 0 and score["f"] == score["a"]
    assert found.Sentiment.tolist() == ["Positive", "Negative", "Positive", "Neutral", "Positive", "Positive"]


def test_no_word_list_and_no_connection_is_explained(monkeypatch, tmp_path):
    import nltk
    monkeypatch.setattr(nlp, "VADER_HOME", tmp_path)
    monkeypatch.setattr(nltk.data, "path", [])
    monkeypatch.setattr(nltk, "download", lambda *a, **k: False)
    nltk.data.clear_cache()
    nlp._vader.cache_clear()
    with pytest.raises(ValueError, match="Connect to the internet"):
        nlp.analyze_lexicon_sentiment(pd.Series(["good soup"]))
    nlp._vader.cache_clear()
