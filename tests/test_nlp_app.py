"""The three text analyses in the running app, on a file made for the test."""
import pandas as pd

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
