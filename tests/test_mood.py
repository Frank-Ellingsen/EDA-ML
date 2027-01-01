"""Search by mood or content. The embedding model is replaced by a small one that knows which words belong together."""
import numpy as np
import pandas as pd
import pytest

from src import assistant as ai
from src import mood
from test_app import clean, open_app

MEANS = [("dark", "murder", "grim"), ("feelgood", "heartwarming", "joy"), ("the",)]


def fake(texts):
    v = np.array([[0.1 + sum(w in t.lower() for w in group) for group in MEANS] for t in texts], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))
    monkeypatch.setattr(ai, "embed", fake)
    mood._PHRASES.clear()
    yield
    mood._PHRASES.clear()


def films(n=40):
    kinds = ["the grim murder in town", "the heartwarming joy of a family", "the man who sold cars", "the train that was late"]
    return pd.DataFrame({"title": [f"film {i}" for i in range(n)], "plot": [f"{kinds[i % 4]} number {i}" for i in range(n)], "kind": list("abcd") * (n // 4)}, index=range(100, 100 + n))


def test_the_phrases_are_split_and_repeats_dropped():
    assert mood.phrases(' "dark", feelgood; Dark,, ') == ["dark", "feelgood"] and mood.phrases(" , ") == [] and len(mood.phrases("a,b,c,d,e,f,g")) == 5


def test_it_matches_on_meaning_and_gives_whole_rows():
    d = films()
    mood.read(d["plot"])
    score = mood.match(mood.vectors(d["plot"]), mood.phrase_vector("dark"))
    hits = mood.best(d, score)
    assert len(hits) == 5 and set(hits.kind) == {"a"} and list(hits.columns) == ["Match", "title", "plot", "kind"] and not hits["plot"].str.contains("dark").any()


def test_a_text_is_read_once_and_gaps_are_skipped(monkeypatch):
    d, seen = films(), []
    d.loc[100, "plot"] = None
    d.loc[101, "plot"] = d["plot"][102]
    monkeypatch.setattr(ai, "embed", lambda t: seen.extend(t) or fake(t))
    mood.read(d["plot"][:20])
    mood.read(d["plot"])
    assert len(seen) == len(set(seen)) == 38 and 100 not in mood.vectors(d["plot"]).index and len(mood.vectors(d["plot"])) == 39
    assert set(pd.read_parquet(mood._file()).columns) == {"key", "vector"}            # no text on disk


def test_a_stopped_run_keeps_what_was_read(monkeypatch):
    calls = []
    monkeypatch.setattr(ai, "embed", lambda t: calls.append(1) or (fake(t) if len(calls) < 2 else None))
    with pytest.raises(ValueError, match="kept"):
        mood.read(films()["plot"])
    assert len(mood.vectors(films()["plot"])) == 16


def page(monkeypatch, tmp_path):
    df = films()
    monkeypatch.setattr("src.data_pipeline.run_cleaning_pipeline", lambda path, plan=None: (df, df.iloc[:0], 0))
    return clean(open_app(monkeypatch, tmp_path, "Social_Network_Ads.csv", "Text analysis"))


def texts(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.success, *at.info])


def test_top_five_per_phrase_and_the_matches_as_columns(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path)
    clean(at.text_input(key="mood_words_plot").set_value("dark, feelgood").run())
    clean(at.button(key="btn_mood_read").click().run())
    assert "Top 5 for “dark”" in texts(at) and "Top 5 for “feelgood”" in texts(at) and "All 40 of 40" in texts(at)
    lists = [t.value for t in at.dataframe if "Match" in t.value]
    assert [set(t.kind) for t in lists] == [{"a"}, {"b"}] and all(len(t) == 5 for t in lists)
    clean(at.button(key="btn_mood_add").click().run())
    assert "Columns made from text: Match: dark, Match: feelgood" in texts(at) and "are now columns" in texts(at)
    clean(at.button(key="menu_Machine learning").click().run())
    assert "Match: dark" in at.multiselect(key="ml_reg_features").options or "Match: dark" in at.selectbox(key="ml_reg_target").options


def test_without_ollama_it_says_that_it_matches_words(monkeypatch, tmp_path):
    monkeypatch.setattr(ai, "embed", lambda t: None)
    at = page(monkeypatch, tmp_path)
    clean(at.text_input(key="mood_words_plot").set_value("murder, zebra").run())
    assert "share words" in texts(at) and "No texts have words in common" in texts(at)
    assert set(next(t.value for t in at.dataframe if "Match" in t.value).kind) == {"a"}
