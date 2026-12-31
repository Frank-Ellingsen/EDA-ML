"""Groups get names from what sets them apart, whatever the columns are called, and a language model can suggest better ones."""
import numpy as np
import pandas as pd
import pytest

from src import cluster_names as cn
from src.machine_learning import run_dbscan_clustering, run_hierarchical_clustering, run_kmeans_clustering
from test_app import clean, open_app

R = np.random.default_rng(4)


def groups(centres, names, n=60):
    x = np.vstack([R.normal(c, 0.3, (n, len(c))) for c in centres])
    return pd.DataFrame(x, columns=names), np.repeat(np.arange(len(centres)), n)


@pytest.mark.parametrize("a,b", [("books", "films"), ("zz 1", "Beløp")])
def test_names_follow_the_values_not_the_column_names(a, b):
    d, labels = groups([(0, 9), (9, 0), (9, 9)], [a, b])
    names = cn.from_numbers(cn.profile(d, labels))
    assert f"low {a}" in names["0"].lower() or f"low {a.lower()}" in names["0"].lower()
    assert b.lower() in names["1"].lower() and "low" in names["1"].lower()
    assert names["2"] == "High on both"


@pytest.mark.parametrize("k", range(2, 11))
def test_every_group_gets_a_name_of_its_own(k):
    d = pd.DataFrame(R.normal(size=(300, 4)), columns=list("qwer"))
    names = cn.from_numbers(cn.profile(d, run_kmeans_clustering(d, k=k)["labels"]))
    assert len(names) == k and len(set(names.values())) == k and all(names.values())


def test_a_group_like_all_the_others_and_a_column_that_never_changes():
    d = pd.DataFrame({"a": [1.0, 2, 1, 2], "b": [7.0] * 4})
    p = cn.profile(d, [0, 0, 1, 1])
    assert p.distance.notna().all().all() and list(cn.from_numbers(p).values()) == ["Close to average", "Close to average (2)"]


def test_noise_is_not_named_as_a_group():
    d, _ = groups([(0, 0), (9, 9)], ["a", "b"])
    d.loc[len(d)] = [30.0, -30.0]
    names = cn.from_numbers(cn.profile(d, run_dbscan_clustering(d, eps=0.5)["labels"]))
    assert names["-1"] == cn.NOISE and len(names) >= 3


@pytest.fixture
def three():
    return cn.profile(*groups([(0, 9), (9, 0), (9, 9)], ["books", "films"]))


def test_the_model_sees_the_numbers_and_no_rows(three):
    text = cn.question(three)
    assert "0: " in text and "much less books" in text and "films" in text and len(text) < 500 and "." not in text


@pytest.mark.parametrize("answer,want", [
    ("0: Film Lovers\n1: Bookworms\n2: Culture Fans", ["Film Lovers", "Bookworms", "Culture Fans"]),
    ('Here you go:\n**Group 0**: "Film Lovers"\n- Group 1 - Bookworms.\n2) Culture Fans', ["Film Lovers", "Bookworms", "Culture Fans"]),
    ("0: Film Lovers\n1: Film lovers\n7: Nobody", ["Film Lovers", None, None]),
    ("0: " + "word " * 20 + "\n1: \n2: Culture Fans", [None, None, "Culture Fans"]),
    ("0: High End\n1: High_and_Average\n2: Low_Budget", [None, None, "Low Budget"]),
    ("I cannot help with that.", [None] * 3)])
def test_only_usable_names_are_taken_from_the_model(three, answer, want):
    got = cn.read(answer, three)
    assert [got.get(str(i)) for i in range(3)] == want


def test_names_that_say_the_opposite_are_refused(three):
    assert three.distance.loc["0", "books"] < 0 < three.distance.loc["1", "books"]
    assert cn.read("0: Book Lovers\n1: Book Lovers", three) == {"1": "Book Lovers"}
    assert cn.read("0: Non-book Film Fans", three) == {"0": "Non-book Film Fans"}


def test_the_map_shows_the_names():
    d, _ = groups([(0, 9), (9, 0)], ["a", "b"])
    for found in (run_kmeans_clustering(d, k=2), run_hierarchical_clustering(d, k=2), run_dbscan_clustering(d)):
        fig = found["map"]({"0": "First kind", "1": "Second kind"})
        assert {"First kind", "Second kind"} <= {t.get_text() for t in fig.axes[0].get_legend().get_texts()}


@pytest.mark.parametrize("method,button", [("K-Means Clustering", "btn_run_kmeans"), ("Hierarchical Clustering", "btn_run_hier"), ("DBSCAN Density Clustering", "btn_run_dbscan")])
def test_names_in_the_app(monkeypatch, tmp_path, method, button):
    from src import assistant as ai
    asked = []
    monkeypatch.setattr(ai, "models", lambda: [("small", 1_000), ("good", 3_000_000_000)])
    monkeypatch.setattr(ai, "suggest_model", lambda found, free, ready=(): "good")
    monkeypatch.setattr(ai, "thinks_aloud", lambda m: False)
    monkeypatch.setattr(ai, "chat", lambda model, system, user, longest=500: asked.append((model, user)) or iter(["0: Blue ", "Harbour\n1: Careful Buyers"]))
    at = open_app(monkeypatch, tmp_path, "financial_test_data.csv", "Machine learning")
    clean(at.selectbox(key="select_uns_algo").set_value(method).run())
    clean(at.button(key=button).click().run())
    box = lambda: [t for t in at.text_input if t.key.startswith("cluster_name_")]
    first = [t.value for t in box()]
    assert first and all(first) and not asked                  # named at once, without a model
    clean(at.button(key="btn_name_clusters").click().run())
    assert asked[0][0] == "good" and box()[0].value == "Blue Harbour"
    clean(box()[0].set_value("My own").run())                  # the groups are still there after a change
    assert box()[0].value == "My own" and any("My own" in d.value.astype(str).to_numpy() for d in at.dataframe)

    def broken(*a, **k):
        raise RuntimeError("out of memory")
        yield
    monkeypatch.setattr(ai, "chat", broken)
    clean(at.button(key="btn_name_clusters").click().run())
    assert any("out of memory" in w.value for w in at.warning) and box()[0].value == "My own"
    monkeypatch.setattr(ai, "models", list)
    clean(at.run())
    assert at.button(key="btn_name_clusters").disabled and box()[0].value == "My own"
