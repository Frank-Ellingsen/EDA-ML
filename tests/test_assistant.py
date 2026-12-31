import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import assistant as ai
from test_app import clean, open_app

PAGE = "AI assistant"


@pytest.fixture
def base(monkeypatch, tmp_path):
    folder = tmp_path / "kb"
    folder.mkdir()
    (folder / "metrics.md").write_text("Recall and precision\n" + "Recall is the share of actual positives that the model finds. Use it when misses are costly. " * 2, encoding="utf-8")
    (folder / "other.txt").write_text("Dendrograms\n" + "A dendrogram shows how clusters are merged step by step into a tree. " * 3, encoding="utf-8")
    monkeypatch.setattr(ai, "FOLDER", folder)
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path / "home"))
    return folder


def ollama(monkeypatch, reply):
    """A local model that always answers with `reply`. Returns the prompts it was given."""
    seen = []

    class Answer:
        status_code, text = 200, ""
        __enter__ = lambda s: s
        __exit__ = lambda s, *a: None
        json = lambda s: {"models": [{"name": "small:1b", "size": 14 * 10 ** 8, "capabilities": ["completion"]}]}
        iter_lines = lambda s: [json.dumps({"message": {"content": reply(seen) if callable(reply) else reply}}).encode()]

    def post(url, json, **kw):
        assert url.startswith(("http://localhost:", "http://127.0.0.1:"))
        seen.append(json["messages"][1]["content"])
        return Answer()
    monkeypatch.setattr(ai, "loaded", set)          # the model is installed, not in memory
    monkeypatch.setattr(ai.requests, "get", lambda *a, **k: Answer())
    monkeypatch.setattr(ai.requests, "post", post)
    return seen


def offline(monkeypatch):
    def fail(*a, **k):
        raise ai.requests.ConnectionError
    monkeypatch.setattr(ai.requests, "get", fail)
    monkeypatch.setattr(ai.requests, "post", fail)


def test_search_finds_the_page_in_both_languages(base, monkeypatch):
    offline(monkeypatch)
    s = ai.Search(ai.usable(ai.load_index()))
    assert "metrics.md" in set(s.ask("Når er recall viktig?").document)
    assert s.ask("hierarkisk klynging").document.isin(["other.txt", ai.GLOSSARY]).all()
    assert "other.txt" in set(s.ask("hierarkisk klynging").document)            # Norwegian question, English page
    assert s.ask("xqzw").empty


def test_uncovered_questions_find_nothing_and_shared_slides_come_once(base, monkeypatch):
    offline(monkeypatch)
    slide = "Calculated column\nA calculated column is stored in the table and is worked out for every row when the data is refreshed. "
    pieces = pd.DataFrame([("a.pdf", "", 3, slide), ("b.pdf", "", 9, slide + "Recap"), ("a.pdf", "", 4, "Measures\nA measure is worked out in the filter context of the visual, version 16 of the slides.")],
                          columns=["document", "stamp", "page", "text"])
    s = ai.Search(ai.usable(pieces))
    assert s.ask("Hvilken diskonteringsrente krever IFRS 16?").empty and s.ask("Hva er hovedstaden i Frankrike?").empty
    got = s.ask("Hva er forskjellen på en kalkulert kolonne og et mål?")
    assert set(zip(got.document, got.page)) in ({("a.pdf", 3), ("a.pdf", 4)}, {("b.pdf", 9), ("a.pdf", 4)})


def test_only_changed_files_are_read_again(base, monkeypatch):
    ai.load_index()
    read, real = [], ai._pages
    monkeypatch.setattr(ai, "_pages", lambda p: read.append(p.name) or real(p))
    (base / "new.txt").write_text("Fresh text " * 20, encoding="utf-8")
    (base / "other.txt").unlink()
    index = ai.load_index()
    assert read == ["new.txt"] and set(index.document) == {"metrics.md", "new.txt"}


def test_only_one_read_only_query():
    assert ai.pick_sql("Sure!\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert ai.pick_sql("<think>drop it</think>SELECT ';' AS a; DROP TABLE x") == "SELECT ';' AS a"
    with pytest.raises(ValueError):
        ai.pick_sql("DROP TABLE df_clean")


@pytest.mark.parametrize("sql", ["SELECT * FROM read_csv('requirements.txt')", "SELECT * FROM 'data/insurance.csv'"])
def test_the_model_cannot_read_files(monkeypatch, sql):
    ollama(monkeypatch, sql)
    with pytest.raises(ValueError, match="did not work"):
        ai.ask_data(pd.DataFrame({"a": [1]}), "hva", "small:1b")


def test_a_failed_query_gets_one_correction(monkeypatch):
    seen = ollama(monkeypatch, lambda seen: "SELECT nope FROM df_clean" if len(seen) == 1 else 'SELECT SUM("a") AS s FROM df_clean')
    sql, out = ai.ask_data(pd.DataFrame({"a": [1, 2]}), "sum", "small:1b")
    assert out.s[0] == 3 and "nope" in seen[1] and len(seen) == 2


def test_overspend_follows_the_sign_rule():
    n = np.arange(60)
    d = pd.DataFrame({"d": pd.date_range("2026-01-01", periods=60), "x1": 100.0 + n * 7 % 50, "g": ["p", "q"] * 30})
    d["x2"] = d.x1 * 1.05
    from src.infer import budget_columns
    pair = budget_columns(d)
    if pair:
        assert f'SUM("{pair["actual"]}") - SUM("{pair["budget"]}")' in ai.describe(d) and "ORDER BY variance DESC" in ai.examples(d)
    from src.data_pipeline import run_sql
    for line in ai.examples(d).split("\n"):
        if line.startswith("SQL: "):
            assert len(run_sql(d, line[5:]))


def test_sources_model_choice_and_routing():
    assert ai.clean_sources("Ja [1], nei [7].", 4) == "Ja [1], nei."
    found = [("a:1b", 1.4e9), ("b:4b", 4e9), ("c-coder:7b", 5e9)]
    assert ai.suggest_model([("tiny:0.5b", 4e8), *found], 1.5e9) is None and ai.sql_model(found, None) is None
    assert ai.suggest_model(found, 3e9) == "a:1b" and ai.suggest_model(found, 9e9) == "b:4b" and ai.suggest_model([], 1) is None
    d = pd.DataFrame({"Region": ["Agder", "Oslo"], "Sales": [1, 2]})
    assert ai.is_about_data("sum sales?", d) and ai.is_about_data("hva med Agder", d) and not ai.is_about_data("hva er recall?", d)


@pytest.mark.parametrize("end,aloud", [("<|im_start|>assistant\n<think>\n{{ end }}", True), ("<|im_start|>assistant\n{{ if not $.Think }}<think>\n\n</think>{{ end }}", False), ("", False)])
def test_models_that_always_think_are_not_suggested(monkeypatch, end, aloud):
    monkeypatch.setattr(ai, "_installed", lambda: {})
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: SimpleNamespace(json=lambda: {"template": end}))
    ai.thinks_aloud.cache_clear()
    assert ai.thinks_aloud("m:4b") == aloud and (ai.suggest_model([("m:4b", 2e9)], 9e9) is None) == aloud
    ai.thinks_aloud.cache_clear()


def test_page_with_and_without_ollama(base, monkeypatch, tmp_path):
    offline(monkeypatch)
    at = clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", PAGE))
    clean(at.chat_input[0].set_value("Når er recall viktig?").run())
    assert any("metrics.md" in e.label for e in at.expander)
    memory = lambda free: monkeypatch.setattr("src.ui.assistant_page.psutil.virtual_memory", lambda: SimpleNamespace(available=free))
    memory(1e9)         # no room for the model: the sources are shown and nothing is written
    seen = ollama(monkeypatch, "Skal ikke vises")
    at = clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", PAGE))
    clean(at.chat_input[0].set_value("Når er recall viktig?").run())
    assert not seen and any("metrics.md" in e.label for e in at.expander)
    memory(8e9)
    ollama(monkeypatch, "Når det er dyrt å overse noe [1]. Ellers ikke [9].")
    at = clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", PAGE))
    clean(at.chat_input[0].set_value("Forklar recall").run())
    assert any("dyrt å overse noe [1]. Ellers ikke." in m.value for m in at.markdown)
    ollama(monkeypatch, "SELECT COUNT(*) AS row_count FROM df_clean")
    clean(at.chat_input[0].set_value("Hvor mange rader har datasettet?").run())
    assert [m.value for m in at.metric if m.label == "row_count"] == ["250"]


def test_vectors_continue_where_they_stopped(base, monkeypatch):
    calls = []
    monkeypatch.setattr(ai, "embed", lambda t: calls.append(len(t)) or np.eye(4, dtype=np.float32)[[len(x) % 4 for x in t]])
    texts = pd.Series([f"text {i}" for i in range(20)])
    assert ai.build_vectors(texts, most=8) == (8, 20)
    assert ai.build_vectors(texts) == (20, 20) and sum(calls) == 20


def test_a_model_in_memory_is_used_also_when_it_took_the_free_memory(monkeypatch):
    monkeypatch.setattr(ai, "thinks_aloud", lambda m: False)
    found = [("a:1b", 1.4e9), ("b:4b", 2.5e9)]
    assert ai.suggest_model(found, 1e9) is None
    assert ai.suggest_model(found, 1e9, {"a:1b"}) == "a:1b" and ai.suggest_model(found, 1e9, {"other"}) is None


def test_no_server_means_no_model_in_memory(monkeypatch):
    monkeypatch.setattr(ai, "_installed", lambda: {"a:1b": ("http://localhost:1", 1e9, True)})
    assert ai.loaded() == set()
