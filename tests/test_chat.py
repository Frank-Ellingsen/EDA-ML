"""The chat with Claude and Gemini. The real packages are used, with a made-up server behind them: nothing goes to the internet."""
import json

import httpx2
import pandas as pd
import pytest

from src import chat, keys
from test_app import clean, open_app

HAIKU, OPUS, LITE = "claude-haiku-5-5", "claude-opus-5-6", "gemini-3.5-flash-lite"
SECRET = "Zanzibar"


@pytest.fixture
def df():
    return pd.DataFrame({"Område": [SECRET, "Atlantis", SECRET], "Plan": [10.0, 20.0, 31337.0], "Faktisk": [12.0, 18.0, 40000.0]})


def claude(*blocks, stop="end_turn"):
    """The stream Anthropic sends for one answer."""
    out = [("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant", "model": HAIKU, "content": [], "stop_reason": None, "stop_sequence": None,
                                          "usage": {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 0}}})]
    for i, b in enumerate(blocks):
        if isinstance(b, str):
            out += [("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}})]
            out += [("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": w}}) for w in b.split("|")]
        elif "thinking" in b:
            out += [("content_block_start", {"index": i, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                    ("content_block_delta", {"index": i, "delta": {"type": "signature_delta", "signature": b["thinking"]}})]
        else:
            out += [("content_block_start", {"index": i, "content_block": {"type": "tool_use", "id": f"toolu_{i}", "name": b["name"], "input": {}}}),
                    ("content_block_delta", {"index": i, "delta": {"type": "input_json_delta", "partial_json": b.get("raw") or json.dumps(b["input"])}})]
        out.append(("content_block_stop", {"index": i}))
    out += [("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 50}}), ("message_stop", {})]
    return "".join(f"event: {n}\ndata: {json.dumps({'type': n, **d})}\n\n" for n, d in out)


def gemini(*parts, reason="STOP"):
    out = [{"candidates": [{"content": {"role": "model", "parts": [p if isinstance(p, dict) else {"text": p}]}, "index": 0}]} for p in parts]
    out.append({"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": reason, "index": 0}], "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 40, "thoughtsTokenCount": 10}})
    return "".join(f"data: {json.dumps(p)}\n\n" for p in out)


QUERY = 'SELECT "Område", SUM("Faktisk") - SUM("Plan") AS avvik FROM df_clean GROUP BY 1 ORDER BY 2 DESC'
TOOL = {"name": "query_data", "input": {"sql": QUERY}}
CALL = {"functionCall": {"id": "c1", "name": "query_data", "args": {"sql": QUERY}}, "thoughtSignature": "c2lnbmVk"}


@pytest.fixture
def server(monkeypatch):
    """Answers with what is put in `replies`, one for each call, and keeps what was sent."""
    class Server:
        replies, sent, headers = [], [], []

        def __call__(self, request):
            self.sent.append(json.loads(request.content))
            self.headers.append(request.headers)
            reply = self.replies.pop(0)
            if isinstance(reply, tuple):
                return httpx2.Response(reply[0], json=reply[1])
            if isinstance(reply, Exception):
                raise reply
            return httpx2.Response(200, text=reply, headers={"content-type": "text/event-stream"})

    s = Server()
    s.replies, s.sent, s.headers = [], [], []
    import anthropic
    from google import genai
    from google.genai import types
    transport = httpx2.MockTransport(s)
    monkeypatch.setattr(chat, "_anthropic", lambda key: anthropic.Anthropic(api_key=key, max_retries=0, http_client=httpx2.Client(transport=transport)))
    monkeypatch.setattr(chat, "_google", lambda key: genai.Client(api_key=key, http_options=types.HttpOptions(httpx_client=httpx2.Client(transport=transport))))
    return s


def ask(df, model, question, share=chat.Share(), talk=None, search=None):
    talk = talk or chat.start(model, chat.system(df, share), share)
    worker, spent = chat.Worker(df, share, search), chat.Spent()
    return "".join(chat.ask(talk, question, "test-key", worker, spent)), worker, spent, talk


def everything(server) -> str:
    return json.dumps(server.sent, ensure_ascii=False)


@pytest.mark.parametrize("model, first, last", [(HAIKU, claude("Looking. ", TOOL, stop="tool_use"), claude("See |the table.")),
                                                (OPUS, claude({"thinking": "sig"}, TOOL, stop="tool_use"), claude("See |the table.")),
                                                (LITE, gemini(CALL), gemini("See ", "the table."))])
def test_the_table_is_calculated_here_and_no_value_is_sent(df, server, model, first, last):
    server.replies = [first, last]
    text, worker, spent, talk = ask(df, model, "Hvor er avviket størst?")
    assert text.endswith("See the table.")
    kind, sql, table = worker.shown[0]
    assert kind == "table" and sql == QUERY
    assert table.iloc[0].tolist() == [SECRET, pytest.approx(8665.0)]          # actual minus budget: overspend is positive
    sent = everything(server)
    assert SECRET not in sent and "Atlantis" not in sent and "31337" not in sent and "8665" not in sent
    assert "Område" in sent and "2 rows and 2 columns" in sent
    assert spent.calls == 2 and spent.first is not None and spent.dollars(chat.MODELS[model]) > 0


def test_the_table_is_shown_before_the_text_is_written(df, server):
    server.replies = [claude(TOOL, stop="tool_use"), claude("See it.")]
    share, seen = chat.Share(), []
    worker = chat.Worker(df, share, on_table=lambda sql, t: seen.append((len(server.sent), len(t))))
    "".join(chat.ask(chat.start(HAIKU, chat.system(df, share), share), "Hi?", "test-key", worker, chat.Spent()))
    assert seen == [(1, 2)]


def test_values_are_sent_when_the_user_says_so(df, server):
    server.replies = [claude(TOOL, stop="tool_use"), claude("Done.")]
    ask(df, HAIKU, "Hvor er avviket størst?", chat.Share(values=True))
    assert SECRET in everything(server) and "8665" in everything(server)


@pytest.mark.parametrize("sql", ["""SELECT CAST("Område" AS INTEGER) AS x FROM df_clean""", """SELECT strptime("Område", '%Y') AS x FROM df_clean""",
                                 """SELECT CAST(CAST("Faktisk" AS INTEGER) AS TINYINT) AS x FROM df_clean""", "DROP TABLE df_clean", "SELECT nothing FROM df_clean"])
def test_an_error_does_not_give_values_away(df, sql):
    worker = chat.Worker(df, chat.Share())
    text, failed = worker.run("query_data", {"sql": sql})
    assert failed and not worker.shown
    assert SECRET not in text and "40000" not in text and "Atlantis" not in text


@pytest.mark.parametrize("given", [None, {}, {"sql": 5}, {"sql": " "}, "SELECT 1", {"query": "x"}])
def test_a_broken_tool_call_does_nothing(df, given):
    worker = chat.Worker(df, chat.Share())
    assert worker.run("query_data", given)[1] and not worker.shown
    assert worker.run("search_documents", {"query": "recall"})[1]             # not allowed, so not there


def test_the_model_cannot_read_files(df, tmp_path):
    f = tmp_path / "private.csv"
    f.write_text("a\nsecret\n")
    text, failed = chat.Worker(df, chat.Share(values=True)).run("query_data", {"sql": f"SELECT * FROM read_csv('{f.as_posix()}')"})
    assert failed and "secret" not in text


def test_claude_gets_its_thinking_back_and_history_only_grows(df, server):
    server.replies = [claude({"thinking": "sig-1"}, TOOL, stop="tool_use"), claude("One."), claude("Two.")]
    *_, talk = ask(df, OPUS, "First?")
    ask(df, OPUS, "Second?", talk=talk)
    a, b, c = [s["messages"] for s in server.sent]
    assert b[:len(a)] == a and c[:len(b)] == b
    assert b[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
    assert b[2]["content"][0]["tool_use_id"] == b[1]["content"][1]["id"]
    assert all(s["system"] == server.sent[0]["system"] and s["tools"] == server.sent[0]["tools"] for s in server.sent)
    assert server.sent[0]["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in server.headers[0]["anthropic-beta"]
    assert server.sent[0]["output_config"] == {"effort": "low"} and "temperature" not in server.sent[0]


def test_gemini_gets_its_signature_back(df, server):
    server.replies = [gemini(CALL), gemini("Fine.")]
    ask(df, LITE, "First?")
    first, second = server.sent
    assert second["contents"][1]["parts"][0]["thoughtSignature"] == "c2lnbmVk"
    answer = second["contents"][2]["parts"][0]["functionResponse"]
    assert (answer["id"], answer["name"]) == ("c1", "query_data")
    assert first["generationConfig"]["thinkingConfig"] == {"thinking_level": "MINIMAL"}


@pytest.mark.parametrize("model, reply, says", [
    (HAIKU, (401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}), "did not accept the key"),
    (HAIKU, (429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}), "Too many questions"),
    (HAIKU, (529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}), "has a problem right now"),
    (HAIKU, (400, {"type": "error", "error": {"type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}}), "no credit left"),
    (HAIKU, httpx2.ConnectError("no net"), "No contact with Anthropic"),
    (HAIKU, claude("No", stop="refusal"), "declined"),
    (HAIKU, claude("Long", stop="max_tokens"), "too long"),
    (LITE, (400, {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}}), "did not accept the key"),
    (LITE, (429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}), "Too many questions"),
    (LITE, (503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}), "has a problem right now"),
    (LITE, httpx2.ConnectError("no net"), "No contact with Google"),
    (LITE, gemini("Long", reason="MAX_TOKENS"), "too long"),
    (LITE, gemini(reason="SAFETY"), "declined")])
def test_errors_can_be_read_and_the_conversation_goes_on(df, server, model, reply, says):
    talk = chat.start(model, chat.system(df, chat.Share()), chat.Share(), [("Before?", "Yes.")])
    server.replies = [reply] * 3
    with pytest.raises(chat.ChatError, match=says) as e:
        ask(df, model, "Hi?", talk=talk)
    assert "test-key" not in str(e.value) and len(talk.messages) == 2
    server.replies = [claude("Back.") if model == HAIKU else gemini("Back.")]
    assert ask(df, model, "Again?", talk=talk)[0] == "Back."


def test_google_is_asked_once_more_when_it_is_overloaded(df, server, monkeypatch):
    monkeypatch.setattr(chat.time, "sleep", lambda s: None)
    server.replies = [(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}), gemini("Here.")]
    assert ask(df, LITE, "Hi?")[0] == "Here." and len(server.sent) == 2


@pytest.mark.parametrize("model, call", [(HAIKU, claude(TOOL, stop="tool_use")), (LITE, gemini(CALL))])
def test_a_model_that_never_stops_is_stopped(df, server, model, call):
    server.replies = [call] * 20
    talk = chat.start(model, chat.system(df, chat.Share()), chat.Share())
    with pytest.raises(chat.ChatError, match="narrower"):
        ask(df, model, "Hi?", talk=talk)
    assert len(server.sent) == chat.ROUNDS and not talk.messages


def test_when_another_model_takes_over_only_its_own_calls_are_sent_back():
    from types import SimpleNamespace as B
    blocks = [B(type=t) for t in ("thinking", "text", "tool_use", "fallback", "thinking", "tool_use")]
    assert [b.type for b in chat._echo(blocks)] == ["text", "fallback", "thinking", "tool_use"]
    assert chat._echo(blocks[:3]) == blocks[:3]


def test_keys_come_from_the_environment_then_the_file(monkeypatch, tmp_path):
    f = tmp_path / ".env"
    f.write_text('GEMINI_API_KEY="from-file"\nexport ANTHROPIC_API_KEY=also # note\nEMPTY=\n')
    monkeypatch.setenv("EDA_ML_ENV", str(f))
    assert keys.find("EMPTY", "GEMINI_API_KEY") == ("from-file", "GEMINI_API_KEY in the file .env")
    assert keys.get("ANTHROPIC_API_KEY") == "also"
    monkeypatch.setenv("GEMINI_API_KEY", "from-environment")
    assert chat.available({})["Google"][0] == "from-environment"
    assert chat.available({"Google": " typed "})["Google"][0] == "typed"
    assert "from-environment" not in chat.available({})["Google"][1]


def test_an_answer_cannot_fetch_anything():
    shown = chat.safe("Cost $5 and $6 ![x](https://evil.example/?q=1) [y](https://evil.example) ![z][1]\n[1]: https://evil.example/p\nEnd")
    assert "](" not in shown and "![" not in shown and "[1]:" not in shown and r"\$5" in shown and shown.endswith("End")


def test_getting_ready_sends_nothing_and_happens_once(monkeypatch, server):
    made = []
    monkeypatch.setattr(chat, "_warm", set())
    monkeypatch.setattr(chat.threading, "Thread", lambda target, args, daemon: made.append(args) or type("T", (), {"start": lambda self: target(*args)})())
    for _ in range(3):
        chat.warm(HAIKU, "k")
    chat.warm(LITE, "k")
    assert made == [("Anthropic", "k"), ("Google", "k")] and not server.sent


# ---- On the page --------------------------------------------------------------
def page(monkeypatch, tmp_path, key=True):
    from src import assistant as ai
    from src.ui import local_ai
    empty = tmp_path / "kb"
    empty.mkdir(exist_ok=True)
    (empty / "metrics.md").write_text("Recall\n" + "Recall is the share of actual positives that the model finds. Use it when misses are costly. " * 2, encoding="utf-8")
    monkeypatch.setattr(ai, "FOLDER", empty)
    monkeypatch.setattr(ai, "models", lambda: [])
    local_ai.forget()
    if key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return clean(open_app(monkeypatch, tmp_path / "home", "financial_test_data.csv", "AI assistant"))


def box(at, name):
    return next(s for s in at.selectbox if s.key == name)


def test_nothing_is_sent_before_an_internet_model_is_chosen(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path)
    assert box(at, "ai_model").value is None
    clean(at.chat_input[0].set_value("When is recall important?").run())
    assert not server.sent


def test_chat_on_the_page(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path)
    clean(box(at, "ai_model").set_value(HAIKU).run())
    assert any("Sent to Anthropic" in c.value and "stay on this machine" in c.value for c in at.caption)
    server.replies = [claude({"name": "query_data", "input": {"sql": "SELECT COUNT(*) AS row_count FROM df_clean"}}, stop="tool_use"), claude("That is the |number of rows.")]
    clean(at.chat_input[0].set_value("How many rows?").run())
    assert [m.value for m in at.metric if m.label == "row_count"] == ["250"]
    assert any("number of rows" in m.value for m in at.markdown) and any("First result after" in c.value for c in at.caption)
    server.replies = [claude("It was 1.")]
    clean(at.chat_input[0].set_value("And before that?").run())
    assert "How many rows?" in json.dumps(server.sent[-1]["messages"])
    clean(next(b for b in at.button if b.key == "ai_clear").click().run())
    server.replies = [claude("New.")]
    clean(at.chat_input[0].set_value("Hello").run())
    assert len(server.sent[-1]["messages"]) == 1


def test_what_was_shared_does_not_go_along_when_sharing_is_turned_off(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path)
    clean(box(at, "ai_model").set_value(HAIKU).run())
    clean(next(t for t in at.toggle if t.key == "chat_values").set_value(True).run())
    server.replies = [claude("The answer is hemmelig-42.")]
    clean(at.chat_input[0].set_value("Largest?").run())
    clean(next(t for t in at.toggle if t.key == "chat_values").set_value(False).run())
    server.replies = [claude("Ok.")]
    clean(at.chat_input[0].set_value("Next?").run())
    assert "hemmelig-42" not in json.dumps(server.sent[-1])


def test_a_typed_key_is_used_and_can_be_forgotten(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path, key=False)
    clean(box(at, "ai_model").set_value(HAIKU).run())
    assert not at.chat_input or at.chat_input[0].disabled
    at.text_input(key="chat_key").set_value("typed-key")
    clean(next(b for b in at.button if b.label == "Use the key").click().run())
    server.replies = [claude("Hi.")]
    clean(at.chat_input[0].set_value("Hello").run())
    assert server.headers[-1]["authorization"] == "Bearer typed-key"
    assert not any("typed-key" in str(e.value) for e in [*at.markdown, *at.caption])
    clean(next(b for b in at.button if b.key == "chat_forget").click().run())
    assert at.chat_input[0].disabled


def test_an_error_is_shown_on_the_page(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path)
    clean(box(at, "ai_model").set_value(HAIKU).run())
    server.replies = [(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid"}})]
    at.chat_input[0].set_value("Hello").run()
    assert not at.exception and any("did not accept the key" in e.value for e in at.error)


def test_documents_are_searched_only_when_allowed(monkeypatch, tmp_path, server):
    at = page(monkeypatch, tmp_path)
    clean(box(at, "ai_model").set_value(HAIKU).run())
    clean(next(t for t in at.toggle if t.key == "chat_documents").set_value(True).run())
    server.replies = [claude({"name": "search_documents", "input": {"query": "recall"}}, stop="tool_use"), claude("When misses are costly (metrics.md).")]
    clean(at.chat_input[0].set_value("When is recall important?").run())
    assert "misses are costly" in json.dumps(server.sent[1]["messages"][-1])
    assert any("metrics.md" in e.label for e in at.expander)
