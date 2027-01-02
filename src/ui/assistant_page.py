"""Questions to the knowledge base and to the open dataset, and the glossary."""
import re

import pandas as pd
import psutil
import streamlit as st

from src import assistant as ai
from src import missing
from src.chat import safe
from src.glossary import TERMS, find, tip
from src.ui import chat_page, local_ai
from src.ui.cache import cache_resource

AUTO, KNOWLEDGE, DATA = "Automatic", "Knowledge base", "My data"


def _files_key():
    return tuple((p.name, ai._stamp(p)) for p in ai.documents())


@cache_resource(show_spinner="Reading the documents (first time only)...", max_entries=1)
def _search(files, vectors):
    index = ai.load_index()
    return ai.Search(ai.usable(index)), index


def _open():
    f = ai._vector_file()
    return _search(_files_key(), f.stat().st_mtime if f.exists() else 0)


def render_glossary():
    """All the terms, for reading and searching."""
    q = st.text_input("Search the glossary", key="ai_glossary", help="Searches names in English and Norwegian, and the explanations.").casefold()
    rows = [(t, e, o) for t, (e, o) in sorted(TERMS.items(), key=lambda x: x[0].casefold()) if q in f"{t} {e} {o}".casefold()]
    st.dataframe(pd.DataFrame(rows, columns=["Term", "Explanation", "Other names"]), hide_index=True, width="stretch", height=560,
                 column_config={"Explanation": st.column_config.TextColumn(width="large")})


def pick_model(place, found: list, key: str, without: str = "you get the sources without a written answer", online: dict | None = None):
    """Lets the user choose a language model. None when there is none, or none is wanted. `online` holds models on the internet, which are never suggested."""
    names, online = [m for m, _ in found], online or {}
    if not names and not online:
        place.info(f"Ollama is not running, so {without}. Start Ollama to get answers from a language model.")
        return None
    best = ai.suggest_model(found, psutil.virtual_memory().available, local_ai.loaded())
    model = place.selectbox("Language model", [None, *names, *online], index=names.index(best) + 1 if best else 0, key=key,
                            format_func=lambda m: "None" if m is None else online[m] if m in online else f"{m} ({dict(found)[m] / 1e9:.1f} GB)" + (" – too small to answer correctly" if dict(found)[m] < ai.SMALLEST else " – thinks out loud, very slow" if ai.thinks_aloud(m) else ""),
                            help="The suggestion is a model that is already in memory, or else the largest that fits in free memory now. Larger models answer better, but slower."
                                 + (" The models on the internet answer fast on any machine, but need a key and get what is listed when you choose one." if online else ""))
    if not names and model is None:
        place.caption(f"Ollama is not running, so {without}. Start Ollama, or choose a model on the internet.")
    elif best is None and model is None:
        place.caption("Too little free memory for a good enough model. Close other programs to get written answers.")
    return model


def render(df, name):
    """`df` is None when no dataset is open. Questions then go to the documents."""
    search, index = _open()
    top = st.empty()
    found = local_ai.models()
    a, b = st.columns([3, 2])
    model = pick_model(b, found, "ai_model", online=chat_page.models())
    online = model in chat_page.models()
    top.caption("The model you have chosen is on the internet. What is sent is listed below." if online else "Everything runs locally on this machine. The documents, the data and your questions are not sent anywhere.")
    if online:
        with a:
            key, share = chat_page.controls(model, df)
    where = AUTO if online else a.radio("Where should the answer come from?", [AUTO, KNOWLEDGE, DATA] if df is not None else [KNOWLEDGE], horizontal=True, key="ai_where",
                    help=f"Automatic uses the data when the question mentions a column or value in {name or 'the open file'}, otherwise the knowledge base.")

    question = st.chat_input("Ask about methods, terms or your numbers", key="ai_question", disabled=online and not key)
    log = st.session_state.setdefault("ai_log", [])
    for i, turn in enumerate(log):
        _show(turn, i)
    if question and online:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            turn = chat_page.answer(df, name, question, model, key, share, search.ask, log)
    elif question:
        about_data = df is not None and (where == DATA or where == AUTO and ai.is_about_data(question, df))
        about_missing = df is not None and where != KNOWLEDGE and missing.is_asked(question)
        about_data = about_data or about_missing
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            turn = _missing(df, name, question) if about_missing else _data(df, name, question, ai.sql_model(found, model)) if about_data else _knowledge(search, question, model)
    if question:
        log.append(turn)
        del log[:-10]
        st.rerun()
    if not log:
        st.markdown("Try for example:\n- *When should I use recall instead of precision?*\n- *How do I choose the number of clusters?*\n"
                    + (f"- *How many rows are there in the dataset {name}?*\n- *Should I impute or delete the missing values?*" if df is not None else ""))
    if log and st.button("Clear the conversation", key="ai_clear", help=tip("ai_clear")):
        log.clear()
        chat_page.clear()
        st.rerun()
    _status(search, index)


def _knowledge(search, question, model) -> dict:
    found = search.ask(question)
    turn = {"question": question, "sources": found, "answer": "", "note": "", "terms": find(question)[:4]}
    if found.empty:
        turn["answer"] = "The knowledge base does not cover this, so no answer was written."
    elif model:
        st.caption(f"Reading {len(found)} sources. The first words can take half a minute on this machine.")
        try:
            text = st.write_stream(ai.chat(model, ai.KNOWLEDGE_RULES, ai.knowledge_prompt(question, found.head(4))))
            turn["answer"] = ai.clean_sources(text, min(4, len(found)))
            turn["note"] = f"Written by {model}. Small models can be wrong: the glossary and the pages below are what counts."
            if "[" not in turn["answer"]:
                turn["note"] = "The answer does not refer to any source. Check it against the pages below."
        except Exception as e:
            local_ai.failed()
            turn["note"] = f"The language model did not answer ({e}). Here are the sources."
    return turn


def _missing(df, name, question) -> dict:
    """Delete or impute: the same advice as under Data quality. About one column when the question names it."""
    from src.ui.quality_page import advice
    found = advice(df)[0]
    named = [c for c in found.Column if re.search(rf"(?<!\w){re.escape(str(c))}(?!\w)", question, re.I)]
    text = missing.summary(df, found[found.Column.isin(named)] if named else found)
    if done := st.session_state.get("missing_done"):
        text = f"Already handled under Data quality: {done}.\n\n{text}"
    return {"question": question, "answer": text, "note": f"Worked out by rules from the values in {name}, not by a language model. {missing.CAUTION}"}


def _data(df, name, question, model) -> dict:
    turn = {"question": question, "answer": "", "note": ""}
    if not model:
        turn["note"] = "Questions about the data need a language model. Choose one above, or start Ollama if the list is missing. You can also write SQL yourself under Explore data, in the DuckDB tab."
        return turn
    with st.spinner("Writing the query..."):
        try:
            turn["sql"], turn["table"] = ai.ask_data(df, question, model)
            turn["note"] = f"Calculated by DuckDB on {len(df):,} rows in {name}. The query was written by {model}. Read it to see how the question was understood."
        except Exception as e:
            turn["note"] = str(e)
    return turn


def _table(sql: str, t: pd.DataFrame):
    if t.shape == (1, 1):
        v = t.iloc[0, 0]
        st.metric(str(t.columns[0]), f"{v:,.2f}".removesuffix(".00") if isinstance(v, (int, float)) or hasattr(v, "dtype") and v.dtype.kind in "if" else str(v),
                  help="Calculated with the query below.")
    else:
        st.dataframe(t, hide_index=True, width="stretch")
    st.code(sql, language="sql")


def _show(turn, i):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("terms"):
            st.markdown("\n".join(f"- **{t}:** {tip(t)}" for t in turn["terms"]))
        if turn["answer"]:
            st.write(safe(turn["answer"]) if "share" in turn else turn["answer"])
        if turn.get("error"):
            st.error(turn["error"])
        if "table" in turn:
            _table(turn["sql"], turn["table"])
        for kind, text, found in turn.get("shown", []):
            if kind == "table":
                _table(text, found)
        if turn["note"]:
            st.caption(turn["note"])
        sources = [turn["sources"]] if "sources" in turn else [f for kind, _, f in turn.get("shown", []) if kind == "sources"]
        for n, s in enumerate(s for f in sources for s in f.itertuples()):
            with st.expander(f"[{n + 1}] {s.document}" + (f", page {s.page}" if s.page else "")):
                if s.page and st.toggle("Show the page", key=f"ai_page_{i}_{n}", help="Shows the page as it looks in the document."):
                    picture = ai.page_image(s.document, s.page)
                    if picture is not None:
                        st.image(picture)
                else:
                    st.text(s.text)


def _status(search, index):
    with st.expander("Documents in the knowledge base"):
        if index.empty:
            st.info("The folder “knowledge base” is empty or missing. Add PDF, txt or md files. The app's glossary can be searched anyway.")
            return
        used = search.pieces.groupby("document", observed=True).size()
        t = index.groupby("document", observed=True).agg(Pages=("page", "nunique")).reset_index().rename(columns={"document": "Document"})
        t["Searchable excerpts"] = t.Document.map(used).fillna(0).astype(int)
        st.dataframe(t, hide_index=True, width="stretch")
        empty = t.Document[t["Searchable excerpts"] == 0].tolist()
        if empty:
            st.caption(f"{', '.join(empty)} consist of images without readable text and cannot be searched.")
        texts = search.pieces.text
        have = 0 if search.vectors is None else int(search.vectors.any(axis=1).sum())
        st.write(f"**Search by meaning:** {have:,} of {len(texts):,} excerpts are ready. Without this, the search uses words, with the glossary as a bridge between Norwegian and English.")
        if have < len(texts):
            n = st.select_slider("How many excerpts now?", [50, 200, 500, len(texts) - have], key="ai_batch",
                                 help="About one second per excerpt. You can stop at any time and continue later.")
            if st.button("Make more excerpts searchable by meaning", key="btn_ai_vectors", help=tip("btn_ai_vectors")):
                bar = st.progress(0.0, "Making vectors...")
                try:
                    ai.build_vectors(texts, bar.progress, most=n)
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
