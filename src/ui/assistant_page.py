"""PART VIII: questions to the knowledge base and to the open dataset, and the glossary."""
import pandas as pd
import psutil
import streamlit as st

from src import assistant as ai
from src.glossary import TERMS, find, tip

AUTO, KNOWLEDGE, DATA = "Automatisk", "Kunnskapsbasen", "Dataene"


def _files_key():
    return tuple((p.name, ai._stamp(p)) for p in ai.documents())


@st.cache_resource(show_spinner="Leser dokumentene (bare første gang)...", max_entries=1)
def _search(files, vectors):
    index = ai.load_index()
    return ai.Search(ai.usable(index)), index


def _open():
    f = ai._vector_file()
    return _search(_files_key(), f.stat().st_mtime if f.exists() else 0)


def render(df, name):
    ask, words = st.tabs(["💬 Spør", "📖 Ordliste"])
    with words:
        _glossary()
    with ask:
        _ask(df, name)


def _glossary():
    q = st.text_input("Søk i ordlisten", key="ai_glossary", help="Søker i norske og engelske navn og i forklaringene.").casefold()
    rows = [(t, e, o) for t, (e, o) in TERMS.items() if q in f"{t} {e} {o}".casefold()]
    st.dataframe(pd.DataFrame(rows, columns=["Begrep", "Forklaring", "Andre navn"]), hide_index=True, width="stretch", height=560,
                 column_config={"Forklaring": st.column_config.TextColumn(width="large")})


def _ask(df, name):
    st.subheader("AI-assistent", help=tip("RAG"))
    st.caption("Alt kjører lokalt på denne maskinen. Verken dokumentene, dataene eller spørsmålene sendes ut.")
    search, index = _open()
    found = ai.models()
    a, b = st.columns([3, 2])
    where = a.radio("Hvor skal svaret hentes?", [AUTO, KNOWLEDGE, DATA], horizontal=True, key="ai_where",
                    help=f"Automatisk velger dataene når spørsmålet nevner en kolonne eller verdi i {name}, ellers kunnskapsbasen.")
    names = [m for m, _ in found]
    if names:
        best = ai.suggest_model(found, psutil.virtual_memory().available)
        model = b.selectbox("Språkmodell", [None, *names], index=names.index(best) + 1 if best else 0, key="ai_model",
                            format_func=lambda m: "Ingen, vis bare kildene" if m is None else f"{m} ({dict(found)[m] / 1e9:.1f} GB)" + (" – for liten til å svare riktig" if dict(found)[m] < ai.SMALLEST else " – tenker høyt, svært treg" if ai.thinks_aloud(m) else ""),
                            help="Forslaget er den største som får plass i ledig minne nå. Større modeller svarer bedre, men tregere.")
        if best is None and model is None:
            b.caption("For lite ledig minne til en god nok modell. Lukk andre programmer for å få skrevne svar.")
    else:
        model = None
        b.info("Ollama kjører ikke, så du får kildene uten et skrevet svar. Start Ollama for å få svar.")

    question = st.chat_input("Spør om metode, begreper eller tallene dine", key="ai_question")
    log = st.session_state.setdefault("ai_log", [])
    for i, turn in enumerate(log):
        _show(turn, i)
    if question:
        about_data = where == DATA or where == AUTO and ai.is_about_data(question, df)
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            turn = _data(df, name, question, ai.sql_model(found, model)) if about_data else _knowledge(search, question, model)
        log.append(turn)
        del log[:-10]
        st.rerun()
    if not log:
        st.markdown("Prøv for eksempel:\n- *Når bør jeg bruke recall i stedet for precision?*\n- *Hvordan velger jeg antall klynger?*\n"
                    f"- *Hvor mange rader har datasettet {name}?*")
    if log and st.button("Tøm samtalen", key="ai_clear"):
        log.clear()
        st.rerun()
    _status(search, index)


def _knowledge(search, question, model) -> dict:
    found = search.ask(question)
    turn = {"question": question, "sources": found, "answer": "", "note": "", "terms": find(question)[:4]}
    if found.empty:
        turn["answer"] = "Kunnskapsbasen dekker ikke dette, så det er ikke laget noe svar."
    elif model:
        st.caption(f"Leser {len(found)} kilder. Første ord kan ta et halvt minutt på denne maskinen.")
        try:
            text = st.write_stream(ai.chat(model, ai.KNOWLEDGE_RULES, ai.knowledge_prompt(question, found.head(4))))
            turn["answer"] = ai.clean_sources(text, min(4, len(found)))
            turn["note"] = f"Skrevet av {model}. Små modeller kan ta feil: ordlisten og sidene under gjelder."
            if "[" not in turn["answer"]:
                turn["note"] = "Svaret viser ikke til noen kilde. Kontroller det mot sidene under."
        except Exception as e:
            turn["note"] = f"Språkmodellen svarte ikke ({e}). Her er kildene."
    return turn


def _data(df, name, question, model) -> dict:
    turn = {"question": question, "answer": "", "note": ""}
    if not model:
        turn["note"] = "Spørsmål til dataene krever en språkmodell. Velg en over, eller start Ollama hvis listen mangler. Du kan også skrive SQL selv i DuckDB-fanen i PART II."
        return turn
    with st.spinner("Skriver spørring..."):
        try:
            turn["sql"], turn["table"] = ai.ask_data(df, question, model)
            turn["note"] = f"Regnet ut av DuckDB på {len(df):,} rader i {name}. Spørringen er skrevet av {model}. Les den, så ser du hvordan spørsmålet ble tolket."
        except Exception as e:
            turn["note"] = str(e)
    return turn


def _show(turn, i):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("terms"):
            st.markdown("\n".join(f"- **{t}:** {tip(t)}" for t in turn["terms"]))
        if turn["answer"]:
            st.write(turn["answer"])
        if "table" in turn:
            t = turn["table"]
            if t.shape == (1, 1):
                v = t.iloc[0, 0]
                st.metric(str(t.columns[0]), f"{v:,.2f}".removesuffix(".00") if isinstance(v, (int, float)) or hasattr(v, "dtype") and v.dtype.kind in "if" else str(v),
                          help="Regnet ut med spørringen under.")
            else:
                st.dataframe(t, hide_index=True, width="stretch")
            st.code(turn["sql"], language="sql")
        if turn["note"]:
            st.caption(turn["note"])
        for n, s in enumerate(turn.get("sources", pd.DataFrame()).itertuples()):
            with st.expander(f"[{n + 1}] {s.document}" + (f", side {s.page}" if s.page else "")):
                if s.page and st.toggle("Vis siden", key=f"ai_page_{i}_{n}", help="Viser siden slik den ser ut i dokumentet."):
                    picture = ai.page_image(s.document, s.page)
                    if picture is not None:
                        st.image(picture)
                else:
                    st.text(s.text)


def _status(search, index):
    with st.expander("Dokumentene i kunnskapsbasen"):
        if index.empty:
            st.info("Mappen «knowledge base» er tom eller mangler. Legg inn PDF, txt eller md. Ordlisten i appen er søkbar uansett.")
            return
        used = search.pieces.groupby("document").size()
        t = index.groupby("document").agg(Sider=("page", "nunique")).reset_index().rename(columns={"document": "Dokument"})
        t["Søkbare utdrag"] = t.Dokument.map(used).fillna(0).astype(int)
        st.dataframe(t, hide_index=True, width="stretch")
        empty = t.Dokument[t["Søkbare utdrag"] == 0].tolist()
        if empty:
            st.caption(f"{', '.join(empty)} består av bilder uten lesbar tekst og kan ikke søkes i.")
        texts = search.pieces.text
        have = 0 if search.vectors is None else int(search.vectors.any(axis=1).sum())
        st.write(f"**Søk på mening:** {have:,} av {len(texts):,} utdrag er klare. Uten dette søkes det på ord, med ordlisten som bro mellom norsk og engelsk.")
        if have < len(texts):
            n = st.select_slider("Hvor mange utdrag nå?", [50, 200, 500, len(texts) - have], key="ai_batch",
                                 help="Rundt ett sekund per utdrag. Du kan stoppe når som helst og fortsette senere.")
            if st.button("Gjør flere utdrag søkbare på mening", key="btn_ai_vectors"):
                bar = st.progress(0.0, "Lager vektorer...")
                try:
                    ai.build_vectors(texts, bar.progress, most=n)
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
