"""Text analysis tabs: mood, topics, predict a label from text, and find similar texts."""
import pandas as pd
import streamlit as st

from src import mood
from src import nlp_engine as nlp
from src import text_models as tm
from src.glossary import tip
from src.ui import navigation, prepare_page
from src.ui.cache import table_key


def _run(name: str, basis: tuple, pressed: bool, work) -> object:
    """The result of `work`, kept while the choices and the text are the same, so it stays when another button is pressed. None before it has run."""
    if pressed:
        st.session_state.pop(name, None)
        with st.spinner("Reading the texts ..."):
            try:
                st.session_state[name] = (basis, work())
            except ValueError as e:
                st.warning(str(e))
    kept = st.session_state.get(name)
    return kept[1] if kept and kept[0] == basis else None


def _as_column(df, values: pd.Series, text, path: str, name: str, key: str) -> None:
    """The result as a column on all the pages, and as the target of a model when wanted."""
    number = pd.api.types.is_numeric_dtype(values)
    own = prepare_page.labels(path, prepare_page.TEXT_FROM)
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    typed = a.text_input("Name of the new column", value=name[:40], key=f"label_name_{key}_{text}", max_chars=40, help=tip("label_name")).strip() or name[:40]
    taken = typed in df.columns and typed not in own

    def add(train: bool):
        prepare_page.add_label(path, typed, df, values, [text], prepare_page.TEXT_FROM)
        if train:
            st.session_state["ml_reg_target" if number else "ml_cls_target"] = typed
            navigation.open_tab("open_ml", "📈 Supervised Regression" if number else "🎯 Supervised Classification")
            navigation.go("Machine learning")
        st.session_state["label_said"] = f"“{typed}” is the target now." if train else f"“{typed}” is now a column on all the pages."
    useful = values.nunique() > 1
    b.button("Add the column", key=f"btn_label_{key}", disabled=taken or not useful, on_click=add, args=(False,), width="stretch", help=tip("btn_label"))
    b.button("Add it and train a model on it", key=f"btn_label_train_{key}", type="primary", disabled=taken or not useful, on_click=add, args=(True,), width="stretch", help=tip("btn_label_text_train"))
    if taken:
        st.warning(f"{typed} is already a column in the file. Choose another name.")
    if not useful:
        st.caption("All the rows have the same value or none, so the column would tell nothing.")
    if empty := len(df) - int(values.notna().sum()):
        st.caption(f"{empty:,} of {len(df):,} rows get an empty value, because " + ("no word in the text is in the word list." if number else "the text has none of the words in the topics.") + " Rows without text are empty too.")
    _in_use(df, path, key)


def _in_use(df, path: str, key: str) -> None:
    """The columns made from text, each with a button to remove it, and the whole table as a file."""
    own = prepare_page.labels(path, prepare_page.TEXT_FROM)
    for i, x in enumerate(own):
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.write(f"**{x}** is in use, made from {', '.join(map(str, own[x]))}.")
        b.button("Remove", key=f"btn_label_remove_{key}_{i}", on_click=prepare_page.remove_label, args=(path, x), help=tip("btn_prepare_bin_remove"))
    if own:
        st.download_button("📥 Download the data with the new columns (.csv)", lambda: df.to_csv(index=False).encode("utf-8-sig"), "data_with_text_columns.csv", "text/csv",
                           key=f"dl_text_columns_{key}", help=tip("dl_text_columns"))


def _mood(df, text, path: str, listed: bool) -> None:
    """Free words, and the rows that fit each of them best. `listed`: the columns in use are already shown above."""
    st.markdown("#### 🔎 Find texts by mood or content", help=tip("H: 🔎 Find texts"))
    wanted = mood.phrases(st.text_input("Words or phrases, with commas between", key=f"mood_words_{text}", placeholder="dark, feelgood", help=tip("mood_words")))
    if not wanted:
        if not listed:
            _in_use(df, path, "mood")
        return
    texts = df[text].dropna().astype(str)
    texts = texts[texts.str.strip() != ""]
    found = {p: mood.phrase_vector(p) for p in wanted}
    scores = {}
    if any(v is None for v in found.values()):
        st.info("These are texts that share words with yours, not meaning. To match on meaning, start Ollama and run “ollama pull nomic-embed-text”.")
        for p in wanted:
            try:
                got = tm.similar(texts, p, len(texts))
            except ValueError as e:
                st.warning(str(e))
                return
            scores[p] = got["Similarity"].reindex(texts.index).fillna(0.0)
    else:
        have = mood.vectors(texts)
        left = texts.drop(have.index)
        if len(left):
            a, b = st.columns([3, 2], vertical_alignment="bottom")
            n = len(left) if len(left) <= 50 else a.slider("How many more texts to read", 50, len(left), min(500, len(left)), key=f"mood_rows_{text}_{len(left)}", help=tip("mood_rows"))
            minutes = n * mood.SECONDS / 60
            if b.button(f"Read {n:,} texts (about {minutes:.0f} min)" if minutes >= 1 else f"Read {n:,} texts (under a minute)", key="btn_mood_read", type="primary", help=tip("btn_mood_read")):
                bar = st.progress(0.0, "Reading the texts ...")
                try:
                    mood.read(left.sample(n, random_state=42), lambda x: bar.progress(x, "Reading the texts ..."))
                except ValueError as e:
                    st.warning(str(e))
                else:
                    st.rerun()
                have = mood.vectors(texts)
        if have.empty:
            st.caption("The texts are read once. After that, every search is quick.")
            return
        st.caption(f"{'All' if len(have) == len(texts) else 'Searched'} {len(have):,} of {len(texts):,} texts. The matches are suggestions: read them before you rely on them. Broad moods, such as dark, are harder than clear ones, such as scary.")
        scores = {p: mood.match(have, v) for p, v in found.items()}
    for p, score in scores.items():
        st.markdown(f"**Top {mood.TOP} for “{p}”**")
        hits = mood.best(df, score[score > 0])
        if hits.empty:
            st.caption("No texts have words in common with this.")
            continue
        st.dataframe(hits, hide_index=True, width="stretch")
        st.caption(f"A typical text in this file has a match of {score.median():.2f}.")
    names = {p: f"Match: {p}"[:40] for p in scores}
    own = prepare_page.labels(path, prepare_page.TEXT_FROM)
    taken = [x for x in names.values() if x in df.columns and x not in own]

    def add():
        for p, score in scores.items():
            prepare_page.add_label(path, names[p], df, score, [text], prepare_page.TEXT_FROM)
        st.session_state["label_said"] = f"{', '.join(f'“{x}”' for x in names.values())} {'is now a column' if len(names) == 1 else 'are now columns'} on all the pages."
    st.button("Add the matches as columns" if len(names) > 1 else "Add the match as a column", key="btn_mood_add", disabled=bool(taken), on_click=add, help=tip("btn_mood_add"))
    if taken:
        st.warning(f"{', '.join(taken)} is already a column in the file. Use other words.")
    if not listed:
        _in_use(df, path, "mood")


def _said() -> None:
    if said := st.session_state.pop("label_said", None):
        st.success(said)


def render_sentiment(df, text_cols, path: str) -> None:
    st.subheader("2. Sentiment Analysis (VADER)", help=tip("Sentiment"))
    if not text_cols:
        st.warning("No text columns found.")
        return
    _said()
    text = st.selectbox("Choose text column for sentiment analysis", text_cols, key="nlp_sent_text_col", help=tip("Sentiment"))
    pressed = st.button("🚀 Run sentiment analysis", key="btn_run_sentiment", type="primary", help=tip("btn_run_sentiment"))
    got = _run("nlp_sent_kept", (path, text, table_key(df[[text]])), pressed, lambda: nlp.analyze_lexicon_sentiment(df[text]))
    if got is None:
        _mood(df, text, path, False)
        return
    found, fig = got
    score = nlp.sentiment_column(found)
    covered = score.notna().mean()
    if pressed:
        st.success("Sentiment analysis finished!")
    (st.warning if covered < 0.5 else st.caption)(
        f"{covered:.0%} of the texts contain words that VADER knows. "
        "The rest are shown as neutral because the words are unknown, not because the text is neutral." + (" VADER only reads English." if covered < 0.5 else ""))
    st.pyplot(fig)
    st.write("#### 📊 Sentiment distribution")
    st.dataframe(found["Sentiment"].value_counts().reset_index())
    st.write("#### 📄 Results with polarity score")
    st.dataframe(found.head(20), width="stretch")
    st.markdown("#### 🏷️ Use the sentiment in further analysis", help=tip("H: 🏷️ Use the sentiment"))
    _as_column(df, score, text, path, f"Sentiment of {text}", "sentiment")
    _mood(df, text, path, True)


def render_topics(df, text_cols, path: str) -> None:
    st.subheader("3. Topic Modeling (Non-Negative Matrix Factorization - NMF)", help=tip("Topic model"))
    if not text_cols:
        st.warning("No text columns found.")
        return
    a, b = st.columns(2)
    text = a.selectbox("Choose text column for finding topics", text_cols, key="nlp_topic_text_col", help=tip("Topic model"))
    n = b.slider("Number of topics", 2, 10, 3, key="nlp_n_topics", help=tip("nlp_n_topics"))
    pressed = st.button("🚀 Run topic modeling (NMF)", key="btn_run_topic", type="primary", help=tip("btn_run_topic"))
    got = _run("nlp_topic_kept", (path, text, n, table_key(df[[text]])), pressed, lambda: nlp.run_nmf_topic_modeling(df[text], n_topics=n)[:2])
    if got is None:
        return
    topics, docs = got
    if pressed:
        st.success(f"Found {n} recurring topics!")
    st.write("#### 🏷️ Topics and their key words")
    st.dataframe(topics, width="stretch")
    st.write("#### 📄 Documents with their main topic")
    st.dataframe(docs.head(20), width="stretch")
    st.markdown("#### 🏷️ Use the topics in further analysis", help=tip("H: 🏷️ Use the topics"))
    _as_column(df, nlp.topic_column(topics, docs), text, path, f"Topic of {text}", "topic")


def render_classify(df, text_cols):
    st.subheader("4. Text classification", help="Learns which words belong to each class, such as topic or rating.")
    if not text_cols:
        st.warning("No text columns found.")
        return
    a, b, c = st.columns(3)
    text = a.selectbox("Text column", text_cols, key="nlp_cls_text", help="The text the model should read.")
    labels = tm.label_columns(df, text)
    if not labels:
        st.info(f"Found no column with 2 to {tm.MAX_CLASSES} classes to predict. Without known answers you can use topic modeling or similar texts.")
        return
    label = b.selectbox("Class to predict", labels, key="nlp_cls_label", help=tip("Target column"))
    model = c.selectbox("Model", list(tm.MODELS), key="nlp_cls_model", help=f"Naive Bayes: {tip('Naive Bayes')}\n\nLogistic regression: "
                        f"{tip('Logistic regression')} Rare classes get more weight.")
    if st.button("🚀 Train text model", key="btn_run_text_cls", type="primary", help=tip("btn_run_text_cls")):
        try:
            with st.spinner("Training ..."):
                r = tm.classify(df, text, label, model)
        except ValueError as e:
            st.warning(str(e))
            return
        m = st.columns(3)
        m[0].metric("Accuracy", f"{r['accuracy']:.3f}", help=tip("Accuracy"))
        m[1].metric("Most common class", f"{r['baseline']:.3f}", help="Accuracy if you always guess the most common class. The model must beat this.")
        m[2].metric("F1 (macro)", f"{r['f1']:.3f}", help=tip("F1") + " All classes count equally.")
        if r["accuracy"] <= r["baseline"] + 0.02:
            st.warning("The model is hardly better than guessing the most common class. The text says little about this column.")
        left, right = st.columns(2)
        left.pyplot(r["fig"])
        right.dataframe(r["words"], hide_index=True, width="stretch")
        st.markdown("#### Texts the model got wrong", help="Read some of them. Wrong labels and mixed texts are common causes.")
        st.dataframe(r["wrong"].head(20), hide_index=True, width="stretch")


def render_similar(df, text_cols):
    st.subheader("5. Similar texts", help=tip("Cosine similarity"))
    if not text_cols:
        st.warning("No text columns found.")
        return
    text = st.selectbox("Text column", text_cols, key="nlp_sim_text", help="The column to search.")
    query = st.text_area("Find texts similar to", str(df[text].dropna().iloc[0])[:500], key=f"nlp_sim_query_{text}",
                         help="Write your own words, or paste a text. The hits share distinctive words, not necessarily meaning.")
    try:
        found = tm.similar(df[text], query)
    except ValueError as e:
        st.warning(str(e))
        return
    if found.empty:
        st.info("No texts have words in common with the search.")
    else:
        st.dataframe(found, width="stretch", column_config={"Similarity": st.column_config.ProgressColumn(help=tip("Cosine similarity"), min_value=0, max_value=1)})
