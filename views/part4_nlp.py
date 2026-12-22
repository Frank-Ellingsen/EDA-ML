"""PART IV: Natural Language Processing (NLP)."""
import streamlit as st

from src.nlp_engine import (
    analyze_lexicon_sentiment,
    build_dtm_matrix,
    run_nmf_topic_modeling,
)
from views.context import AppContext


def render(ctx: AppContext) -> None:
    df_clean = ctx.df_clean
    cat_cols = ctx.cat_cols

    tab_nlp_dtm, tab_nlp_sent, tab_nlp_topic = st.tabs([
        "📝 Document-Term Matrix (DTM)",
        "🎭 Sentiment Analysis",
        "🏷️ Topic Modeling (NMF)"
    ])

    # Find text columns
    text_cols = cat_cols if cat_cols else df_clean.select_dtypes(include=['object']).columns.tolist()

    with tab_nlp_dtm:
        st.subheader("1. Text Vectorization & Document-Term Matrix (DTM)")
        if not text_cols:
            st.warning("Ingen tekstkolonner oppdaget i dette datasettet.")
        else:
            col_t1, col_t2 = st.columns(2)
            selected_text_col = col_t1.selectbox("Velg Tekstkolonne", text_cols, key="nlp_dtm_text_col")
            vec_method = col_t2.radio("Vektoriseringsmetode", ["CountVectorizer (Frekvens)", "TF-IDF Vectorizer"], horizontal=True, key="nlp_vec_method")
            max_features_val = st.slider("Maks antall ord (Max Features)", 10, 100, 20, key="nlp_max_feats")

            if st.button("🚀 Generer Document-Term Matrix", key="btn_run_dtm"):
                with st.spinner("Vektoriserer tekst..."):
                    try:
                        text_series = df_clean[selected_text_col].dropna().astype(str)
                        dtm_df, _vectorizer, fig_terms = build_dtm_matrix(
                            text_series,
                            method="tfidf" if "TF-IDF" in vec_method else "word_count",
                            max_features=max_features_val,
                        )
                        top_words = (
                            dtm_df.sum(axis=0).sort_values(ascending=False)
                            .rename("Score").rename_axis("Term").reset_index()
                        )

                        st.success(f"DTM generert med suksess ({dtm_df.shape[0]} dokumenter, {dtm_df.shape[1]} ord)!")
                        st.write("#### 📊 Topp Frekvente Ord / TF-IDF Vekter")
                        st.dataframe(top_words, width="stretch")
                        st.pyplot(fig_terms)

                        st.write("#### 📄 Preview av Document-Term Matrix (DTM)")
                        st.dataframe(dtm_df.head(15), width="stretch")
                    except Exception as e:
                        st.error(f"Feil under tekstvektorisering: {e}")

    with tab_nlp_sent:
        st.subheader("2. Lexicon & Rule-Based Sentiment Analysis")
        if not text_cols:
            st.warning("Ingen tekstkolonner oppdaget.")
        else:
            selected_sent_col = st.selectbox("Velg Tekstkolonne for Sentimentanalyse", text_cols, key="nlp_sent_text_col")
            if st.button("🚀 Kjøre Sentimentanalyse", key="btn_run_sentiment"):
                with st.spinner("Analyserer tekstsentiment..."):
                    try:
                        text_series = df_clean[selected_sent_col].dropna().astype(str)
                        sent_df, fig_sent = analyze_lexicon_sentiment(text_series)
                        
                        st.success("Sentimentanalyse fullført!")
                        
                        st.write("#### 📊 Sentiment-fordeling")
                        st.dataframe(sent_df['Sentiment'].value_counts().reset_index())
                        st.pyplot(fig_sent)

                        st.write("#### 📄 Resultattabell med Polaritetsscore")
                        st.dataframe(sent_df.head(20), width="stretch")
                    except Exception as e:
                        st.error(f"Feil under sentimentanalyse: {e}")

    with tab_nlp_topic:
        st.subheader("3. Topic Modeling (Non-Negative Matrix Factorization - NMF)")
        if not text_cols:
            st.warning("Ingen tekstkolonner oppdaget.")
        else:
            col_top1, col_top2 = st.columns(2)
            selected_topic_col = col_top1.selectbox("Velg Tekstkolonne for Temaidentifikasjon", text_cols, key="nlp_topic_text_col")
            n_topics_val = col_top2.slider("Antall Temaer (Topics)", 2, 10, 3, key="nlp_n_topics")

            if st.button("🚀 Kjøre Topic Modeling (NMF)", key="btn_run_topic"):
                with st.spinner("Identifiserer gjennomgående temaer i teksten..."):
                    try:
                        text_series = df_clean[selected_topic_col].dropna().astype(str)
                        topics_summary, doc_topics, _nmf, _tfidf = run_nmf_topic_modeling(text_series, n_topics=n_topics_val)

                        st.success(f"Funnet {n_topics_val} gjennomgående temaer!")
                        st.write("#### 🏷️ Ekstraherte Temaer og Nøkkelord")
                        st.dataframe(topics_summary, width="stretch")

                        st.write("#### 📄 Dokumenter med Tildelt Dominerende Tema")
                        st.dataframe(doc_topics.head(20), width="stretch")
                    except Exception as e:
                        st.error(f"Feil under Topic Modeling: {e}")
