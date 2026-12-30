"""Text analysis tabs: predict a label from text, and find similar texts."""
import streamlit as st

from src import text_models as tm
from src.glossary import tip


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
    if st.button("🚀 Train text model", key="btn_run_text_cls", help=tip("btn_run_text_cls")):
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
