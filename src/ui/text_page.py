"""PART IV tabs: predict a label from text, and find similar texts."""
import streamlit as st

from src import text_models as tm
from src.glossary import tip


def render_classify(df, text_cols):
    st.subheader("4. Tekstklassifisering", help="Lærer hvilke ord som hører til hver klasse, for eksempel tema eller vurdering.")
    if not text_cols:
        st.warning("Ingen tekstkolonner oppdaget.")
        return
    a, b, c = st.columns(3)
    text = a.selectbox("Tekstkolonne", text_cols, key="nlp_cls_text", help="Teksten modellen skal lese.")
    labels = tm.label_columns(df, text)
    if not labels:
        st.info(f"Fant ingen kolonne med 2 til {tm.MAX_CLASSES} klasser å forutsi. Uten fasit kan du bruke temamodell eller lignende tekster.")
        return
    label = b.selectbox("Klasse som skal forutsies", labels, key="nlp_cls_label", help=tip("Målkolonne"))
    model = c.selectbox("Modell", list(tm.MODELS), key="nlp_cls_model", help=f"Naiv Bayes: {tip('Naiv Bayes')}\n\nLogistisk regresjon: "
                        f"{tip('Logistisk regresjon')} Sjeldne klasser får større vekt.")
    if st.button("🚀 Tren tekstmodell", key="btn_run_text_cls"):
        try:
            with st.spinner("Trener..."):
                r = tm.classify(df, text, label, model)
        except ValueError as e:
            st.warning(str(e))
            return
        m = st.columns(3)
        m[0].metric("Accuracy", f"{r['accuracy']:.3f}", help=tip("Accuracy"))
        m[1].metric("Vanligste klasse", f"{r['baseline']:.3f}", help="Accuracy om du alltid gjetter den vanligste klassen. Modellen må slå dette.")
        m[2].metric("F1 (macro)", f"{r['f1']:.3f}", help=tip("F1") + " Alle klasser teller likt.")
        if r["accuracy"] <= r["baseline"] + 0.02:
            st.warning("Modellen er knapt bedre enn å gjette den vanligste klassen. Teksten sier lite om denne kolonnen.")
        left, right = st.columns(2)
        left.pyplot(r["fig"])
        right.dataframe(r["words"], hide_index=True, width="stretch")
        st.markdown("#### Tekster modellen bommet på", help="Les noen av dem. Feil fasit og blandede tekster er vanlige årsaker.")
        st.dataframe(r["wrong"].head(20), hide_index=True, width="stretch")


def render_similar(df, text_cols):
    st.subheader("5. Lignende tekster", help=tip("Cosinuslikhet"))
    if not text_cols:
        st.warning("Ingen tekstkolonner oppdaget.")
        return
    text = st.selectbox("Tekstkolonne", text_cols, key="nlp_sim_text", help="Kolonnen det letes i.")
    query = st.text_area("Finn tekster som ligner på", str(df[text].dropna().iloc[0])[:500], key=f"nlp_sim_query_{text}",
                         help="Skriv egne ord, eller lim inn en tekst. Treffene deler særpregede ord, ikke nødvendigvis mening.")
    try:
        found = tm.similar(df[text], query)
    except ValueError as e:
        st.warning(str(e))
        return
    if found.empty:
        st.info("Ingen tekster har ord til felles med søket.")
    else:
        st.dataframe(found, width="stretch", column_config={"Likhet": st.column_config.ProgressColumn(help=tip("Cosinuslikhet"), min_value=0, max_value=1)})
