"""PART VII: from train.csv and test.csv to a file ready for upload."""
import os

import pandas as pd
import streamlit as st

from src import kaggle as kg
from src import viz_style as ft
from src.data_pipeline import run_cleaning_pipeline
from src.glossary import tip
from src.model_pipeline import split_data
from src.ui import monitoring_page

FILES, PRACTICE = "Konkurransefiler", "Øv på datasettet i sidemenyen"


def _pick(col, label, names, words, key, required=True):
    """An upload, or a file in data/. The suggestion comes from the file name, since the content is not read yet."""
    up = col.file_uploader(label, type=["csv", "xlsx", "parquet"], key=f"kg_up_{key}",
                           help={"train": "Filen med fasit.", "test": "Filen uten fasit, som du skal gi svar på.",
                                 "sample": "Valgfri. Viser hvilke kolonner og rader Kaggle venter å få tilbake."}[key])
    if up:
        return monitoring_page.save_upload(up)
    options = ([] if required else [None]) + names
    guess = next((n for n in names if any(w in n.casefold() for w in words)), None)
    name = col.selectbox("eller velg fra data/", options, index=options.index(guess) if guess else (0 if not required else None),
                         key=f"kg_file_{key}", placeholder="Velg fil", help="Filer du har lagt i mappen data/.")
    return os.path.join("data", name) if name else None


def _own_files(names) -> tuple | None:
    st.caption("Last ned filene fra konkurransens Data-side på kaggle.com og legg dem inn her. Appen logger ikke inn på Kaggle og sender ingenting dit.")
    a, b, c = st.columns(3)
    paths = [_pick(a, "train", names, ("train",), "train"), _pick(b, "test", names, ("test",), "test"),
             _pick(c, "sample_submission", names, ("sample", "submission"), "sample", required=False)]
    if not all(paths[:2]):
        st.info("Legg inn train og test for å starte.")
        return None
    if paths[0] == paths[1]:
        st.warning("Train og test er samme fil.")
        return None
    try:
        train, test, sample = (run_cleaning_pipeline(p)[0] if p else None for p in paths)
    except Exception as e:
        st.error(f"Filene kunne ikke leses: {e}")
        return None
    return train, test, sample, None


def _practice(df) -> tuple | None:
    st.caption("En femdel av radene gjemmes som test. Etter innleveringen får du se hva du ville fått på resultatlisten.")
    ok = [c for c in df.columns if df[c].nunique() > 1 and (pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 50)]
    if len(df) < 50 or not ok:
        st.info("Trenger minst 50 rader og en kolonne å forutsi. Velg et annet datasett.")
        return None
    target = st.selectbox("Hva skal forutsies?", ok, index=len(ok) - 1, key="kg_practice_target", help=tip("Målkolonne"))
    d = df.dropna(subset=[target]).reset_index(drop=True)
    d.insert(0, "row_id", d.index)
    train, test, _, answer = split_data(d, d[target], stratify=kg.is_classes(d[target]))
    return train, test.drop(columns=target), None, answer


def render(df, files):
    st.subheader("Kaggle-konkurranser", help="Fra train.csv og test.csv til en ferdig fil å laste opp.")
    source = st.radio("Datakilde", [FILES, PRACTICE], horizontal=True, key="kg_source",
                      help="Bruk filene fra en ekte konkurranse, eller øv på et datasett du har fra før.")
    got = _own_files(files) if source == FILES else _practice(df)
    if not got:
        return
    train, test, sample, answer = got
    role = kg.roles(train, test, sample)
    if not role["options"]:
        st.error("Alle kolonnene i train finnes også i test, så det er ikke noe å forutsi. Sjekk at filene ikke er byttet om.")
        return

    st.markdown("#### 1. Oppgaven", help="Lest ut av filene. Rett opp hvis noe er feil.")
    a, b, c = st.columns(3)
    target = a.selectbox("Mål", role["options"], index=role["options"].index(role["target"]), key="kg_target",
                         help="Kolonner som finnes i train, men ikke i test.")
    shared = [c for c in train.columns if c in test.columns]
    ids = [None, *shared]
    id_col = b.selectbox("ID-kolonne", ids, index=ids.index(role["id"]) if role["id"] in ids else 0, format_func=lambda c: "Ingen" if c is None else str(c), key="kg_id",
                         help="Skiller testradene fra hverandre og må med i innleveringen.")
    kind = kg.CLASSES if kg.is_classes(train[target]) else kg.REGRESSION
    metrics = list(kind) + [m for m in kg.CLASSES | kg.REGRESSION if m not in kind and (
        kind is kg.CLASSES and pd.api.types.is_numeric_dtype(train[target]) or kind is kg.REGRESSION and train[target].nunique() <= 50)]
    metric = c.selectbox("Konkurransens mål", metrics, key=f"kg_metric_{target}",
                         help="Står under Evaluation på konkurransesiden. Velg det samme, ellers trener du mot feil mål. "
                              + " ".join(f"{t}: {tip(t)}" for t in ("RMSLE", "Log loss")))
    m = st.columns(4)
    m[0].metric("Rader i train", f"{len(train):,}", help=tip("Rader"))
    m[1].metric("Rader i test", f"{len(test):,}", help="Så mange svar skal du levere.")
    m[2].metric("Felles kolonner", len(shared), help="Bare kolonner som finnes i begge filer, kan brukes.")
    m[3].metric("Ulike målverdier", f"{train[target].nunique():,}", help="Få verdier behandles som klasser, mange som beløp.")

    st.markdown("#### 2. Modellene", help="Alle modeller valideres på de samme delene av train.")
    options = [c for c in shared if c != id_col]
    picked = st.multiselect("Forklaringsvariabler", options, default=kg.default_features(train, test, target, id_col),
                            key=f"kg_features_{target}_{len(train)}", help=tip("Forklaringsvariabel") + " ID-er og fritekst er utelatt fra forslaget.")
    a, b, c = st.columns(3)
    models = a.multiselect("Modeller", list(kg.MODELS), default=list(kg.MODELS), key="kg_models", help=tip("Ensemble"))
    folds = b.slider("Antall deler i kryssvalideringen", 3, 10, 5, key="kg_folds", help=tip("Kryssvalidering"))
    group = c.selectbox("Hold rader samlet etter (valgfritt)", [None, *options], format_func=lambda c: "Nei" if c is None else str(c), key="kg_group",
                        help="Velg for eksempel kunde når samme kunde har flere rader. Ellers blir valideringen for optimistisk.")
    moved = kg.shift(train, test, picked)
    if len(moved):
        with st.expander(f"⚠️ {len(moved)} forskjeller mellom train og test"):
            st.dataframe(moved, hide_index=True, width="stretch")
            st.caption("Modellen kan treffe dårligere på Kaggle enn i valideringen. Prøv uten disse kolonnene.")

    setup = (source, target, id_col, metric, tuple(picked), tuple(models), folds, group, int(pd.util.hash_pandas_object(train).sum()),
             int(pd.util.hash_pandas_object(test).sum()))
    if st.button("🏁 Tren og valider", key="btn_run_kaggle", disabled=not (picked and models)):
        bar = st.progress(0.0, "Trener...")
        try:
            result = kg.compete(train, test, target, picked, metric, folds, tuple(models), group, bar.progress)
            st.session_state["kg_result"] = setup, result
            st.session_state.setdefault("kg_log", []).append({
                "Mål": target, "Måltall": metric, "Beste modell": result["best"], "Validering": result["table"][metric][0], "Variabler": len(picked)})
        except Exception as e:
            st.session_state.pop("kg_result", None)
            st.error(f"Treningen stoppet: {e}")
        bar.empty()
    kept = st.session_state.get("kg_result")
    if not kept or kept[0] != setup:
        return
    _result(kept[1], train, test, sample, answer, id_col, metric)


def _result(r, train, test, sample, answer, id_col, metric):
    t = r["table"]
    gain = (t[metric][0] - r["baseline"]) * (1 if r["higher"] else -1)
    text = f"**{r['best']}** er best med {metric} {t[metric][0]:.4f}. Den enkleste gjetningen gir {r['baseline']:.4f}."
    (st.success if gain > 0 else st.warning)(text + ("" if gain > 0 else " Modellene har ikke lært noe nyttig."))
    if len(t) > 1 and abs(t[metric][0] - t[metric][1]) < t["Spredning mellom delene"][0]:
        st.caption("Forskjellen til neste modell er mindre enn spredningen mellom delene, så rekkefølgen er usikker.")
    left, right = st.columns([2, 3])
    left.dataframe(t.style.format({metric: "{:.4f}", "Spredning mellom delene": "{:.4f}"}), hide_index=True, width="stretch")
    right.pyplot(ft.ranked_barh(t.set_index("Modell")[metric], title=f"{metric} i kryssvalideringen",
                                subtitle=("Høyere" if r["higher"] else "Lavere") + " er bedre", xlabel=metric, fmt="{:.4f}", top_n=None,
                                highlight=r["best"]))

    st.markdown("#### 3. Innleveringen", help="Kontrollert mot eksempelfilen når du har lagt den inn.")
    a, b = st.columns(2)
    model = a.selectbox("Modell som leveres", list(t.Modell), key="kg_submit_model", help="Den beste i valideringen står først.")
    proba = False
    if r["labels"]:
        proba = b.radio("Lever", ["Klasser", "Sannsynligheter"], index=int(metric in ("ROC-AUC", "Log loss")), horizontal=True, key=f"kg_proba_{metric}",
                        help="ROC-AUC og log loss krever sannsynligheter. Accuracy og F1 krever klasser.") == "Sannsynligheter"
    sub = kg.submission(r, model, test, id_col, sample, proba)
    wrong = kg.problems(sub, sample)
    if wrong:
        st.warning("Filen passer ikke med eksempelfilen: " + "; ".join(wrong) + ".")
    elif sample is not None:
        st.success("Kolonner, rader og ID-er stemmer med eksempelfilen.")
    else:
        st.caption("Legg inn sample_submission.csv for å få filen kontrollert mot det Kaggle venter.")
    st.dataframe(sub.head(10), hide_index=True, width="stretch")
    st.download_button("📥 Last ned submission.csv", sub.to_csv(index=False).encode("utf-8"), "submission.csv", "text/csv", key="dl_kaggle")
    if answer is not None:
        score = kg._score(metric, answer, r["out"][model], r["labels"])
        st.metric(f"Resultat på de gjemte radene ({metric})", f"{score:.4f}", delta=f"{score - t.set_index('Modell')[metric][model]:+.4f} mot valideringen",
                  delta_color="normal" if r["higher"] else "inverse", help=tip("Leaderboard"))
    if len(st.session_state.get("kg_log", [])) > 1:
        st.markdown("#### Forsøkene dine i denne økten", help="Endre én ting om gangen, så ser du hva som hjelper.")
        st.dataframe(pd.DataFrame(st.session_state["kg_log"]).iloc[::-1], hide_index=True, width="stretch")
