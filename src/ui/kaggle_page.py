"""Kaggle: from train.csv and test.csv to a file ready for upload."""
import os

import pandas as pd
import streamlit as st

from src import kaggle as kg
from src import viz_style as ft
from src.data_pipeline import run_cleaning_pipeline
from src.glossary import tip
from src.ui.tables import headings
from src.model_pipeline import split_data
from src.ui import monitoring_page

FILES, PRACTICE = "Competition files", "Practise on the dataset in the side menu"


def _pick(col, label, names, words, key, required=True):
    """An upload, or a file in data/. The suggestion comes from the file name, since the content is not read yet."""
    up = col.file_uploader(label, type=["csv", "xlsx", "xlsm", "parquet"], key=f"kg_up_{key}",
                           help={"train": "The file with the answers.", "test": "The file without answers, which you should predict.",
                                 "sample": "Optional. Shows which columns and rows Kaggle expects back."}[key])
    if up:
        return monitoring_page.save_upload(up)
    options = ([] if required else [None]) + names
    guess = next((n for n in names if any(w in n.casefold() for w in words)), None)
    name = col.selectbox("or choose from data/", options, index=options.index(guess) if guess else (0 if not required else None),
                         key=f"kg_file_{key}", placeholder="Choose file", help="Files you have put in the data/ folder.")
    return os.path.join("data", name) if name else None


def _own_files(names) -> tuple | None:
    st.caption("Download the files from the competition's Data page on kaggle.com and add them here. The app does not log in to Kaggle and sends nothing there.")
    a, b, c = st.columns(3)
    paths = [_pick(a, "train", names, ("train",), "train"), _pick(b, "test", names, ("test",), "test"),
             _pick(c, "sample_submission", names, ("sample", "submission"), "sample", required=False)]
    if not all(paths[:2]):
        st.info("Add train and test to start.")
        return None
    if paths[0] == paths[1]:
        st.warning("Train and test are the same file.")
        return None
    try:
        train, test, sample = (run_cleaning_pipeline(p)[0] if p else None for p in paths)
    except Exception as e:
        st.error(f"The files could not be read: {e}")
        return None
    return train, test, sample, None


def _practice(df) -> tuple | None:
    st.caption("A fifth of the rows are hidden as a test. After submitting, you see what you would have scored on the leaderboard.")
    ok = [c for c in df.columns if df[c].nunique() > 1 and (pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 50)]
    if len(df) < 50 or not ok:
        st.info("Needs at least 50 rows and a column to predict. Choose another dataset.")
        return None
    target = st.selectbox("What should be predicted?", ok, index=len(ok) - 1, key="kg_practice_target", help=tip("Target column"))
    d = df.dropna(subset=[target]).reset_index(drop=True)
    d.insert(0, "row_id", d.index)
    train, test, _, answer = split_data(d, d[target], stratify=kg.is_classes(d[target]))
    return train, test.drop(columns=target), None, answer


def render(df, files):
    source = st.radio("Data source", [FILES, PRACTICE], horizontal=True, key="kg_source",
                      help="Use the files from a real competition, or practise on a dataset you already have.")
    got = _own_files(files) if source == FILES else _practice(df)
    if not got:
        return
    train, test, sample, answer = got
    role = kg.roles(train, test, sample)
    if not role["options"]:
        st.error("All the columns in train are also in test, so there is nothing to predict. Check that the files have not been swapped.")
        return

    st.markdown("#### 1. The task", help="Read from the files. Correct anything that is wrong.")
    a, b, c = st.columns(3)
    target = a.selectbox("Target", role["options"], index=role["options"].index(role["target"]), key="kg_target",
                         help="Columns that are in train but not in test.")
    shared = [c for c in train.columns if c in test.columns]
    ids = [None, *shared]
    id_col = b.selectbox("ID column", ids, index=ids.index(role["id"]) if role["id"] in ids else 0, format_func=lambda c: "None" if c is None else str(c), key="kg_id",
                         help="Tells the test rows apart and must be in the submission.")
    kind = kg.CLASSES if kg.is_classes(train[target]) else kg.REGRESSION
    metrics = list(kind) + [m for m in kg.CLASSES | kg.REGRESSION if m not in kind and (
        kind is kg.CLASSES and pd.api.types.is_numeric_dtype(train[target]) or kind is kg.REGRESSION and train[target].nunique() <= 50)]
    metric = c.selectbox("Competition metric", metrics, key=f"kg_metric_{target}",
                         help="Listed under Evaluation on the competition page. Choose the same one, or you train for the wrong goal. "
                              + " ".join(f"{t}: {tip(t)}" for t in ("RMSLE", "Log loss")))
    m = st.columns(4)
    m[0].metric("Rows in train", f"{len(train):,}", help=tip("Rows"))
    m[1].metric("Rows in test", f"{len(test):,}", help="This is how many answers to submit.")
    m[2].metric("Shared columns", len(shared), help="Only columns found in both files can be used.")
    m[3].metric("Different target values", f"{train[target].nunique():,}", help="Few values are treated as classes, many as amounts.")

    st.markdown("#### 2. The models", help="All models are validated on the same folds of train.")
    options = [c for c in shared if c != id_col]
    picked = st.multiselect("Features", options, default=kg.default_features(train, test, target, id_col),
                            key=f"kg_features_{target}_{len(train)}", help=tip("Feature") + " IDs and free text are left out of the suggestion.")
    a, b, c = st.columns(3)
    models = a.multiselect("Models", list(kg.MODELS), default=list(kg.MODELS), key="kg_models", help=tip("Ensemble"))
    folds = b.slider("Number of folds in the cross-validation", 3, 10, 5, key="kg_folds", help=tip("Cross-validation"))
    group = c.selectbox("Keep rows together by (optional)", [None, *options], format_func=lambda c: "No" if c is None else str(c), key="kg_group",
                        help="Choose for example customer when the same customer has several rows. Otherwise the validation is too optimistic.")
    moved = kg.shift(train, test, picked)
    if len(moved):
        with st.expander(f"⚠️ {len(moved)} differences between train and test"):
            st.dataframe(moved, hide_index=True, width="stretch")
            st.caption("The model may do worse on Kaggle than in the validation. Try without these columns.")

    setup = (source, target, id_col, metric, tuple(picked), tuple(models), folds, group, int(pd.util.hash_pandas_object(train).sum()),
             int(pd.util.hash_pandas_object(test).sum()))
    if st.button("🏁 Train and validate", key="btn_run_kaggle", disabled=not (picked and models), help=tip("btn_run_kaggle")):
        bar = st.progress(0.0, "Training ...")
        try:
            result = kg.compete(train, test, target, picked, metric, folds, tuple(models), group, bar.progress)
            st.session_state["kg_result"] = setup, result
            st.session_state.setdefault("kg_log", []).append({
                "Target": target, "Metric": metric, "Best model": result["best"], "Validation": result["table"][metric][0], "Features": len(picked)})
        except Exception as e:
            st.session_state.pop("kg_result", None)
            st.error(f"The training stopped: {e}")
        bar.empty()
    kept = st.session_state.get("kg_result")
    if not kept or kept[0] != setup:
        return
    _result(kept[1], train, test, sample, answer, id_col, metric)


def _result(r, train, test, sample, answer, id_col, metric):
    t = r["table"]
    gain = (t[metric][0] - r["baseline"]) * (1 if r["higher"] else -1)
    text = f"**{r['best']}** is best with {metric} {t[metric][0]:.4f}. The simplest guess gives {r['baseline']:.4f}."
    (st.success if gain > 0 else st.warning)(text + ("" if gain > 0 else " The models have learned nothing useful."))
    if len(t) > 1 and abs(t[metric][0] - t[metric][1]) < t["Spread between the folds"][0]:
        st.caption("The difference to the next model is smaller than the spread between the folds, so the order is uncertain.")
    left, right = st.columns([2, 3])
    left.dataframe(t.style.format({metric: "{:.4f}", "Spread between the folds": "{:.4f}"}), hide_index=True, width="stretch", column_config=headings(t))
    right.pyplot(ft.ranked_barh(t.set_index("Model")[metric], title=f"{metric} in the cross-validation",
                                subtitle=("Higher" if r["higher"] else "Lower") + " is better", xlabel=metric, fmt="{:.4f}", top_n=None,
                                highlight=r["best"]))

    st.markdown("#### 3. The submission", help="Checked against the sample file once you have added it.")
    a, b = st.columns(2)
    model = a.selectbox("Model to submit", list(t.Model), key="kg_submit_model", help="The best in the validation comes first.")
    proba = False
    if r["labels"]:
        proba = b.radio("Submit", ["Classes", "Probabilities"], index=int(metric in ("ROC-AUC", "Log loss")), horizontal=True, key=f"kg_proba_{metric}",
                        help="ROC-AUC and log loss need probabilities. Accuracy and F1 need classes.") == "Probabilities"
    sub = kg.submission(r, model, test, id_col, sample, proba)
    wrong = kg.problems(sub, sample)
    if wrong:
        st.warning("The file does not match the sample file: " + "; ".join(wrong) + ".")
    elif sample is not None:
        st.success("Columns, rows and IDs match the sample file.")
    else:
        st.caption("Add sample_submission.csv to have the file checked against what Kaggle expects.")
    st.dataframe(sub.head(10), hide_index=True, width="stretch")
    st.download_button("📥 Download submission.csv", sub.to_csv(index=False).encode("utf-8"), "submission.csv", "text/csv", key="dl_kaggle", help=tip("dl_kaggle"))
    if answer is not None:
        score = kg._score(metric, answer, r["out"][model], r["labels"])
        st.metric(f"Result on the hidden rows ({metric})", f"{score:.4f}", delta=f"{score - t.set_index('Model')[metric][model]:+.4f} vs the validation",
                  delta_color="normal" if r["higher"] else "inverse", help=tip("Leaderboard"))
    if len(st.session_state.get("kg_log", [])) > 1:
        st.markdown("#### Your attempts in this session", help="Change one thing at a time to see what helps.")
        st.dataframe(pd.DataFrame(st.session_state["kg_log"]).iloc[::-1], hide_index=True, width="stretch")
