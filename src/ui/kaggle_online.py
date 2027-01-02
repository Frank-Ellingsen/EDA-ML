"""The parts of the Kaggle page that fetch and send, and what comes after the first model: better settings, explanation and the log."""
import os
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from src import kaggle as kg
from src import kaggle_api as api
from src import kaggle_log as log
from src import viz_style as ft
from src.glossary import tip
from src.ui.tables import headings

STEPS = """1. **Choose a competition** and read what is to be predicted and how it is scored. *Getting Started* competitions are made for practice.
2. **Download** `train.csv`, `test.csv` and `sample_submission.csv`.
3. **Explore** the file under *Explore data*: missing values, skewed amounts, and columns that give the answer away.
4. **Train a simple model first.** It shows whether the harder ones are worth it, and that the whole path works.
5. **Validate on your own folds.** That score is the one to trust. Change one thing at a time and write down what it did.
6. **Submit** and compare with your validation. If they differ much, something is wrong in the validation."""


def steps() -> None:
    with st.expander("How a competition works, in six steps"):
        st.markdown(STEPS)
        st.caption("The public leaderboard uses only a part of the test rows. The final rank is decided by the rest, after the deadline, so those who tuned on the public score often fall.")


def scored_by(ref: str | None) -> str:
    """What Kaggle says the competition is scored by, when it is known."""
    return st.session_state.get("kg_metrics", {}).get(ref, "") if ref else ""


def get(root: str) -> tuple[str | None, list]:
    """(the competition, its files as paths inside `root`). No files until something is downloaded."""
    where = api.found()
    if where is None:
        st.info("This needs a token from Kaggle. Make one on kaggle.com under Settings, and put it in the file .env in the project folder as KAGGLE_API_TOKEN. The app never shows or saves it.")
        return None, []
    st.caption(f"Key: {where}. Searching and downloading sends only the search text and the name. Nothing is submitted before you press the button for it.")
    a, b, c = st.columns([2, 3, 2], vertical_alignment="bottom")
    kind = a.radio("Look for", [api.COMPETITION, api.DATASET], horizontal=True, key="kg_kind", help=tip("kg_kind"))
    text = b.text_input("Search, or paste an address from kaggle.com", key="kg_search", help=tip("kg_search"))
    ended = c.toggle("Also those that have ended", key="kg_ended", help=tip("kg_ended")) if kind == api.COMPETITION else False
    if st.button("🔎 Search Kaggle", key="btn_kg_search", help=tip("btn_kg_search")):
        try:
            with st.spinner("Asking Kaggle..."):
                st.session_state.kg_found = kind, api.search(kind, api.name_of(text), ended)
        except api.KaggleError as e:
            st.session_state.pop("kg_found", None)
            st.error(str(e))
    found = st.session_state.get("kg_found")
    options = []
    if found and found[0] == kind:
        t = found[1]
        if t.empty:
            st.info("Nothing was found. Try fewer words" + (", or include those that have ended." if kind == api.COMPETITION and not ended else "."))
        else:
            st.dataframe(t.drop(columns="Ref"), hide_index=True, width="stretch", height=min(38 * len(t) + 40, 320),
                         column_config={"Page": st.column_config.LinkColumn(display_text="Open"), "MB": st.column_config.NumberColumn(format="%.1f"),
                                        "Deadline": st.column_config.DateColumn(), "Updated": st.column_config.DateColumn(), "Notebook only": st.column_config.CheckboxColumn(help=tip("kg_notebook"))})
            options = t.Ref.tolist()
            if kind == api.COMPETITION:
                st.session_state.setdefault("kg_metrics", {}).update(zip(t.Ref, t.Metric))
    typed = api.name_of(text)
    if typed and " " not in typed and ("/" in typed) == (kind == api.DATASET) and typed not in options:
        options.append(typed)
    have = Path(root) / "kaggle"
    fetched = sorted(p.name for p in have.iterdir() if p.is_dir() and not p.name.startswith("_") and api.tables(p)) if have.is_dir() else []
    if options:
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        ref = a.selectbox("Download", options, key=f"kg_choice_{kind}", help=tip("kg_choice"))
        if b.button("⬇️ Download", key="btn_kg_get", help=tip("btn_kg_get"), width="stretch"):
            try:
                with st.spinner(f"Downloading {ref}. Large files take a while..."):
                    got = api.download(kind, ref, root)
                st.session_state.kg_ref = ref if kind == api.COMPETITION else None
                st.session_state.kg_folder = api.folder(root, ref).name
                st.session_state.setdefault("kg_refs", {})[api.folder(root, ref).name] = ref if kind == api.COMPETITION else None
                fetched = sorted({*fetched, api.folder(root, ref).name})
                st.success(f"{len(got)} tables were downloaded.")
            except (api.KaggleError, OSError) as e:
                st.error(str(e))
    if not fetched:
        return None, []
    now = st.session_state.get("kg_folder")
    name = st.selectbox("Downloaded", fetched, index=fetched.index(now) if now in fetched else 0, key=f"kg_have_{now}", help=tip("kg_have"))
    inside = api.tables(have / name)
    # A competition is known by its name alone. A dataset was saved with its owner in front, and has nowhere to submit
    ref = st.session_state.get("kg_refs", {}).get(name, name if any("sample" in p.name.casefold() or "test" in p.stem.casefold() for p in inside) else None)
    st.session_state.kg_ref = ref
    _open_in_app(inside, root, name)
    low = [p.name.casefold() for p in inside]
    if not (any("train" in n for n in low) and any("test" in n for n in low)):
        st.info("This has no train and test file. Put the table in the dataset list, and choose “Practise on the dataset in the side menu” to train on it.")
        return ref, []
    return ref, [os.path.relpath(p, root) for p in inside]


def _open_in_app(inside: list, root: str, name: str) -> None:
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    p = a.selectbox("Table", inside, format_func=lambda p: f"{p.name} ({p.stat().st_size / 1e6:,.1f} MB)", key=f"kg_table_{name}", help=tip("kg_table"))
    goal = Path(root) / f"kaggle_{name}_{p.name}"
    if b.button("Put in the dataset list", key="btn_kg_open", help=tip("btn_kg_open"), width="stretch", disabled=goal.exists()):
        try:
            shutil.copyfile(p, goal)
            st.toast(f"{goal.name} is now in the dataset list in the side menu.")
            st.rerun()
        except OSError as e:
            st.error(f"The file could not be copied: {e}")
    if goal.exists():
        st.caption(f"{goal.name} is in the dataset list in the side menu.")


def send(ref: str | None, sub: pd.DataFrame, wrong: list, model: str, metric_name: str, score: float) -> None:
    """Submit and read the scores. Only for a competition that was fetched from Kaggle."""
    if not ref:
        return
    with st.container(border=True):
        st.markdown(f"**Submit to {ref}**", help=tip("kg_submit_box"))
        note = st.text_input("Message with the submission", f"{model}, {metric_name} {score:.5f} in cross-validation", key=f"kg_note_{model}_{score:.5f}", help=tip("kg_note"))
        sure = st.checkbox(f"Send {len(sub):,} rows to Kaggle under my account", key=f"kg_sure_{model}_{score:.5f}", help=tip("kg_sure"))
        a, b = st.columns(2)
        if a.button("📤 Submit to Kaggle", key="btn_kg_submit", disabled=not sure or bool(wrong), help=tip("btn_kg_submit"), width="stretch"):
            try:
                with st.spinner("Sending..."):
                    st.success(api.submit(ref, sub.to_csv(index=False).encode("utf-8"), note))
                st.caption("Kaggle needs a little time to score it. Press “See my scores” in a moment.")
            except api.KaggleError as e:
                st.error(str(e))
        if b.button("See my scores", key="btn_kg_scores", help=tip("btn_kg_scores"), width="stretch"):
            try:
                with st.spinner("Asking Kaggle..."):
                    st.session_state.kg_scores = ref, api.scores(ref), api.standing(ref)
            except api.KaggleError as e:
                st.error(str(e))
        kept = st.session_state.get("kg_scores")
        if kept and kept[0] == ref:
            _, t, (rank, teams) = kept
            if rank:
                st.metric("Your rank on the public leaderboard", f"{rank:,}" + (f" of {teams:,}" if teams else ""), help=tip("Leaderboard"))
            if t.empty:
                st.info("You have not submitted anything to this competition yet.")
            else:
                st.dataframe(t.dropna(axis=1, how="all").loc[:, lambda d: (d != "").any()], hide_index=True, width="stretch")
                public = t["Public score"].dropna()
                if len(public):
                    st.caption(f"Your validation now: {score:.5f}. Newest public score: {public.iloc[0]:.5f}. Trust the validation most: the public score uses only a part of the test rows.")


def improve(train, target, picked, metric_name, folds, group, models, best, kept: dict) -> None:
    """Optuna and SHAP. `kept` is changed in place, so the next training uses what was found."""
    st.markdown("#### 4. Improve and explain", help="Do this after a first result, so you can see what it gives.")
    real = [m for m in models if m in kg.MODELS]
    first = real.index(best) if best in real else 0
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("**Find better settings**", help=tip("kg_tune_box"))
        model = st.selectbox("Model to tune", real, index=first, key="kg_tune_model", help=tip("kg_tune_model"))
        seconds = st.select_slider("Seconds to search", [15, 30, 60, 120, 300, 600], 60, key="kg_tune_time", help=tip("kg_tune_time"))
        if st.button("🎯 Search with Optuna", key="btn_kg_tune", help=tip("btn_kg_tune"), width="stretch"):
            bar = st.progress(0.0, "Searching...")
            try:
                got = kg.tune(train, target, picked, metric_name, model, folds, group, seconds, progress=bar.progress)
                kept.pop(model, None)
                if got["settings"]:
                    kept[model] = got["settings"]
                st.session_state.kg_tune_told = model, metric_name, target, got
                st.rerun()
            except Exception as e:
                st.error(f"The search stopped: {e}")
            bar.empty()
        told = st.session_state.get("kg_tune_told")
        if told and told[1:3] == (metric_name, target):
            got = told[3]
            if got["settings"]:
                st.success(f"{told[0]}: {metric_name} went from {got['before']:.4f} to {got['after']:.4f} after {got['tries']} tries. Train again to use it.")
                st.json(got["settings"], expanded=False)
                st.caption("The best of many tries is a little lucky. Expect a smaller gain on Kaggle, and none when the gain is smaller than the spread between the folds.")
            else:
                st.info(f"{told[0]}: {got['tries']} tries gave nothing better than the standard settings. Better features usually give more than better settings.")
        if kept and st.button("Use the standard settings again", key="btn_kg_untune", help=tip("btn_kg_untune")):
            kept.clear()
            st.session_state.pop("kg_tune_told", None)
            st.rerun()
    with b.container(border=True):
        st.markdown("**See what the model uses**", help=tip("kg_shap_box"))
        model = st.selectbox("Model to explain", real, index=first, key="kg_shap_model", help=tip("kg_shap_model"))
        if st.button("🔍 Explain with SHAP", key="btn_kg_shap", help=tip("btn_kg_shap"), width="stretch"):
            try:
                with st.spinner("Measuring..."):
                    st.session_state.kg_shap = model, metric_name, target, kg.explain(train, target, picked, metric_name, model, kept.get(model))
            except Exception as e:
                st.session_state.pop("kg_shap", None)
                st.error(f"This model could not be explained: {e}")
        told = st.session_state.get("kg_shap")
        if told and told[:3] == (model, metric_name, target):
            got = told[3]
            t = got["table"][got["table"].Effect > 0].head(12)
            if t.empty:
                st.info("No feature changes the predictions of this model.")
            else:
                st.pyplot(ft.ranked_barh(t.set_index("Feature").Effect, title=f"{t.Feature[0]} moves the predictions most", subtitle=f"Average effect on {got['rows']:,} rows" + (f", towards {got['about']}" if got["about"] is not None else ""),
                                         xlabel="Average size of the effect (SHAP)", fmt="{:.3g}", top_n=None, highlight=t.Feature[0]))
                st.dataframe(t, hide_index=True, width="stretch", column_config={"Effect": st.column_config.NumberColumn(format="%.4g", help=tip("kg_shap_box"))})
                st.caption("This is how the model thinks, not what causes the result. One column far above the rest can be a leak: something that is only known after the answer.")


def attempts(task: str, metric_name: str) -> None:
    t = log.read(task, metric_name)
    if t.empty:
        return
    st.markdown("#### 5. What helped", help=tip("kg_log_box"))
    st.dataframe(t.style.format({metric_name: "{:.4f}", "Better than the best before": "{:+.4f}", "When": "{:%Y-%m-%d %H:%M}", "Rows": "{:,}"}, na_rep="–"), hide_index=True, width="stretch", column_config=headings(t))
    a, b = st.columns(2)
    a.download_button("Download the log (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "kaggle_log.csv", "text/csv", key="dl_kg_log", help=tip("dl_kg_log"))
    if b.button("Delete this log", key="btn_kg_forget", help=tip("btn_kg_forget")):
        log.forget(task)
        st.rerun()
