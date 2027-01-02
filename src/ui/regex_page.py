"""Regex tools: test a pattern, clean text and files, and pull out the parts you need."""
import io
import os
import zipfile

import pandas as pd
import streamlit as st

from src import demo
from src import reader
from src import regex_tools as rx
from src.glossary import tip
from src.ui import model_page, monitoring_page
from src.ui.cache import cache_data

PASTE, UPLOAD, OPEN = "Paste text", "Upload files", "The open file"
TEST, CLEAN, COLUMNS = "🔍 Test a pattern", "🧹 Clean", "📤 Extract to a table"
OWN = "Write my own"
EXAMPLE = "Invoice 1042 from 03.02.2026, due 2026-03-05\nAmount: 12 450,00 kr  (VAT 25 %)\nContact: post@example.com, tel. 22 33 44 55\n\n\nSee  https://example.com/invoice/1042 for   details."


@cache_data(show_spinner="Reading the file …", max_entries=8)
def _text(name: str, data: bytes) -> str:
    return rx.text_of(name, data)


@cache_data(show_spinner="Reading the table …", max_entries=4)
def _table(path: str, size: int) -> pd.DataFrame:
    """`size` makes a changed file be read again."""
    return reader.read(path)


@cache_data(show_spinner="Looking for matches …", max_entries=8)
def _found(texts: dict, pattern: str, flags: tuple) -> pd.DataFrame:
    return pd.concat([rx.as_table(t, pattern, flags, n if len(texts) > 1 else None) for n, t in texts.items()], ignore_index=True)


@cache_data(show_spinner="Cleaning …", max_entries=4)
def _cleaned(texts: dict, steps: list) -> dict:
    return {n: rx.clean(t, steps) for n, t in texts.items()}


@cache_data(show_spinner="Cleaning the table …", max_entries=4)
def _cleaned_table(df, columns: list, steps: list) -> tuple:
    return rx.clean_table(df, columns, steps)


def _source(df, name: str) -> tuple[dict, dict]:
    """(texts, tables), both as name -> content."""
    where = st.radio("Where is the text?", [PASTE, *([] if demo.on() else [UPLOAD]), *([OPEN] if df is not None else [])], horizontal=True, key="rx_from", help=tip("rx_from"))
    if where == PASTE:
        text = st.text_area("Text", value=EXAMPLE, height=180, key="rx_text", help=tip("rx_text"))
        return ({"text": text} if text else {}), {}
    if where == OPEN:
        return {}, {name: df}
    texts, tables = {}, {}
    for f in st.file_uploader("Files", type=[*rx.TEXT_TYPES, *rx.TABLE_TYPES], accept_multiple_files=True, key="rx_files", help=tip("rx_files")) or []:
        label, n = f.name, 2
        while label in texts or label in tables:
            stem, end = os.path.splitext(f.name)
            label, n = f"{stem} ({n}){end}", n + 1
        try:
            if f.name.lower().endswith(tuple("." + t for t in rx.TABLE_TYPES)) and not f.name.lower().endswith(".tsv"):
                tables[label] = _table(monitoring_page.save_upload(f), f.size)
            elif f.name.lower().endswith(".tsv"):
                tables[label] = pd.read_csv(io.StringIO(_text(f.name, f.getvalue())), sep="\t")
            else:
                texts[label] = _text(f.name, f.getvalue())
        except Exception as e:          # one bad file must not stop the others
            st.error(f"{f.name} could not be read: {e}")
    return texts, tables


def _pattern(key: str) -> tuple[str, tuple, str]:
    """(pattern, flags, the new text that goes with it)."""
    a, b = st.columns([2, 3])
    ready = a.selectbox("Ready-made pattern", [OWN, *rx.LIBRARY], key=f"{key}_ready", help=tip("rx_ready"))
    pattern, new, about = rx.LIBRARY.get(ready, ("", "", ""))
    if about:
        a.caption(about)
    pattern = b.text_input("Pattern", value=pattern, key=f"{key}_pattern_{ready}", placeholder=r"For example: \d{4}", help=tip("rx_pattern"))
    flags = b.multiselect("Settings", list(rx.FLAGS), key=f"{key}_flags", help=tip("rx_flags"))
    return pattern, tuple(flags), new


def _as_texts(texts: dict, tables: dict, key: str) -> dict:
    """Texts as they are, and one column from each table with a line per row."""
    out = dict(texts)
    for name, df in tables.items():
        c = st.selectbox(f"Column in {name}", list(df.columns), index=_wordy(df), key=f"{key}_column_{name}", help=tip("rx_column"))
        out[f"{name}: {c}"] = "\n".join(df[c].dropna().astype(str))
    return out


def _wordy(df) -> int:
    """The column with the longest text."""
    size = [df[c].dropna().head(200).astype(str).str.len().mean() if df[c].dtype == object else 0 for c in df.columns]
    return int(pd.Series(size).fillna(0).argmax())


def _test(texts: dict, tables: dict) -> None:
    pattern, flags, _ = _pattern("rx_t")
    texts = _as_texts(texts, tables, "rx_t")
    if not pattern:
        st.info("Choose a ready-made pattern, or write your own.")
        return
    found = _found(texts, pattern, flags)
    a, b = st.columns(2)
    a.metric("Matches", f"{len(found):,}", help="How many times the pattern was found in all the text.")
    b.metric("Different matches", f"{found.Match.nunique():,}", help="The same text is counted once.")
    shown = st.selectbox("Show", list(texts), key="rx_t_show", help=tip("rx_t_show")) if len(texts) > 1 else next(iter(texts))
    st.html(rx.marked(texts[shown], rx.find(texts[shown][: rx.SHOWN * 2], pattern, flags)))
    if len(texts[shown]) > rx.SHOWN:
        st.caption(f"The first {rx.SHOWN:,} signs are shown. All of the text is searched.")
    if len(found):
        st.dataframe(found.head(1000), hide_index=True, width="stretch")
        st.download_button("Download the matches", lambda: found.to_csv(index=False).encode("utf-8-sig"), "matches.csv", "text/csv", key="btn_rx_matches", on_click="ignore", help=tip("btn_rx_matches"))
    with st.expander("What the pattern means"):
        st.dataframe(pd.DataFrame(rx.explain(pattern), columns=["Part", "Meaning"]), hide_index=True, width="stretch")


def _add(step: rx.Step) -> None:
    st.session_state.setdefault("rx_steps", []).append(step)


def _drop(i: int) -> None:
    st.session_state["rx_steps"].pop(i)


def _load(name: str) -> None:
    st.session_state["rx_steps"] = list(rx.saved().get(name, []))


def _keep(name: str) -> None:
    try:
        rx.save(name, st.session_state.get("rx_steps", []))
        st.session_state["rx_said"] = f"Saved as “{name.strip()}”."
    except (ValueError, OSError) as e:
        st.session_state["rx_said"] = f"Not saved: {e}"


def _recipes(steps: list) -> None:
    with st.expander("Save these steps, or use saved ones"):
        if said := st.session_state.pop("rx_said", None):
            st.info(said)
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        name = a.text_input("Name", key="rx_recipe", placeholder="For example: clean the bank file", help=tip("rx_recipe"))
        b.button("Save", key="btn_rx_save", disabled=demo.on() or not (steps and name.strip()), on_click=_keep, args=(name,), help=tip("btn_rx_save"))
        if own := rx.saved():
            a, b, c = st.columns([3, 1, 1], vertical_alignment="bottom")
            chosen = a.selectbox("Saved", list(own), key="rx_saved", help=tip("rx_saved"))
            b.button("Use", key="btn_rx_load", on_click=_load, args=(chosen,), help=tip("btn_rx_load"))
            c.button("Delete", key="btn_rx_delete", on_click=rx.remove, args=(chosen,), help=tip("btn_rx_delete"))


def _clean(texts: dict, tables: dict) -> None:
    st.markdown("**Add a step**", help="The steps run from the top, and each one works on what the one before has made.")
    pattern, flags, ready = _pattern("rx_c")
    a, b, c = st.columns([2, 2, 1], vertical_alignment="bottom")
    kind = a.selectbox("What to do", list(rx.KINDS), key="rx_c_kind", help=tip("rx_c_kind"))
    new = b.text_input("New text", value=ready, key=f"rx_c_new_{pattern}", disabled=kind != rx.REPLACE, help=tip("rx_c_new"))
    wrong = None
    if pattern:
        try:
            rx.compiled(pattern, flags)
        except ValueError as e:
            wrong = str(e)
            st.error(wrong)
    c.button("Add", type="primary", key="btn_rx_add", disabled=not pattern or wrong is not None, on_click=_add, args=(rx.Step(kind, pattern, new if kind == rx.REPLACE else "", flags),), help=tip("btn_rx_add"))
    steps = st.session_state.get("rx_steps", [])
    _recipes(steps)
    if not steps:
        st.info("Add at least one step. Your own file is never changed: you download a new one.")
        return
    columns = {n: st.multiselect(f"Columns to clean in {n}", list(df.columns), default=[df.columns[_wordy(df)]], key=f"rx_c_columns_{n}", help=tip("rx_c_columns")) for n, df in tables.items()}
    done = _cleaned(texts, steps) if texts else {}
    made = {n: _cleaned_table(df, columns[n], steps) for n, df in tables.items() if columns[n]}
    hits = [sum(c[i] for _, c in [*done.values(), *made.values()]) for i in range(len(steps))]
    for i, s in enumerate(steps):
        a, b = st.columns([6, 1], vertical_alignment="center")
        a.markdown(f"{i + 1}. {s.kind}: `{s.pattern.replace('`', chr(39))}`" + (f" → `{s.new.replace('`', chr(39)) or '(nothing)'}`" if s.kind == rx.REPLACE else "") + f" · {hits[i]:,} matches")
        b.button("Remove", key=f"btn_rx_remove_{i}", on_click=_drop, args=(i,), help=tip("btn_rx_remove"))
    for name, (text, _) in done.items():
        st.markdown(f"**{name}**: {len(texts[name]):,} signs before, {len(text):,} after")
        a, b = st.columns(2)
        a.text_area("Before", texts[name][:rx.SHOWN], height=240, disabled=True, key=f"rx_c_before_{name}", help="The text as it was.")
        b.text_area("After", text[:rx.SHOWN], height=240, disabled=True, key=f"rx_c_after_{name}_{hash(text)}", help="The text after all the steps.")
    _text_downloads({n: t for n, (t, _) in done.items()})
    for name, (df, _) in made.items():
        st.markdown(f"**{name}**: {len(tables[name]):,} rows before, {len(df):,} after")
        st.dataframe(df.head(200), hide_index=True, width="stretch")
        _downloads(df, name, "cleaned")


def _text_downloads(texts: dict) -> None:
    if len(texts) == 1:
        name, text = next(iter(texts.items()))
        st.download_button("Download the cleaned text", text.encode("utf-8"), f"{os.path.splitext(name)[0]}_cleaned.txt", "text/plain", key="btn_rx_text", on_click="ignore", help=tip("btn_rx_text"))
    elif texts:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for name, text in texts.items():
                stem, end = os.path.splitext(name)
                z.writestr(f"{stem}_cleaned{'.txt' if end.lower() == '.pdf' else end}", text.encode("utf-8"))
        st.download_button(f"Download the {len(texts)} cleaned files (zip)", out.getvalue(), "cleaned.zip", "application/zip", key="btn_rx_zip", on_click="ignore", help=tip("btn_rx_text"))


def _use(df, name: str) -> None:
    try:
        st.session_state["select_dataset_sidebar"] = model_page.save_model(df, name)
        st.session_state["rx_used"] = True
    except Exception as e:
        st.session_state["rx_problem"] = str(e)


def _downloads(df, name: str, what: str) -> None:
    stem = f"{os.path.splitext(name)[0]}_{what}"
    a, b, c = st.columns(3)
    a.download_button("Download as CSV", lambda: df.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv", key=f"btn_rx_csv_{stem}", on_click="ignore", help=tip("btn_rx_csv"))
    b.download_button("Download as Excel", lambda: rx.excel(df), f"{stem}.xlsx", key=f"btn_rx_excel_{stem}", on_click="ignore", help=tip("btn_rx_excel"))
    c.button("Use in the whole app", key=f"btn_rx_use_{stem}", on_click=_use, args=(df, stem), disabled=df.empty or demo.on(), help=tip("btn_rx_use"))


def _extract(texts: dict, tables: dict) -> None:
    pattern, flags, _ = _pattern("rx_x")
    if not pattern:
        st.info("Put parentheses around each part you want as a column. Name them with (?P<name>…).")
        return
    if texts:
        found = _found(texts, pattern, flags)
        st.markdown(f"**{len(found):,} rows**, one per match")
        st.dataframe(found.head(200), hide_index=True, width="stretch")
        if len(found):
            _downloads(found, next(iter(texts)) if len(texts) == 1 else "files", "extracted")
    for name, df in tables.items():
        column = st.selectbox(f"Column in {name}", list(df.columns), index=_wordy(df), key=f"rx_x_column_{name}", help=tip("rx_column"))
        out = rx.columns_from(df, column, pattern, flags)
        new = list(out.columns[len(df.columns):])
        st.markdown(f"**{name}**: {int(out[new].notna().any(axis=1).sum()):,} of {len(df):,} rows have a match. New columns: {', '.join(new)}")
        st.dataframe(out[[column, *new, *[c for c in df.columns if c != column]]].head(200), hide_index=True, width="stretch")
        _downloads(out, name, "extracted")


def render(df, name: str) -> None:
    st.caption("Find, clean and pull out text with patterns. Works like a regex tester" + ("." if demo.on() else ", but on this machine: nothing is sent out."))
    if st.session_state.pop("rx_used", False):
        st.success("The table is selected in the menu on the left, and is now used in the whole app." + (" Remove the uploaded file in the menu first." if st.session_state.get("uploader_sidebar") else ""))
    if problem := st.session_state.pop("rx_problem", None):
        st.error(f"The table could not be saved: {problem}")
    texts, tables = _source(df, name)
    if not texts and not tables:
        st.info("Paste some text, or upload one or more files.")
        return
    what = st.segmented_control("What do you want to do?", [TEST, CLEAN, COLUMNS], default=TEST, key="rx_what", help=tip("rx_what")) or TEST
    try:
        {TEST: _test, CLEAN: _clean, COLUMNS: _extract}[what](texts, tables)
    except ValueError as e:
        st.error(str(e))
