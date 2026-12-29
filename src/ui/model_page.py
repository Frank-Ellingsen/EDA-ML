"""PART X: several files, sheets or database tables become one model, and one table for the rest of the app."""
import os

import pandas as pd
import streamlit as st

from src import business, infer
from src import data_model as dm
from src.data_pipeline import run_sql
from src.glossary import tip
from src.ui import facts, monitoring_page
from src.ui.lazy_tabs import lazy_tabs

DATA = "data"
AMOUNT, COST = "Beløp", "Kostnad (beregnet)"


@st.cache_data(show_spinner="Leser tabellene og finner koblingene …", max_entries=3)
def _load(paths: tuple, stamps: tuple):
    tables, notes = dm.read_tables(list(paths))
    if not tables:
        return {}, [], notes
    tables, links, more = dm.build(tables)
    return tables, links, notes + more


@st.cache_data(show_spinner="Kobler tabellene …", max_entries=3)
def _joined(_tables: dict, links: list, start: str, source: tuple):
    out, notes = dm.join(_tables, links, start)
    return out, notes, dm.amount_parts(out)


def _diagram(tables: dict, links: list) -> str:
    points, pointed = {k.table for k in links}, {k.to for k in links}
    lines = ['digraph { rankdir=LR; node [shape=box style="filled,rounded" fontname="Segoe UI" fontsize=11 color="#008080" fillcolor="#f2f7f7"]; edge [fontname="Segoe UI" fontsize=9 color="#5f6368"];']
    for t, df in tables.items():
        main = ' fillcolor="#d5e8f5" color="#1f77b4"' if t in points and t not in pointed else ""
        lines.append(f'"{t}" [label="{t}\\n{len(df):,} rader"{main}];'.replace(",", " "))
    q = lambda s: '"' + str(s).replace("\\", "").replace('"', "'") + '"'
    lines += [f"{q(k.table)} -> {q(k.to)} [label={q(k.column)}{'' if k.active else ' style=dashed'}];" for k in links]
    return "\n".join(lines) + "}"


def _edit(tables: dict, links: list, key: str) -> list:
    """The links as a table the user can change. Invalid rows are explained and left out."""
    fields = [f"{t}.{c}" for t, df in tables.items() for c in df.columns]
    shown = pd.DataFrame([{"Fra (mange)": f"{k.table}.{k.column}", "Til (én)": f"{k.to}.{k.key}", "Aktiv": k.active, "Mangler i oppslaget": k.missing, "Grunnlag": "navn og verdier" if k.sure else "bare verdier – sjekk"} for k in links],
                         columns=["Fra (mange)", "Til (én)", "Aktiv", "Mangler i oppslaget", "Grunnlag"])
    out = st.data_editor(shown, key=key, hide_index=True, width="stretch", num_rows="dynamic", disabled=["Mangler i oppslaget", "Grunnlag"], column_config={
        "Fra (mange)": st.column_config.SelectboxColumn(options=fields, required=True, help=tip("Fremmednøkkel")),
        "Til (én)": st.column_config.SelectboxColumn(options=fields, required=True, help=tip("Primærnøkkel")),
        "Aktiv": st.column_config.CheckboxColumn(default=True, help="Bare én kobling mellom to tabeller kan være aktiv om gangen."),
        "Mangler i oppslaget": st.column_config.NumberColumn(format="percent", help="Rader som peker til noe som ikke finnes i oppslaget.")})
    split = {f"{t}.{c}": (t, c) for t, df in tables.items() for c in df.columns}
    known, result, pairs = {(k.table, k.column, k.to, k.key): k for k in links}, [], set()
    for _, r in out.iterrows():
        a, b = split.get(r["Fra (mange)"]), split.get(r["Til (én)"])
        if not a or not b:
            continue
        if a[0] == b[0]:
            st.warning(f"{a[0]} kan ikke kobles til seg selv.")
            continue
        old = known.get((*a, *b))
        if old is None:
            v, k = dm._comparable(tables[a[0]][a[1]]), dm._comparable(tables[b[0]][b[1]])
            if v is None or k is None or not k.is_unique:
                st.warning(f"{r['Til (én)']} har like verdier på flere rader og kan ikke brukes som nøkkel. Da ville rader blitt telt flere ganger.")
                continue
            values = v.dropna()
            old = dm.Link(*a, *b, float((~values.isin(set(k))).mean()) if len(values) else 0.0)
        active = bool(r["Aktiv"]) and (a[0], b[0]) not in pairs
        if active:
            pairs.add((a[0], b[0]))
        result.append(dm.replace(old, active=active))
    return result


def save_model(df: pd.DataFrame, name: str) -> str:
    """Writes the joined table to data/, where the rest of the app finds it."""
    out = df.copy()
    for c in out.columns[out.dtypes == object]:
        if out[c].dropna().map(type).nunique() > 1:         # Parquet needs one type per column
            out[c] = out[c].astype("string").astype(object)
    os.makedirs(DATA, exist_ok=True)
    file = f"modell_{dm._table_name(name, ())}.parquet"
    out.to_parquet(os.path.join(DATA, file), index=False)
    return file


def _use(df, name):
    try:
        st.session_state["select_dataset_sidebar"] = save_model(df, name)
        st.session_state["model_saved"] = True
    except Exception as e:
        st.session_state["model_error"] = str(e)


def render(files: list):
    st.header("Datamodell")
    st.caption("Velg flere filer. Appen legger like tabeller under hverandre, finner nøklene og kobler tabellene sammen til én.")
    if st.session_state.pop("model_saved", False):
        st.success("Den koblede tabellen er valgt i menyen til venstre og brukes nå i hele appen. Gå til PART XI for analysen."
                   + (" Fjern den opplastede filen i menyen først." if st.session_state.get("uploader_sidebar") else ""))
    if error := st.session_state.pop("model_error", None):
        st.error(f"Tabellen kunne ikke lagres: {error}")
    left, right = st.columns(2)
    chosen = left.multiselect("Filer fra data/", [f for f in files if not f.startswith("modell_")], key="model_files", help=tip("model_files"))
    uploads = right.file_uploader("Eller last opp flere filer", type=list(dm.TYPES), accept_multiple_files=True, key="model_uploads", help=tip("model_uploads"))
    paths = tuple([os.path.join(DATA, f) for f in chosen] + [monitoring_page.save_upload(f) for f in uploads or []])
    if not paths:
        st.info("Velg eller last opp minst én fil: CSV, Excel med ett eller flere ark, Parquet eller SQLite.")
        return
    source = (paths, tuple((os.path.getsize(p), 0 if p.startswith(monitoring_page.UPLOADS) else os.path.getmtime(p)) for p in paths))
    tables, links, notes = _load(*source)
    for n in notes:
        st.caption(f"ℹ️ {n}")
    if not tables:
        st.warning("Ingen av filene inneholder en tabell.")
        return
    tab_model, tab_join, tab_sql, tab_bi = lazy_tabs("model_tab", {"1️⃣ Tabeller og koblinger": ("model_l_",), "2️⃣ Én samlet tabell": ("model_j_",),
                                                                  "3️⃣ SQL": ("model_s_",), "4️⃣ Power BI (DAX)": ("model_b_",)}, repr(source))
    key = f"model_links_{abs(hash(source))}"
    if tab_model.open:
        with tab_model:
            st.dataframe(dm.overview(tables, links), hide_index=True, width="stretch")
            st.graphviz_chart(_diagram(tables, st.session_state.get(f"{key}_kept", links)), width="stretch")
            st.markdown("**Koblinger**")
            links = _edit(tables, links, key)
            st.session_state[f"{key}_kept"] = links
            for k in links:
                if k.missing > 0.02:
                    st.warning(f"{k.text}: {k.missing:.1%} av radene peker til noe som ikke finnes i {k.to}. Summer per {k.to} blir ufullstendige.")
            facts_ = sorted({k.table for k in links} - {k.to for k in links})
            if len(facts_) > 1:
                st.info(f"{' og '.join(facts_)} er hver sin hendelsestabell. Koble dem aldri direkte til hverandre: summer hver for seg per felles oppslag, ellers telles rader dobbelt.")
            if not links and len(tables) > 1:
                st.info("Fant ingen koblinger. Legg til en rad over hvis du vet hvilke kolonner som hører sammen.")
    links = st.session_state.get(f"{key}_kept", links)

    if not (tab_join.open or tab_sql.open or tab_bi.open):
        return
    with (tab_join if tab_join.open else tab_sql if tab_sql.open else tab_bi):
        names = list(tables)
        start = st.selectbox("Tabell med hendelsene", names, index=names.index(dm.main_table(tables, links)), key="model_j_start" if tab_join.open else "model_s_start" if tab_sql.open else "model_b_start", help=tip("model_start"))
        joined, more, parts = _joined(tables, links, start, source)
        pick = lambda label, k, default, where: where.selectbox(label, [None, *parts["options"]], index=0 if default is None else parts["options"].index(default) + 1,
                                                               format_func=lambda c: "Ingen" if c is None else c, key=k, help=tip("model_parts"))
        if tab_join.open:
            for n in more:
                st.warning(n)
            a, b, c = st.columns(3)
            a.metric("Rader", f"{len(joined):,}".replace(",", " "), help="Alltid likt antall rader som i hendelsestabellen.")
            b.metric("Kolonner", joined.shape[1], help=tip("Kolonner"))
            c.metric("Tabeller brukt", 1 + len({k.to for k in links if k.active and _reached(links, start, k)}), help="Hendelsestabellen og oppslagene den når.")
            st.markdown("**Beregn beløp** når radene har antall, men ikke beløp")
            c1, c2, c3 = st.columns(3)
            quantity, price, cost = pick("Antall", "model_j_q", parts["quantity"], c1), pick("× Pris", "model_j_p", parts["price"] if parts["quantity"] else None, c2), pick("× Kost per enhet", "model_j_c", parts["cost"] if parts["quantity"] else None, c3)
            out = joined.copy()
            if quantity and price:
                out[AMOUNT] = out[quantity] * out[price]
            if quantity and cost:
                out[COST] = out[quantity] * out[cost]
                if AMOUNT in out and quantity and price:
                    out["Margin"] = out[AMOUNT] - out[COST]
            if quantity and price:
                st.caption(f"Beløp = {quantity} × {price} = {out[AMOUNT].sum():,.0f} totalt. Sjekk mot en kjent sum før du bruker tallet.".replace(",", " "))
            st.dataframe(out.head(200), hide_index=True, width="stretch")
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            name = c1.text_input("Navn på tabellen", start, key="model_j_name", help=tip("model_name"))
            c2.button("Bruk i hele appen", type="primary", key="btn_model_use", on_click=_use, args=(out, name))
        elif tab_sql.open:
            dates = infer.date_columns(tables[start])
            value = next((c for c in infer.measures(tables[start].iloc[:50_000]) if c in parts["options"]), None)
            examples = dm.sql_examples(tables, links, start, value, dates[0] if dates and pd.api.types.is_datetime64_any_dtype(tables[start][dates[0]]) else None)
            which = st.selectbox("Start fra et eksempel", list(examples), key="model_s_example", help=tip("model_sql"))
            query = st.text_area("SQL (DuckDB)", examples[which], height=190, key=f"model_s_q_{start}_{which}", help="Tabellnavnene er de samme som i første fane. Spørringen kan bare lese.")
            if st.button("Kjør", type="primary", key="btn_model_sql"):
                try:
                    got = run_sql(tables, query)
                    st.dataframe(got.head(5000), hide_index=True, width="stretch")
                    st.caption(f"{len(got):,} rader".replace(",", " ") + (", viser de første 5 000" if len(got) > 5000 else ""))
                except Exception as e:
                    st.error(f"Spørringen feilet: {e}")
        else:
            c0, c1, c2, c3 = st.columns(4)
            dates = [d for d in infer.date_columns(tables[start]) if pd.api.types.is_datetime64_any_dtype(tables[start][d])]
            day = c0.selectbox("Dato", [*dates, None], format_func=lambda c: "Ingen" if c is None else c, key="model_b_date", help=tip("biz_date"))
            quantity, price, cost = pick("Antall", "model_b_q", parts["quantity"], c1), pick("× Pris", "model_b_p", parts["price"] if parts["quantity"] else None, c2), pick("× Kost per enhet", "model_b_c", parts["cost"] if parts["quantity"] else None, c3)
            value = None
            if not (quantity and price):
                value = st.selectbox("Beløp som skal summeres", [None, *[c for c in parts["options"] if c in tables[start]]], format_func=lambda c: "Tell rader" if c is None else c, key="model_b_v", help=tip("biz_amount"))
            try:
                text = dm.dax(tables, links, start, day, quantity, price, cost, value)
            except KeyError as e:
                st.error(f"Kolonnen {e} finnes ikke i modellen.")
                return
            st.caption("Relasjoner, kalendertabell og mål med samme navn som i filene. Verdiene er ikke kontrollert i Power BI, så sammenlign totalen med fanen Én samlet tabell.")
            st.code(text, language="sql")
            st.download_button("Last ned", text, f"{start}.dax", key="btn_model_dax")


def _reached(links: list, start: str, link) -> bool:
    seen, queue = {start}, [start]
    while queue:
        t = queue.pop()
        for k in links:
            if k.active and k.table == t and k.to not in seen:
                seen.add(k.to)
                queue.append(k.to)
    return link.to in seen
