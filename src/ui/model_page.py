"""Connect files: several files, sheets or database tables become one model, and one table for the rest of the app."""
import os

import pandas as pd
import streamlit as st

from src import business, demo, infer
from src import data_model as dm
from src.data_pipeline import run_sql
from src.glossary import tip
from src.ui import facts, monitoring_page
from src.ui.cache import cache_data
from src.ui.lazy_tabs import lazy_tabs

DATA = "data"
AMOUNT, COST = "Amount", "Cost (calculated)"


@cache_data(show_spinner="Reading the tables and finding the connections …", max_entries=3)
def _load(paths: tuple, stamps: tuple):
    tables, notes = dm.read_tables(list(paths))
    if not tables:
        return {}, [], notes
    tables, links, more = dm.build(tables)
    return tables, links, notes + more


@cache_data(show_spinner="Joining the tables …", max_entries=3)
def _joined(_tables: dict, links: list, start: str, source: tuple):
    out, notes = dm.join(_tables, links, start)
    return out, notes, dm.amount_parts(out)


def _diagram(tables: dict, links: list) -> str:
    points, pointed = {k.table for k in links}, {k.to for k in links}
    lines = ['digraph { rankdir=LR; node [shape=box style="filled,rounded" fontname="Segoe UI" fontsize=11 color="#008080" fillcolor="#f2f7f7"]; edge [fontname="Segoe UI" fontsize=9 color="#5f6368"];']
    for t, df in tables.items():
        main = ' fillcolor="#d5e8f5" color="#1f77b4"' if t in points and t not in pointed else ""
        lines.append(f'"{t}" [label="{t}\\n{len(df):,} rows"{main}];')
    q = lambda s: '"' + str(s).replace("\\", "").replace('"', "'") + '"'
    lines += [f"{q(k.table)} -> {q(k.to)} [label={q(k.column)}{'' if k.active else ' style=dashed'}];" for k in links]
    return "\n".join(lines) + "}"


def _edit(tables: dict, links: list, key: str) -> list:
    """The links as a table the user can change. Invalid rows are explained and left out."""
    fields = [f"{t}.{c}" for t, df in tables.items() for c in df.columns]
    shown = pd.DataFrame([{"From (many)": f"{k.table}.{k.column}", "To (one)": f"{k.to}.{k.key}", "Active": k.active, "Missing in the lookup": k.missing, "Basis": "names and values" if k.sure else "values only – check"} for k in links],
                         columns=["From (many)", "To (one)", "Active", "Missing in the lookup", "Basis"])
    out = st.data_editor(shown, key=key, hide_index=True, width="stretch", num_rows="dynamic", disabled=["Missing in the lookup", "Basis"], column_config={
        "From (many)": st.column_config.SelectboxColumn(options=fields, required=True, help=tip("Foreign key")),
        "To (one)": st.column_config.SelectboxColumn(options=fields, required=True, help=tip("Primary key")),
        "Active": st.column_config.CheckboxColumn(default=True, help="Only one connection between two tables can be active at a time."),
        "Missing in the lookup": st.column_config.NumberColumn(format="percent", help="Rows that point to something not found in the lookup.")})
    split = {f"{t}.{c}": (t, c) for t, df in tables.items() for c in df.columns}
    known, result, pairs = {(k.table, k.column, k.to, k.key): k for k in links}, [], set()
    for _, r in out.iterrows():
        a, b = split.get(r["From (many)"]), split.get(r["To (one)"])
        if not a or not b:
            continue
        if a[0] == b[0]:
            st.warning(f"{a[0]} cannot be connected to itself.")
            continue
        old = known.get((*a, *b))
        if old is None:
            v, k = dm._comparable(tables[a[0]][a[1]]), dm._comparable(tables[b[0]][b[1]])
            if v is None or k is None or not k.is_unique:
                st.warning(f"{r['To (one)']} has the same values on several rows and cannot be used as a key. Rows would then be counted several times.")
                continue
            values = v.dropna()
            old = dm.Link(*a, *b, float((~values.isin(set(k))).mean()) if len(values) else 0.0)
        active = bool(r["Active"]) and (a[0], b[0]) not in pairs
        if active:
            pairs.add((a[0], b[0]))
        result.append(dm.replace(old, active=active))
    return result


def save_model(df: pd.DataFrame, name: str) -> str:
    """Writes the joined table to data/, where the rest of the app finds it."""
    demo.no_saving()
    out = df.copy()
    for c in out.columns[out.dtypes == object]:
        if out[c].dropna().map(type).nunique() > 1:         # Parquet needs one type per column
            out[c] = out[c].astype("string").astype(object)
    os.makedirs(DATA, exist_ok=True)
    file = f"model_{dm._table_name(name, ())}.parquet"
    out.to_parquet(os.path.join(DATA, file), index=False)
    return file


def _use(df, name):
    try:
        st.session_state["select_dataset_sidebar"] = save_model(df, name)
        st.session_state["model_saved"] = True
    except Exception as e:
        st.session_state["model_error"] = str(e)


def render(files: list):
    st.caption("Choose several files. The app stacks tables that are alike, finds the keys and joins the tables into one.")
    if st.session_state.pop("model_saved", False):
        st.success("The joined table is selected in the menu on the left and is now used in the whole app. Go to Business analysis next."
                   + (" Remove the uploaded file in the menu first." if st.session_state.get("uploader_sidebar") else ""))
    if error := st.session_state.pop("model_error", None):
        st.error(f"The table could not be saved: {error}")
    left, right = st.columns(2)
    chosen = left.multiselect("Files from data/", [f for f in files if not f.startswith(("model_", "modell_"))], key="model_files", help=tip("model_files"))
    uploads = right.file_uploader("Or upload several files", type=list(dm.TYPES), accept_multiple_files=True, key="model_uploads", help=tip("model_uploads"))
    paths = tuple([os.path.join(DATA, f) for f in chosen] + [monitoring_page.save_upload(f) for f in uploads or []])
    if not paths:
        st.info("Choose or upload at least one file: CSV, Excel with one or more sheets, Parquet or SQLite.")
        return
    source = (paths, tuple((os.path.getsize(p), 0 if p.startswith(monitoring_page.UPLOADS) else os.path.getmtime(p)) for p in paths))
    tables, links, notes = _load(*source)
    for n in notes:
        st.caption(f"ℹ️ {n}")
    if not tables:
        st.warning("None of the files contain a table.")
        return
    tab_model, tab_join, tab_sql, tab_bi = lazy_tabs("model_tab", {"1️⃣ Tables and connections": ("model_l_",), "2️⃣ One joined table": ("model_j_",),
                                                                  "3️⃣ SQL": ("model_s_",), "4️⃣ Power BI (DAX)": ("model_b_",)}, repr(source))
    key = f"model_links_{abs(hash(source))}"
    if tab_model.open:
        with tab_model:
            st.dataframe(dm.overview(tables, links), hide_index=True, width="stretch")
            st.graphviz_chart(_diagram(tables, st.session_state.get(f"{key}_kept", links)), width="stretch")
            st.markdown("**Connections**")
            links = _edit(tables, links, key)
            st.session_state[f"{key}_kept"] = links
            for k in links:
                if k.missing > 0.02:
                    st.warning(f"{k.text}: {k.missing:.1%} of the rows point to something not found in {k.to}. Sums per {k.to} will be incomplete.")
            facts_ = sorted({k.table for k in links} - {k.to for k in links})
            if len(facts_) > 1:
                st.info(f"{' and '.join(facts_)} are separate event tables. Never connect them directly: sum each one per shared lookup, or rows are counted twice.")
            if not links and len(tables) > 1:
                st.info("Found no connections. Add a row above if you know which columns belong together.")
    links = st.session_state.get(f"{key}_kept", links)

    if not (tab_join.open or tab_sql.open or tab_bi.open):
        return
    with (tab_join if tab_join.open else tab_sql if tab_sql.open else tab_bi):
        names = list(tables)
        start = st.selectbox("Table with the events", names, index=names.index(dm.main_table(tables, links)), key="model_j_start" if tab_join.open else "model_s_start" if tab_sql.open else "model_b_start", help=tip("model_start"))
        joined, more, parts = _joined(tables, links, start, source)
        pick = lambda label, k, default, where: where.selectbox(label, [None, *parts["options"]], index=0 if default is None else parts["options"].index(default) + 1,
                                                               format_func=lambda c: "None" if c is None else c, key=k, help=tip("model_parts"))
        if tab_join.open:
            for n in more:
                st.warning(n)
            a, b, c = st.columns(3)
            a.metric("Rows", f"{len(joined):,}", help="Always the same number of rows as in the event table.")
            b.metric("Columns", joined.shape[1], help=tip("Columns"))
            c.metric("Tables used", 1 + len({k.to for k in links if k.active and _reached(links, start, k)}), help="The event table and the lookups it reaches.")
            st.markdown("**Calculate the amount** when the rows have a quantity but no amount")
            c1, c2, c3 = st.columns(3)
            quantity, price, cost = pick("Count", "model_j_q", parts["quantity"], c1), pick("× Price", "model_j_p", parts["price"] if parts["quantity"] else None, c2), pick("× Cost per unit", "model_j_c", parts["cost"] if parts["quantity"] else None, c3)
            out = joined.copy()
            if quantity and price:
                out[AMOUNT] = out[quantity] * out[price]
            if quantity and cost:
                out[COST] = out[quantity] * out[cost]
                if AMOUNT in out and quantity and price:
                    out["Margin"] = out[AMOUNT] - out[COST]
            if quantity and price:
                st.caption(f"Amount = {quantity} × {price} = {out[AMOUNT].sum():,.0f} in total. Check against a known sum before you use the number.")
            st.dataframe(out.head(200), hide_index=True, width="stretch")
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            name = c1.text_input("Name of the table", start, key="model_j_name", help=tip("model_name"))
            c2.button("Use in the whole app", type="primary", key="btn_model_use", on_click=_use, args=(out, name), help=tip("btn_model_use"))
        elif tab_sql.open:
            dates = infer.date_columns(tables[start])
            value = next((c for c in infer.measures(tables[start].iloc[:50_000]) if c in parts["options"]), None)
            examples = dm.sql_examples(tables, links, start, value, dates[0] if dates and pd.api.types.is_datetime64_any_dtype(tables[start][dates[0]]) else None)
            which = st.selectbox("Start from an example", list(examples), key="model_s_example", help=tip("model_sql"))
            query = st.text_area("SQL (DuckDB)", examples[which], height=190, key=f"model_s_q_{start}_{which}", help="The table names are the same as in the first tab. The query can only read.")
            if st.button("Run", type="primary", key="btn_model_sql", help=tip("btn_model_sql")):
                try:
                    got = run_sql(tables, query)
                    st.dataframe(got.head(5000), hide_index=True, width="stretch")
                    st.caption(f"{len(got):,} rows" + (", showing the first 5,000" if len(got) > 5000 else ""))
                except Exception as e:
                    st.error(f"The query failed: {e}")
        else:
            c0, c1, c2, c3 = st.columns(4)
            dates = [d for d in infer.date_columns(tables[start]) if pd.api.types.is_datetime64_any_dtype(tables[start][d])]
            day = c0.selectbox("Date", [*dates, None], format_func=lambda c: "None" if c is None else c, key="model_b_date", help=tip("biz_date"))
            quantity, price, cost = pick("Count", "model_b_q", parts["quantity"], c1), pick("× Price", "model_b_p", parts["price"] if parts["quantity"] else None, c2), pick("× Cost per unit", "model_b_c", parts["cost"] if parts["quantity"] else None, c3)
            value = None
            if not (quantity and price):
                value = st.selectbox("Amount to sum", [None, *[c for c in parts["options"] if c in tables[start]]], format_func=lambda c: "Count rows" if c is None else c, key="model_b_v", help=tip("biz_amount"))
            try:
                text = dm.dax(tables, links, start, day, quantity, price, cost, value)
            except KeyError as e:
                st.error(f"The column {e} does not exist in the model.")
                return
            st.caption("Relationships, date table and measures with the same names as in the files. The values have not been checked in Power BI, so compare the total with the tab One joined table.")
            st.code(text, language="sql")
            st.download_button("Download", text, f"{start}.dax", key="btn_model_dax", help=tip("btn_model_dax"))


def _reached(links: list, start: str, link) -> bool:
    seen, queue = {start}, [start]
    while queue:
        t = queue.pop()
        for k in links:
            if k.active and k.table == t and k.to not in seen:
                seen.add(k.to)
                queue.append(k.to)
    return link.to in seen
