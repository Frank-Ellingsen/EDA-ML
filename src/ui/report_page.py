"""PART XII: the analysis as a report for others, with texts that can be changed."""
from dataclasses import replace
from datetime import date

import pandas as pd
import streamlit as st

from src import report as rp
from src.glossary import tip
from src.ui import business_page


@st.cache_data(show_spinner="Lager funnene …", max_entries=6)
def _findings(df, d, roles, name, periods, incomplete, _status, at, dims, high):
    return rp.findings(df, d, roles, name, periods, incomplete, _status, dims, high)


def _notes(x, dataset: str) -> list:
    d, r = x.d, x.roles
    out = [f"Kilde: {dataset.replace(chr(92), '/').split('/')[-1]}, {len(d):,} rader fra {d.t.min():%d.%m.%Y} til {d.t.max():%d.%m.%Y}.".replace(",", " ", 1)]
    if len(x.df) > len(d):
        out.append(f"{len(x.df) - len(d)} rader uten dato eller beløp er ikke med.")
    if x.incomplete:
        out.append(f"Ikke komplett og holdt utenfor sammenligningen: {', '.join(rp.name_of(p) for p in x.incomplete)}.")
    if x.note:
        out.append(x.note)
    if x.budget is not None:
        out.append("Avvik = faktisk − budsjett. Positivt avvik betyr mer enn budsjettert.")
    if r.customer and not r.order:
        out.append("Alt en kunde kjøper samme dag er regnet som ett kjøp.")
    return out + ["Funnene viser hva som endret seg, ikke hvorfor."]


def render(df, dataset: str):
    st.header("Rapport")
    x = business_page.setup(df, dataset)
    if x is None:
        return
    if x.status is None:
        st.info("Rapporten trenger en datokolonne med minst én hel periode.")
        return
    c1, c2 = st.columns([2, 1])
    title = c1.text_input("Tittel", f"{x.name}: status {rp.name_of(x.status.period)}", key=f"rep_title_{x.name}_{x.status.period}", help=tip("rep_title"))
    audience = c2.text_input("Hvem skal lese den?", key="rep_audience", placeholder="Ledergruppen", help=tip("rep_audience"))
    purpose = st.text_input("Hvilken beslutning skal den hjelpe med?", key="rep_purpose", placeholder="Skal vi øke innkjøpet før neste kvartal?", help=tip("rep_purpose"))
    figures = rp.key_figures(x.name, x.status, x.high, x.budget)
    head = st.text_area("Hovedbudskap", rp.headline(x.name, x.status), height=70, key=f"rep_head_{x.name}_{x.status.period}", help=tip("rep_head"))
    business_page.cards(figures, x.high)
    if not purpose:
        st.caption("💡 Skriv hvilken beslutning rapporten gjelder. Ta så bort funn som ikke hjelper med den.")

    st.subheader("Funn", help="Bare funn som dataene har grunnlag for, er tatt med.")
    found = _findings(x.df, x.d, x.roles, x.name, x.periods, x.incomplete, x.status, x.status.period, x.dims, x.high)
    keep = []
    for f in found:
        key = f"{f.key}_{x.name}_{x.status.period}"
        with st.container(border=True):
            use = st.checkbox("Ta med", True, key=f"rep_use_{key}", help=tip("rep_use"))
            new = st.text_input("Overskrift", f.title, key=f"rep_t_{key}", help=tip("rep_finding"))
            text = st.text_area("Tekst", f.text, height=70, key=f"rep_x_{key}", help="Forklar hva tallet betyr for leseren.")
            if f.image:
                st.image(f.image, width=760)
        if use:
            keep.append(replace(f, title=new, text=text))

    st.subheader("Tiltak", help=tip("rep_actions"))
    actions = st.data_editor(pd.DataFrame({"Tiltak": pd.Series(dtype=str), "Ansvarlig (rolle)": pd.Series(dtype=str), "Frist": pd.Series(dtype="datetime64[ns]")}), num_rows="dynamic", hide_index=True, width="stretch", key="rep_actions",
                             column_config={"Frist": st.column_config.DateColumn(format="DD.MM.YYYY"), "Tiltak": st.column_config.TextColumn(width="large")})
    r = rp.Report(title, head, purpose, audience, figures, keep, _notes(x, dataset), actions, date.today())
    st.divider()
    c1, c2 = st.columns(2)
    file = "".join(ch if ch.isalnum() or ch in " -_" else "" for ch in title).strip() or "rapport"
    c1.download_button("Last ned HTML", lambda: rp.to_html(r).encode("utf-8"), f"{file}.html", "text/html", key="btn_rep_html", help="Én fil som åpnes i nettleseren, kan sendes på e-post og skrives ut som PDF.")
    c2.download_button("Last ned PowerPoint", lambda: rp.to_pptx(r), f"{file}.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", key="btn_rep_pptx", help="Ett lysbilde per funn. Tekst og tabeller kan endres, figurene er bilder.")
