"""Report: the analysis as a report for others, with texts that can be changed."""
from dataclasses import replace
from datetime import date

import pandas as pd
import streamlit as st

from src import report as rp
from src.glossary import tip
from src.ui import business_page
from src.ui.cache import cache_data


@cache_data(show_spinner="Making the findings …", max_entries=6)
def _findings(df, d, roles, name, periods, incomplete, _status, at, dims, high):
    return rp.findings(df, d, roles, name, periods, incomplete, _status, dims, high)


def _notes(x, dataset: str) -> list:
    d, r = x.d, x.roles
    out = [f"Source: {dataset.replace(chr(92), '/').split('/')[-1]}, {len(d):,} rows from {d.t.min():%d %b %Y} to {d.t.max():%d %b %Y}."]
    if len(x.df) > len(d):
        out.append(f"{len(x.df) - len(d)} rows without a date or amount are not included.")
    if x.incomplete:
        out.append(f"Not complete and left out of the comparison: {', '.join(rp.name_of(p) for p in x.incomplete)}.")
    if x.note:
        out.append(x.note)
    if x.budget is not None:
        out.append("Variance = actual − budget. A positive variance means more than budgeted.")
    if r.customer and not r.order:
        out.append("Everything a customer buys on the same day counts as one purchase.")
    return out + ["The findings show what changed, not why."]


def render(df, dataset: str):
    x = business_page.setup(df, dataset)
    if x is None:
        return
    if x.status is None:
        st.info("The report needs a date column with at least one whole period.")
        return
    c1, c2 = st.columns([2, 1])
    title = c1.text_input("Title", f"{x.name}: status {rp.name_of(x.status.period)}", key=f"rep_title_{x.name}_{x.status.period}", help=tip("rep_title"))
    audience = c2.text_input("Who will read it?", key="rep_audience", placeholder="Management team", help=tip("rep_audience"))
    purpose = st.text_input("Which decision should it help with?", key="rep_purpose", placeholder="Should we buy more before next quarter?", help=tip("rep_purpose"))
    figures = rp.key_figures(x.name, x.status, x.high, x.budget)
    head = st.text_area("Main message", rp.headline(x.name, x.status), height=70, key=f"rep_head_{x.name}_{x.status.period}", help=tip("rep_head"))
    business_page.cards(figures, x.high)
    if not purpose:
        st.caption("💡 Write which decision the report is about. Then remove findings that do not help with it.")

    st.subheader("Findings", help="Only findings the data supports are included.")
    found = _findings(x.df, x.d, x.roles, x.name, x.periods, x.incomplete, x.status, x.status.period, x.dims, x.high)
    keep = []
    for f in found:
        key = f"{f.key}_{x.name}_{x.status.period}"
        with st.container(border=True):
            use = st.checkbox("Include", True, key=f"rep_use_{key}", help=tip("rep_use"))
            new = st.text_input("Heading", f.title, key=f"rep_t_{key}", help=tip("rep_finding"))
            text = st.text_area("Text", f.text, height=70, key=f"rep_x_{key}", help="Explain what the number means to the reader.")
            if f.image:
                st.image(f.image, width=760)
        if use:
            keep.append(replace(f, title=new, text=text))

    st.subheader("Actions", help=tip("rep_actions"))
    actions = st.data_editor(pd.DataFrame({"Actions": pd.Series(dtype=str), "Responsible (role)": pd.Series(dtype=str), "Deadline": pd.Series(dtype="datetime64[ns]")}), num_rows="dynamic", hide_index=True, width="stretch", key="rep_actions",
                             column_config={"Deadline": st.column_config.DateColumn(format="DD MMM YYYY"), "Actions": st.column_config.TextColumn(width="large")})
    r = rp.Report(title, head, purpose, audience, figures, keep, _notes(x, dataset), actions, date.today())
    st.divider()
    c1, c2 = st.columns(2)
    file = "".join(ch if ch.isalnum() or ch in " -_" else "" for ch in title).strip() or "report"
    c1.download_button("Download HTML", lambda: rp.to_html(r).encode("utf-8"), f"{file}.html", "text/html", key="btn_rep_html", help="One file that opens in the browser, can be sent by email and printed as PDF.")
    c2.download_button("Download PowerPoint", lambda: rp.to_pptx(r), f"{file}.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", key="btn_rep_pptx", help="One slide per finding. Text and tables can be edited, the charts are images.")
