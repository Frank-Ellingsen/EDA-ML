"""Explanations on the headings of result tables."""
import streamlit as st

from src.glossary import HEADINGS, TERMS, tip


def headings(table) -> dict:
    """column_config with a hover text for each heading the glossary knows. For the app's own results, not the user's columns."""
    names = getattr(table, "data", table).columns
    known = {c: HEADINGS.get(c, c) for c in names if isinstance(c, str)}
    return {c: st.column_config.Column(help=tip(t)) for c, t in known.items() if t in TERMS}


def dates(df) -> dict:
    """column_config that shows a date without 00:00:00 when no row in the column has a time of day."""
    out = {}
    for c in df.select_dtypes(["datetime", "datetimetz"]):
        v = df[c].dropna()
        if len(v) and (v == v.dt.normalize()).all():
            out[c] = st.column_config.DateColumn(format="YYYY-MM-DD")
    return out
