"""Cached answers from src.infer, so each dataset is examined once and not on every click."""
import pandas as pd
import streamlit as st

from src import infer
from src import time_profile as tp
from src.ui.cache import cache_data

_cache = cache_data(show_spinner=False, max_entries=64)


@_cache
def parsed(dates: pd.Series) -> pd.Series:
    """Reading text dates takes seconds on long files."""
    return infer.parse_dates(dates)


@_cache
def measures(df: pd.DataFrame) -> list:
    return infer.measures(df)


@_cache
def class_targets(df: pd.DataFrame) -> list:
    return infer.class_targets(df)


@_cache
def line_columns(df: pd.DataFrame, date) -> list:
    return infer.line_columns(df, date)


@_cache
def measure_kind(df: pd.DataFrame, date, value) -> infer.Kind:
    return infer.measure_kind(df, date, value, line_columns(df, date))


@_cache
def budget_columns(df: pd.DataFrame) -> dict | None:
    return infer.budget_columns(df)


@_cache
def _hidden(df: pd.DataFrame, date) -> tuple:
    return tp.hide_unreported(df, date)


def leave_out_unreported(df: pd.DataFrame, date, key: str) -> pd.DataFrame:
    """Empties amounts that look unreported. The assumption is shown and can be switched off."""
    out, last = _hidden(df, date)
    if not last:
        return df
    text = "; ".join(f"{', '.join(str(c) for c in last if last[c] == d)} after {d:%d %b %Y}" for d in sorted(set(last.values())))
    use = st.checkbox("Treat the zeros at the end as not reported yet", value=True, key=key,
                      help="These columns are 0 in every row of the last dates, while other amounts go on.")
    st.caption(f"{'Left out as not reported yet' if use else 'Counted as real zeros'}: {text}.")
    return out if use else df
