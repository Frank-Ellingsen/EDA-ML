"""PyGWalker as a stand-alone page: build charts with the mouse. It runs in the browser and nothing leaves the machine."""
import numpy as np
import pandas as pd
import streamlit as st

from src.ui.cache import cache_data

MOST_VALUES = 1_000_000      # rows times columns the browser gets. More makes it slow or stops it

# The page may only use what is inside it. PyGWalker's own page fetches logos and a style sheet from other servers
ONLY_LOCAL = ("<meta http-equiv=\"Content-Security-Policy\" content=\"default-src data: blob: 'unsafe-inline' 'unsafe-eval'; "
              "form-action 'none'\">")


def sample(df):
    """All rows, or a random sample in the original order when the table is too large for the browser."""
    most = max(1, MOST_VALUES // max(1, df.shape[1]))
    return df if len(df) <= most else df.sample(most, random_state=0).sort_index()


def plain(df):
    """The same values in types PyGWalker can write. It leaves gaps in categories and infinite numbers as text the browser cannot read."""
    def column(s):
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(s.cat.categories.dtype if s.notna().all() or s.cat.categories.dtype.kind in "fM" else object)
        if isinstance(s.dtype, pd.PeriodDtype):
            s = s.dt.to_timestamp()
        return s.replace([np.inf, -np.inf], np.nan) if s.dtype.kind == "f" else s
    return pd.concat([column(df.iloc[:, i]) for i in range(df.shape[1])], axis=1)      # by position: names can be repeated


@cache_data(show_spinner="Opening PyGWalker...", max_entries=2)
def page(df) -> str:
    """
    Remembered, so that a chart being made is not lost when something else on the page changes. PyGWalker's own Streamlit
    part is not used: it needs the Tornado server, which Streamlit no longer has.
    """
    import pygwalker as pyg      # takes seconds to load, and only this tool uses it
    from pygwalker.services.global_var import GlobalVarManager

    GlobalVarManager.set_privacy("offline")      # otherwise it asks its maker's server for updates
    return ONLY_LOCAL + pyg.to_html(plain(df))


def render(df):
    if df.empty:
        st.info("The table has no rows to draw.")
        return
    shown = sample(df)
    if len(shown) < len(df):
        st.warning(f"The table is too large for this tool, so it gets a random sample of {len(shown):,} of {len(df):,} rows. "
                   "Averages and shares are about right, but sums and counts are too low. Use Data Grouping & Aggregations for totals.")
    try:
        html = page(shown)
    except ImportError:
        st.info("PyGWalker is not installed in this environment. Install it with `pip install pygwalker`.")
    except Exception as e:
        st.error(f"PyGWalker could not open this table: {e}")
    else:
        st.iframe(html, height=950, alt="Interactive PyGWalker chart builder")
