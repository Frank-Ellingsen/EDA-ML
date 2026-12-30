"""Explore data: Chart Finder. Purpose -> charts that fit the data -> the chart on the user's own data."""
import io
from types import SimpleNamespace

import plotly.graph_objects as go
import streamlit as st

from src.glossary import tip
from src import chart_finder as cf
from src import time_profile as tp
from src.ui import facts

_HOW = {"sum": "Sum", "mean": "Mean", "count": "Number of rows", "last": "Last value"}
_LABEL = {"date": "Date", "cat": "Category", "cat2": "Second category", "pair": "Two-value column", "num": "Measure",
          "num2": "Second measure", "num3": "Third measure (size)"}


def _guess(role: str, options: list, budget: dict | None) -> int:
    """Budget is the natural reference for actuals; otherwise the first column not already used."""
    hit = (budget or {}).get({"num": "actual", "num2": "budget"}.get(role))
    return options.index(hit) if hit in options else 0


def render(df):
    st.subheader("5. Chart Finder", help=tip("H: 5. Chart Finder"))
    st.caption("Start with what you want to show. The charts are drawn on your own data. Based on the FT Visual Vocabulary "
               "and '60 Ways to Visualize Time' (the Time number refers to that list).")
    roles = cf.column_roles(df)
    purpose = st.radio("What do you want to show?", list(cf.PURPOSES), horizontal=True, key="cf_purpose", help=tip("cf"))
    st.markdown(f"*{cf.PURPOSES[purpose]}*")

    charts = [c for c in cf.CHARTS if c.purpose == purpose]
    lacks = {c.name: cf.missing_roles(c, roles) for c in charts}
    fits = {c.name: c for c in charts if not lacks[c.name]}
    if len(fits) < len(charts):
        with st.expander(f"{len(charts) - len(fits)} of {len(charts)} charts do not fit this dataset"):
            for name, what in lacks.items():
                if what:
                    st.markdown(f"- **{name}** needs {' and '.join(what)}")
    if not fits:
        st.info("None of the charts for this purpose fit the dataset. Try another purpose.")
        return
    chart = fits[st.radio("Chart", list(fits), horizontal=True, key=f"cf_chart_{purpose}", help=tip("cf_2"))]
    good, bad = st.columns(2)
    good.markdown(f"✅ **Use it:** {chart.use}")
    bad.markdown(f"⚠️ **Avoid it:** {chart.avoid}" + (f"  \n:gray[Time {chart.time_no}]" if chart.time_no else ""))

    chosen, budget = {}, facts.budget_columns(df) or {}
    needs = () if chart.draw is cf.correlation_matrix else chart.needs
    pickers = list(needs) + (["how"] if chart.combine else []) + (["freq"] if "date" in needs else [])
    boxes = st.columns(max(len(pickers), 1))
    for box, role in zip(boxes, needs):
        taken = [v for r, v in chosen.items() if r != "date"]
        options = [o for o in roles[role] if o not in taken]
        # A two-value column is chosen after the category, so leave one for it
        if role == "cat" and "pair" in needs and len(roles["pair"]) == 1:
            options = [o for o in options if o != roles["pair"][0]]
        if not options:
            st.info(f"No column left for '{_LABEL[role]}'. Choose another column in the other fields.")
            return
        chosen[role] = box.selectbox(_LABEL[role], options, index=_guess(role, options, budget),
                                     key=f"cf_{role}_{chart.name}", help=tip("cf_2"))
    how, freq = "mean", "Day"
    if chart.combine:
        box = boxes[len(needs)]
        options = [h for h in _HOW if h != "last" or "date" in needs]
        kind = facts.measure_kind(df, roles["date"][0], chosen["num"]) if roles["date"] else None
        running = kind is not None and kind.how == "last" and "date" not in needs
        best = "sum" if running or purpose == "Part-to-whole" else kind.how if kind and "date" in needs else "mean"
        how = box.selectbox("Combine rows by", options, index=options.index(best) if best in options else 0,
                            format_func=_HOW.get, key=f"cf_how_{chart.name}_{chosen['num']}", help=tip("cf_how"))
    if roles["date"] and "date" not in needs:
        # Rows that are not reported yet are left out for every measure, so actuals and budget cover the same months
        known = facts.leave_out_unreported(df, roles["date"][0], "cf_unreported_one")
        nums = [chosen[r] for r in ("num", "num2", "num3") if r in chosen]
        df = df if known is df else known.dropna(subset=[n for n in nums if known[n].isna().sum() > df[n].isna().sum()])
        if chart.combine and running:
            df, day = cf.one_date(df, roles["date"][0], chosen["num"])
            st.caption(f"{chosen['num']} is a running total ({kind.reason}), so only the rows from {day:%d %b %Y} are used.")
    if "date" in needs:
        df = facts.leave_out_unreported(df, chosen["date"], "cf_unreported").copy()
        df[chosen["date"]] = facts.parsed(df[chosen["date"]])
        if chart.draw not in (cf.cycle, cf.calendar):
            options = list(tp.FREQUENCIES)
            best = options.index(tp.suggest_frequency(df[chosen["date"]]))
            if len(needs) > 2 and "cat" in needs:       # several groups need fewer periods to stay readable
                span = (df[chosen["date"]].max() - df[chosen["date"]].min()).days
                best = max(best, options.index("Month") if span > 90 else 0)
            freq = boxes[-1].selectbox("Period", options, index=best, key=f"cf_freq_{chosen['date']}_{len(needs)}",
                help=tip("cf_freq"))
            if how in ("sum", "count"):
                whole, cut = cf.drop_incomplete(df, chosen["date"], freq)
                if cut and st.checkbox(f"Leave out {' and '.join(cut)}: the data covers only part of it", value=True,
                                       key=f"cf_whole_{chosen['date']}", help=tip("cf_whole")):
                    df = whole
    try:
        fig = cf.tidy(chart.draw(df, SimpleNamespace(
            **chosen, how=how, freq=freq,
            versus_budget=(chosen.get("num"), chosen.get("num2")) == (budget.get("actual"), budget.get("budget")))))
    except ValueError as e:
        st.info(f"This chart cannot be drawn with these choices. {e}")
        return
    if isinstance(fig, go.Figure):
        st.plotly_chart(fig, theme=None, key="finder_plot")
        st.caption("Download: use the camera in the corner of the chart.")
        return
    st.pyplot(fig)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=160, bbox_inches="tight")
    st.download_button("Download PNG", png.getvalue(), f"{chart.name.lower().replace(' ', '_').replace('/', '-')}.png",
                       "image/png", key="finder_png", help=tip("finder_png"))
