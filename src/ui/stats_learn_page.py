"""Statistics: where to start, tests from typed numbers, what a confidence level means, and the Excel formulas."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import stats_learn as sl
from src import stats_tests as t
from src import viz_style as ft
from src.glossary import tip

MEAN, PAIRED, MEANS, SHARE, SHARES = "One mean", "The same rows measured twice", "Two means", "One share", "Two shares"


def guide() -> None:
    with st.expander("Where do I start?"):
        st.dataframe(pd.DataFrame(sl.GUIDE, columns=["Your question", "Tab", "What you get"]), hide_index=True, width="stretch")
        st.caption("The usual order: describe the rows you have, decide what you want to know, estimate or test it, and only then predict. If you have every row, such as the full accounts, a difference is a fact and needs no test.")


def steps(r: t.Test, null: str, show) -> None:
    """The test one step at a time, the chance of missing something, and the formulas."""
    with st.expander("How it is calculated, step by step"):
        st.markdown("\n".join(f"- **{a}:** {b}" for a, b in sl.steps(r, null, show)))
        st.markdown("**Could the test miss a real difference?**", help=tip("stat_miss"))
        scale = 100 if r.share else 1
        start = max(abs(r.estimate - r.null), 2 * r.se) * scale
        size = st.number_input("A difference that would matter" + (" (percentage points)" if r.share else ""), min_value=0.0, value=float(f"{start:.3g}"), format="%.6g", key=f"stat_m_size_{r.what}_{r.null}", help=tip("stat_m_size"))
        if size > 0:
            miss = sl.missed(r, size / scale)
            st.markdown(f"If the real difference is **{size:g}**, a test like this misses it **{miss:.0%}** of the time (type II error)." + (" Collect more rows before you conclude that nothing is there." if miss > 0.2 and not r.found else ""))
    formulas(sl.test_formulas(r), {}, f"test_{r.what}")


def formulas(rows: list, columns: dict, key: str) -> None:
    with st.expander("The same in Excel"):
        st.dataframe(pd.DataFrame([(a, b, f"{float(c):,.6g}") for a, b, c in rows], columns=["What", "Formula", "Result"]), hide_index=True, width="stretch")
        note = f" The column has more than {sl.MOST:,} rows, so the first {sl.MOST:,} are used." if any(len(c) > sl.MOST for c in columns.values()) else ""
        st.caption("The formulas are in English. In the workbook, Excel shows them in your own language." + (" The data is in column A" + (" and B" if len(columns) > 1 else "") + ", from row 2." if columns else "") + note)
        st.download_button("Download with the formulas", lambda: sl.workbook(rows, columns), "statistics.xlsx", key=f"btn_stat_excel_{key}", on_click="ignore", help=tip("btn_stat_excel"))


def _coverage_chart(got: pd.DataFrame, mean: float, title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for hit, color in ((True, ft.TEAL), (False, ft.NEGATIVE)):
        d = got[got.Hit == hit]
        ax.vlines(d.index + 1, d.From, d.To, color=color, lw=1.6)
        ax.plot(d.index + 1, d.Mean, "o", color=color, ms=2.6)
    ax.axhline(mean, color=ft.INK, lw=1.2, ls="--")
    ft.style_axes(ax, title, subtitle, xlabel="Sample number", grid_axis="y")
    fig.tight_layout()
    return fig


def coverage(s: pd.Series, size: int) -> None:
    st.markdown("**What does a confidence level mean?**", help=tip("stat_v_level"))
    level = st.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_v_level", help=tip("stat_v_level"))
    try:
        got = sl.coverage(s, size, level)
    except ValueError as e:
        st.info(str(e))
        return
    hits = int(got.Hit.sum())
    fig = _coverage_chart(got, float(s.mean()), f"{hits} of 100 intervals hit the real mean", f"One interval per sample of {size} rows · red ones miss · the dashed line is the mean of all the rows")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"In the long run about {level:.0%} hit. You normally have only one sample, and cannot see whether yours is one of those that miss." + (" The numbers are skewed or the samples small, so fewer hit than promised." if hits < 100 * level - 8 else ""))


def calculator(answer, show) -> None:
    """`answer` shows a test the same way as for the rows of a file."""
    st.caption("For numbers from a report, an article or an exercise, when you do not have the rows. The open file is not used here.")
    a, b, c = st.columns([3, 2, 2])
    what = a.selectbox("What do you have?", [MEAN, PAIRED, MEANS, SHARE, SHARES], key="stat_k_what", help=tip("stat_k_what"))
    level = b.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_k_level", help=tip("stat_t_level"))
    tail = t.TAILS[c.selectbox("Alternative hypothesis", list(t.TAILS), key="stat_k_tail", help=tip("stat_t_tail"))]
    number = lambda box, label, value, key, **more: box.number_input(label, value=value, key=f"stat_k_{key}", help=tip(f"stat_k_{key.split('_')[0]}"), **more)
    try:
        if what in (MEAN, PAIRED):
            box = st.columns(4)
            of = " of the differences" if what == PAIRED else ""
            mean, sd, n = number(box[0], f"Mean{of}", 2.0 if of else 102.0, f"mean_{what}", format="%.6g"), number(box[1], f"Standard deviation{of}", 5.0 if of else 15.0, f"sd_{what}", min_value=0.0, format="%.6g"), number(box[2], "Rows", 40, f"n_{what}", min_value=1)
            null = number(box[3], "Compare with", 0.0 if of else 100.0, f"null_{what}", format="%.6g")
            r, said = sl.mean_from(mean, sd, int(n), null, tail, level), f"The mean{of} is {show(null)}"
        elif what == MEANS:
            got = []
            for g, start in (("A", (102.0, 15.0, 40)), ("B", (97.0, 14.0, 45))):
                box = st.columns(3)
                got += [number(box[0], f"Mean {g}", start[0], f"mean_{g}", format="%.6g"), number(box[1], f"Standard deviation {g}", start[1], f"sd_{g}", min_value=0.0, format="%.6g"), int(number(box[2], f"Rows {g}", start[2], f"n_{g}", min_value=1))]
            r, said = sl.two_means_from(*got, tail=tail, level=level), "A and B have the same mean"
        else:
            got = []
            for g, start in (("A", (58, 100)), ("B", (45, 100)))[: 1 if what == SHARE else 2]:
                box = st.columns(3)
                name = "" if what == SHARE else f" {g}"
                n = int(number(box[1], f"Rows{name}", start[1], f"n_s{g}", min_value=1))
                hits = int(number(box[0], f"Hits{name}", start[0], f"hits_{g}", min_value=0))
                if hits > n:
                    raise ValueError("There cannot be more hits than rows.")
                got += [hits, n]
            if what == SHARE:
                null = number(box[2], "Compare with (%)", 50.0, "null_share", min_value=0.1, max_value=99.9) / 100
                r, said = t.share_test(*got, null, tail, level), f"The share is {null:.1%}"
            else:
                r, said = t.two_shares(*got, tail=tail, level=level), "A and B have the same share"
    except ValueError as e:
        st.info(str(e))
        return
    answer(r, said, "Share" if r.share else "Value")
