"""Statistics: from describing a column to testing a question and fitting a line."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

from src import infer, model_checks
from src import stats_learn as sl
from src import stats_tests as t
from src import viz_stats as viz
from src import viz_style as ft
from src.glossary import tip
from src.ui.tables import headings
from src.ui import facts, stats_learn_page
from src.ui.lazy_tabs import lazy_tabs

ONE, PAIR, TWO, MANY, SHARE, SHARES, LINK = (
    "Does the mean differ from a given number?", "Do two measurements on the same row differ?", "Do two groups have different means?", "Do several groups have different means?",
    "Does a share differ from a given number?", "Do two groups have different shares?", "Are two categories related?")
METHOD = {ONE: "t-test, one sample", PAIR: "Paired t-test", TWO: "Welch's t-test", MANY: "Welch's analysis of variance (ANOVA)", SHARE: "z-test for a share",
          SHARES: "z-test for two shares", LINK: "Chi-square test"}
FEW = 30


def _num(v, share=False, sign=False) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:{'+' if sign else ''}.1%}" if share else f"{v:{'+' if sign else ''},.4g}" if abs(v) < 1e4 else f"{v:{'+' if sign else ''},.0f}"


def _span(low, high, share=False) -> str:
    if not np.isfinite(low):
        return f"under {_num(high, share)}"
    if not np.isfinite(high):
        return f"over {_num(low, share)}"
    return f"{_num(low, share)} to {_num(high, share)}"


def _numbers(df) -> list:
    return [c for c in facts.measures(df) if df[c].nunique() > 1]


def _groups(df) -> list:
    """Columns that split the rows in a few groups, the fewest groups first."""
    return sorted((c for c in df.columns if 2 <= df[c].nunique() <= FEW and df[c].nunique() < len(df) / 2), key=lambda c: df[c].nunique())


def _show(fig):
    st.pyplot(fig)
    ft.close_all()


def _checks(rows: list):
    bad = [r for r in rows if r[1] != t.OK]
    with st.expander("✅ The assumptions look fine" if not bad else f"⚠️ {len(bad)} of {len(rows)} assumptions to look at", expanded=bool(bad)):
        st.dataframe(pd.DataFrame(rows, columns=["Assumption", "Status", "Meaning"]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- describe

def _describe(df, nums, cats):
    options = nums + [c for c in df.columns if c not in nums and 1 < df[c].nunique() <= 1000]
    if not options:
        st.info("Every column has the same value in each row, or only different texts. There is nothing to describe.")
        return
    col = st.selectbox("Column", options, key="stat_d_col", help=tip("stat_d_col"))
    if col not in nums:
        table = t.frequency(df[col])
        a, b, c = st.columns(3)
        a.metric("Distinct values", f"{len(table):,}", help=tip("Unique values"))
        b.metric("Most common value (mode)", str(table.Value[0])[:30], help=tip("Mode"))
        c.metric("Share of the rows", f"{table.Share[0]:.1%}", help="How large a share of the rows has the most common value.")
        left, right = st.columns([2, 3])
        left.dataframe(table.style.format({"Count": "{:,}", "Share": "{:.1%}", "Cumulative": "{:.1%}"}), hide_index=True, width="stretch", column_config=headings(table))
        with right:
            _show(ft.ranked_barh(table.set_index("Value").Count, title=f"{table.Value[0]} is most common", subtitle="Rows per value", fmt="{:,.0f}"))
        return
    s = df[col]
    d = t.describe(s)
    st.markdown("**The middle**", help="Three measures of a typical value.")
    a, b, c, e = st.columns(4)
    a.metric("Mean", _num(d["mean"]), help=tip("Mean"))
    b.metric("Median", _num(d["median"]), help=tip("Median"))
    c.metric("Mode", _num(d["mode"]) + (f" (+{d['modes'] - 1})" if d["mode"] is not None and d["modes"] > 1 else ""), help=tip("Mode"))
    e.metric("Skewness", f"{d['skew']:+.2f}", help=tip("Skewness"))
    st.markdown("**The spread**", help="How different the values are.")
    a, b, c, e, f = st.columns(5)
    a.metric("Standard deviation", _num(d["sd"]), help=tip("Standard deviation"))
    b.metric("Variance (s²)", _num(d["var"]), help=tip("Variance (s²)"))
    c.metric("Interquartile range", _num(d["iqr"]), help=tip("Interquartile range"))
    e.metric("Range", _num(d["range"]), help=tip("Range"))
    f.metric("Coefficient of variation", f"{d['cv']:.0%}" if d["cv"] is not None else "–", help=tip("Coefficient of variation"))
    if d["sd"] and abs(d["mean"] - d["median"]) > 0.2 * d["sd"]:
        st.info(f"The mean ({_num(d['mean'])}) and the median ({_num(d['median'])}) differ because the numbers are skewed. The median describes a typical row best.")
    st.caption(f"{d['n']:,} rows with a value, {d['missing']:,} without. {d['outliers']:,} outliers by the box plot rule.")
    bins = st.slider("Number of intervals", 5, 60, int(np.clip(np.sqrt(d["n"]), 8, 30)), key="stat_d_bins", help=tip("stat_d_bins"))
    left, right = st.columns([3, 2])
    with left:
        _show(viz.spread_chart(s, d, bins))
    right.dataframe(t.frequency(s, bins).style.format({"Count": "{:,}", "Share": "{:.1%}", "Cumulative": "{:.1%}"}), hide_index=True, width="stretch", height=380)
    stats_learn_page.formulas(sl.column_formulas(s), {col: s}, "describe")
    groups = [None, *[c for c in cats if c != col]]
    by = st.selectbox("Compare groups", groups, format_func=lambda c: "None" if c is None else str(c), key="stat_d_by", help=tip("stat_d_by"))
    if by:
        g = df[[by, col]].dropna().groupby(by, observed=True)[col]
        table = pd.DataFrame({"Rows": g.size(), "Mean": g.mean(), "Median": g.median(), "Standard deviation": g.std(), "Min": g.min(), "Max": g.max()})
        left, right = st.columns([3, 2])
        with left:
            _show(ft.grouped_distribution(df, by, col))
        right.dataframe(table.sort_values("Median", ascending=False).style.format({c: "{:,.4g}" for c in table} | {"Rows": "{:,}"}), width="stretch", column_config=headings(table))


# ---------------------------------------------------------------- probability

def _probability(df, nums):
    col = st.selectbox("Column", nums, key="stat_n_col", help=tip("stat_n_col"))
    s, fit = df[col], t.normal_fit(df[col])
    if fit["fits"]:
        st.success(f"The normal curve fits: it is off by at most {100 * fit['gap']:.0f} percentage points when you read off a probability.")
    else:
        st.warning(f"The normal curve fits badly: it can be off by {100 * fit['gap']:.0f} percentage points. Use the share counted in the data.")
    st.markdown("**How likely is a value in an interval?**", help=tip("Normal distribution"))
    a, b, c, d = st.columns(4)
    low = a.number_input("From", value=None, key=f"stat_n_low_{col}", placeholder="no lower limit", help="Leave empty for everything below the upper limit.")
    high = b.number_input("To", value=float(f"{fit['mean'] + fit['sd']:.4g}"), key=f"stat_n_high_{col}", help="Leave empty for everything above the lower limit.")
    if low is not None and high is not None and low > high:
        st.warning("From must be less than To.")
        return
    curve, seen = t.share_between(s, low, high)
    c.metric("By the normal curve", f"{curve:.1%}", help=tip("Normal distribution"))
    d.metric("Counted in the data", f"{seen:.1%}", help="The share of the rows that really are in the interval.")
    _show(viz.normal_chart(s, fit, low, high))
    left, right = st.columns(2)
    with left:
        st.markdown("**The 68–95–99.7 rule**", help=tip("68-95-99.7 rule"))
        st.dataframe(fit["rule"].style.format({"From": "{:,.4g}", "To": "{:,.4g}", "Normal distribution": "{:.1%}", "Your data": "{:.1%}"}), hide_index=True, width="stretch")
    with right:
        st.markdown("**From share to value, and from value to z**", help=tip("z-score"))
        x, y = st.columns(2)
        share = x.slider("Share of the rows below (%)", 1, 99, 95, key="stat_n_share", help=tip("stat_n_share")) / 100
        x.metric("Limit by the curve", _num(fit["mean"] + norm.ppf(share) * fit["sd"]), help="The value the normal curve says this many rows are below.")
        x.metric("Limit in the data", _num(float(s.quantile(share))), help="The value this many of your rows really are below.")
        value = y.number_input("Value", value=float(f"{s.max():.6g}"), key=f"stat_n_value_{col}", help="See how unusual one value is.")
        y.metric("z-score", f"{(value - fit['mean']) / fit['sd']:+.2f}", help=tip("z-score"))
        y.metric("Share of rows above", f"{(s.dropna() > value).mean():.2%}", help="Counted in the data.")
    stats_learn_page.formulas(sl.column_formulas(s, low, high), {col: s}, "probability")


# ---------------------------------------------------------------- central limit theorem

def _samples(df, nums):
    st.caption("The app draws 2,000 random samples from the column and calculates the mean of each. Drag the number and see what happens to the spread.")
    a, b = st.columns(2)
    col = a.selectbox("Column", nums, key="stat_c_col", help=tip("stat_c_col"))
    size = b.select_slider("Rows in each sample", [2, 5, 10, 20, 30, 50, 100, 200, 500, 1000], 30, key="stat_c_size", help=tip("stat_c_size"))
    s = df[col]
    means = t.sample_means(s, size)
    _show(viz.means_chart(s, means, size))
    a, b, c = st.columns(3)
    se = float(s.std(ddof=0) / np.sqrt(size))
    a.metric("Standard error", _num(se), help=tip("Standard error"))
    b.metric("Skewness of the rows", f"{s.skew():+.2f}", help=tip("Skewness"))
    c.metric("Skewness of the means", f"{pd.Series(means).skew():+.2f}", help="Close to 0 means the means are symmetric, even if the rows are not.")
    if abs(pd.Series(means).skew()) > 0.3:
        st.warning("The means are still skewed. Numbers this skewed need larger samples before t-tests and confidence intervals hold what they promise.")
    else:
        st.success("The means are roughly normally distributed, so confidence intervals and t-tests work with this many rows.")
    st.caption("Four times as many rows halve the standard error.")
    stats_learn_page.coverage(s, size)


# ---------------------------------------------------------------- tests

def _share_column(df, box, key):
    """A column and the value that counts as a hit."""
    options = [c for c in facts.class_targets(df) if df[c].nunique() <= FEW] or _groups(df)
    if not options:
        return None, None
    col = box[0].selectbox("Column with the answer", options, key=f"stat_{key}_col", help=tip("stat_share_col"))
    values = list(df[col].dropna().value_counts().index)
    # A 0/1 column asks about 1; otherwise about the rarer of two values, which is usually the event
    start = values.index(max(values)) if set(values) <= {0, 1} else (1 if len(values) == 2 else 0)
    return col, box[1].selectbox("Counts as a hit", values, index=start, key=f"stat_{key}_hit_{col}", help=tip("stat_share_hit"))


def _two_groups(df, box, key, options):
    options = [c for c in options if df[c].nunique() > 1]
    if not options:                      # the only column with groups can be the one that is measured
        raise ValueError("Needs another column that splits the rows into groups. Choose a different column to measure, or another question.")
    by = box[0].selectbox("Group by", options, key=f"stat_{key}_by", help=tip("stat_t_by"))
    names = list(df[by].dropna().value_counts().index)
    a = box[1].selectbox("Group A", names, key=f"stat_{key}_a_{by}", help=tip("stat_t_a"))
    b = box[2].selectbox("Group B", [n for n in names if n != a], key=f"stat_{key}_b_{by}", help=tip("stat_t_b"))
    return by, a, b


def _tests(df, nums, cats):
    a, b, c = st.columns([3, 2, 2])
    ask = a.selectbox("What do you want to know?", list(METHOD), index=2 if nums and cats else 0, key="stat_t_ask", help=tip("stat_t_ask"))
    level = b.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_t_level", help=tip("stat_t_level"))
    tail = "two"
    if ask not in (MANY, LINK):
        tail = t.TAILS[c.selectbox("Alternative hypothesis", list(t.TAILS), key="stat_t_tail", help=tip("stat_t_tail"))]
    st.caption(f"Method: **{METHOD[ask]}**. Choose the question, direction and level before you look at the answer. If you try many columns until something shows, "
               f"about {1 - level:.0%} of the tests will give findings that are only chance.")
    if ask in (ONE, PAIR, TWO, MANY) and not nums or ask in (TWO, MANY, SHARES) and not cats:
        st.info("The dataset lacks the columns this question needs.")
        return
    try:
        if ask == MANY:
            _many(df, nums, cats, level)
        elif ask == LINK:
            _link(df, cats, level)
        else:
            result = _ask(df, nums, cats, ask, tail, level)
            if result:
                _answer(*result)
    except ValueError as e:
        st.info(str(e))


def _ask(df, nums, cats, ask, tail, level):
    """Reads the choices and returns (test, null hypothesis in words, axis label)."""
    if ask == ONE:
        a, b = st.columns(2)
        col = a.selectbox("Column", nums, key="stat_t_num", help=tip("Numeric"))
        null = b.number_input("Compare with", value=float(f"{df[col].median():.3g}"), key=f"stat_t_null_{col}", help=tip("stat_t_null"))
        return t.mean_test(df[col], null, tail, level, f"Mean of {col}"), f"The mean of {col} is {_num(null)}", col
    if ask == PAIR:
        if len(nums) < 2:
            raise ValueError("Needs two columns with numbers.")
        found = facts.budget_columns(df)
        first, second = (found["actual"], found["budget"]) if found else t.similar_pair(df, nums)
        a, b = st.columns(2)
        x = a.selectbox("Measurement A", nums, index=nums.index(first) if first in nums else 0, key="stat_t_pa", help=tip("stat_t_pa"))
        rest = [c for c in nums if c != x]
        y = b.selectbox("Measurement B", rest, index=rest.index(second) if second in rest else 0, key=f"stat_t_pb_{x}", help=tip("stat_t_pb"))
        st.caption(f"The difference is {x} − {y}. A positive number means that {x} is highest. The columns must measure the same thing in the same unit.")
        return t.paired_test(df[x], df[y], 0.0, tail, level), f"{x} and {y} are equal on average", f"{x} − {y}"
    if ask == TWO:
        box = st.columns(4)
        col = box[0].selectbox("Column", nums, key="stat_t_num2", help=tip("Numeric"))
        by, a, b = _two_groups(df, box[1:], "t2", [c for c in cats if c != col])
        return t.two_means(df[col][df[by] == a], df[col][df[by] == b], (str(a), str(b)), 0.0, tail, level), f"{col} has the same mean in {a} and {b}", col
    if ask == SHARE:
        box = st.columns(3)
        col, hit = _share_column(df, box, "s1")
        if col is None:
            raise ValueError("Needs a column with few different values.")
        null = box[2].number_input("Compare with (%)", 0.1, 99.9, 50.0, key="stat_s1_null", help=tip("stat_t_null")) / 100
        v = df[col].dropna()
        return t.share_test(int((v == hit).sum()), len(v), null, tail, level), f"The share {col} = {hit} is {null:.1%}", f"Share {hit}"
    box = st.columns(5)
    col, hit = _share_column(df, box, "s2")
    options = [c for c in cats if c != col]
    if col is None or not options:
        raise ValueError("Needs two columns with few different values.")
    by, a, b = _two_groups(df, box[2:], "s2", options)
    d = df[[col, by]].dropna()
    va, vb = d[col][d[by] == a], d[col][d[by] == b]
    return (t.two_shares(int((va == hit).sum()), len(va), int((vb == hit).sum()), len(vb), (str(a), str(b)), tail, level),
            f"The share {col} = {hit} is the same in {a} and {b}", f"Share {hit}")


def _verdict(found: bool, p: float, level: float, null: str):
    sure = f"p {t.show_p(p) if p < 0.001 else '= ' + t.show_p(p)}"
    if found:
        st.success(f"**The null hypothesis is rejected.** “{null}” fits badly with the data ({sure}, the limit is {1 - level:.2g}).")
    else:
        st.info(f"**The null hypothesis stands.** The data gives no basis for rejecting “{null}” ({sure}, the limit is {1 - level:.2g}). That does not prove it is true.")


def _answer(r: t.Test, null: str, label: str):
    _verdict(r.found, r.p, r.level, null)
    a, b, c, d = st.columns([3, 4, 2, 3])
    a.metric(r.what if len(r.what) < 28 else "Difference", _num(r.estimate, r.share, r.null == 0), help=f"{r.what}, calculated from {r.n}.")
    b.metric(f"{r.level:.0%} confidence interval", _span(r.low, r.high, r.share), help=tip("Confidence interval"))
    c.metric("p-value", t.show_p(r.p), help=tip("p-value"))
    d.metric(f"Effect size ({r.effect[2]})", f"{abs(r.effect[1]):.2f}", help=f"{r.effect[0]}. {tip('Effect size')}")
    if r.found and r.effect[2] == "trivial":
        st.warning("The difference is certain but very small. With many rows the test reacts to almost anything, so consider whether the size matters in practice.")
    left, right = st.columns(2)
    with left:
        row = pd.DataFrame([{"Group": r.what, "Mean": r.estimate, "From": r.low, "To": r.high}])
        _show(viz.interval_chart(row, "The null hypothesis is outside the interval" if r.found else "The null hypothesis is inside the interval", r.level, label, r.null, r.share))
        if r.groups is not None:
            _show(viz.interval_chart(r.groups, "Each group on its own", r.level, label, share=r.share))
    with right:
        _show(viz.test_chart(r))
    stats_learn_page.steps(r, null, lambda v: _num(v, r.share))
    _checks(r.checks)
    st.caption("The interval and the test apply when the rows are a random sample of something larger. If you have all the rows, such as the full accounts, the difference is a fact.")


def _many(df, nums, cats, level):
    a, b = st.columns(2)
    col = a.selectbox("Column", nums, key="stat_t_num3", help=tip("Numeric"))
    options = sorted((c for c in cats if c != col), key=lambda c: df[c].nunique() < 3)
    if not options:
        raise ValueError("Needs a column that splits the rows into groups.")
    by = b.selectbox("Group by", options, key="stat_t3_by", help=tip("stat_t_by"))
    r = t.many_means(df, by, col, level)
    _verdict(r["found"], r["p"], level, f"{col} has the same mean in all groups of {by}")
    a, b, c, d = st.columns(4)
    a.metric("Groups", len(r["groups"]), help="Groups with at least 3 rows and different values." + (f" {r['left_out']} left out." if r["left_out"] else ""))
    b.metric("F-value", f"{r['stat']:.2f}", help=tip("F-value"))
    c.metric("p-value", t.show_p(r["p"]), help=tip("p-value"))
    d.metric(f"Explained by the group ({r['word']})", f"{r['eta']:.1%}", help=tip("Eta²"))
    _show(viz.interval_chart(r["groups"], f"{r['groups'].Group[0]} has the highest mean", level, col))
    st.markdown("**Which groups stand out?**", help=tip("Holm correction"))
    st.dataframe(r["pairs"].style.format({"Difference": "{:+,.4g}", "p": "{:.4f}", "p adjusted": "{:.4f}"}), hide_index=True, width="stretch", column_config=headings(r["pairs"]))
    if not r["found"] and r["pairs"]["Stands out"].any():
        st.caption("Single pairs can show a difference even if the overall test does not. Trust the overall test most.")
    _checks(r["checks"])


def _link(df, cats, level):
    if len(cats) < 2:
        raise ValueError("Needs two columns with few different values.")
    a, b = st.columns(2)
    x = a.selectbox("Category 1", cats, key="stat_l_a", help=tip("Categorical"))
    y = b.selectbox("Category 2", [c for c in cats if c != x], key=f"stat_l_b_{x}", help=tip("Categorical"))
    r = t.association(df[x], df[y], level)
    _verdict(r["found"], r["p"], level, f"{x} and {y} have nothing to do with each other")
    a, b, c = st.columns(3)
    a.metric("Chi-square", f"{r['stat']:,.1f}", help=tip("Chi-square"))
    b.metric("p-value", t.show_p(r["p"]), help=tip("p-value"))
    c.metric(f"Cramér's V ({r['word']})", f"{r['v']:.2f}", help=tip("Cramér's V"))
    left, right = st.columns([3, 2])
    with left:
        _show(viz.association_chart(r, str(x), str(y)))
    with right:
        st.markdown("**Rows per combination**", help="Counted in the data.")
        st.dataframe(r["seen"], width="stretch")
        st.markdown("**Expected without a relation**", help="Number of rows if the two columns had nothing to do with each other.")
        st.dataframe(r["expected"].style.format("{:,.1f}"), width="stretch")
    _checks(r["checks"])


# ---------------------------------------------------------------- how many rows

def _plan(df, nums):
    goal = st.radio("What will the sample be used for?", ["Estimate a mean", "Estimate a share", "Find a difference between two groups", "Find a change on the same rows"], horizontal=True,
                    key="stat_p_goal", help=tip("stat_p_goal"))
    a, b, c = st.columns(3)
    level = a.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_p_level", help=tip("stat_t_level"))
    if goal == "Estimate a share":
        share = b.slider("Expected share (%)", 1, 99, 50, key="stat_p_share", help=tip("stat_p_share")) / 100
        margin = c.number_input("Accepted margin of error (percentage points)", 0.1, 50.0, 5.0, key="stat_p_margin_s", help=tip("Margin of error")) / 100
        size = a.number_input("Rows in the whole population (optional)", 1, value=None, key="stat_p_all_s", help=tip("stat_p_all"))
        n = t.rows_for_margin(margin, level, share=share, population=size)
        st.metric("Rows you need", f"{n:,}", help=f"Gives a {level:.0%} confidence interval of about ± {margin:.1%}.")
        return
    if not nums:
        st.info("The dataset has no numeric columns to take the spread from.")
        return
    col = b.selectbox("Take the spread from", nums, key="stat_p_col", help=tip("stat_p_col"))
    d = t.describe(df[col])
    sd = c.number_input("Standard deviation", min_value=0.0, value=float(f"{d['sd']:.4g}"), format="%.6g", key=f"stat_p_sd_{col}", help=tip("Standard deviation"))
    if goal == "Estimate a mean":
        margin = b.number_input("Accepted margin of error", min_value=0.0, value=float(f"{d['sd'] / 10:.2g}"), format="%.6g", key=f"stat_p_margin_{col}", help=tip("Margin of error"))
        size = a.number_input("Rows in the whole population (optional)", 1, value=None, key="stat_p_all", help=tip("stat_p_all"))
        try:
            n = t.rows_for_margin(margin, level, sd=sd, population=size)
        except ValueError as e:
            st.info(str(e))
            return
        st.metric("Rows you need", f"{n:,}", help=f"Gives a {level:.0%} confidence interval of about ± {_num(margin)}.")
        return
    groups = 2 if goal.startswith("Find a difference") else 1
    gap = b.number_input("Smallest difference that matters", min_value=0.0, value=float(f"{d['sd'] / 2:.2g}"), format="%.6g", key=f"stat_p_gap_{col}", help=tip("stat_p_gap"))
    power = a.slider("Statistical power (%)", 50, 99, 80, key="stat_p_power", help=tip("Statistical power")) / 100
    if groups == 1:
        st.caption("Use the standard deviation of the change per row, not of the column.")
    try:
        n = t.rows_for_difference(gap, sd, level, power, groups)
    except ValueError as e:
        st.info(str(e))
        return
    st.metric("Rows you need" + (" in each group" if groups == 2 else ""), f"{n:,}",
              help=f"If the difference is {_num(gap)}, the test finds it in {power:.0%} of cases.")
    if n <= 100_000:
        _show(viz.power_chart(gap, sd, n, level, power, groups))
    st.caption(f"Two ways to be wrong: a finding when nothing is there (type I, {1 - level:.0%}), and missing a difference that exists (type II, {1 - power:.0%}).")


# ---------------------------------------------------------------- regression

def _regression(df, nums, cats):
    if len(nums) < 1 or len(df.columns) < 2:
        st.info("Needs at least one numeric column and one more column.")
        return
    a, b, c = st.columns([2, 3, 1])
    real = [c for c in df.columns if c in nums and df[c].nunique() > FEW and not infer.is_identifier(df[c], df)] or nums
    y = a.selectbox("Target (y)", nums, index=nums.index(real[-1]), key="stat_r_y", help=tip("Target column"))
    options = [c for c in nums if c != y] + [c for c in cats if c not in nums and c != y]
    strong = df[[c for c in nums if c != y]].corrwith(df[y]).abs().dropna() if len(nums) > 1 else pd.Series(dtype=float)
    strong = strong[strong < 0.9999]
    first = [strong.idxmax()] if len(strong) else options[:1]
    xs = b.multiselect("Features (x)", options, default=first, key=f"stat_r_x_{y}", help=tip("stat_r_x"))
    level = c.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95, format_func=lambda v: f"{v:.0%}", key="stat_r_level", help=tip("stat_t_level"))
    if not xs:
        st.info("Choose at least one feature." if options else "The dataset has only one numeric column and no categories. Use Forecasting for values over time.")
        return
    try:
        r = t.regression(df, y, xs, level)
    except ValueError as e:
        st.info(str(e))
        return
    if r["p"] < 1 - level:
        st.success(f"The model explains {r['r2']:.0%} of the variation in {y} and is better than using the mean (p {t.show_p(r['p']) if r['p'] < 0.001 else '= ' + t.show_p(r['p'])}).")
    else:
        st.info(f"The model is not demonstrably better than using the mean of {y} (p = {t.show_p(r['p'])}).")
    st.code(t.equation(r), language=None)
    m = st.columns(5)
    m[0].metric("R²", f"{r['r2']:.3f}", help=tip("R²"))
    if r["r"] is not None:
        m[1].metric("Correlation (r)", f"{r['r']:+.3f}", help=tip("Correlation"))
    else:
        m[1].metric("Adjusted R²", f"{r['r2_adj']:.3f}", help=tip("Adjusted R²"))
    m[2].metric("R² on new rows", f"{r['r2_new']:.3f}", help=tip("R² on new rows"))
    m[3].metric("Typical error", _num(r["error"]), help=tip("Standard error of the regression"))
    m[4].metric("F-value", f"{r['f']:,.1f}", help=tip("F-value"))
    left, right = st.columns(2)
    with left:
        _show(viz.line_chart(r, r["X"].columns[0]) if r["r"] is not None else ft.actual_vs_predicted(r["y"], r["fit"].fittedvalues))
    with right:
        _show(ft.residual_plot(r["fit"].fittedvalues, r["fit"].resid))
    st.markdown("**The coefficients**", help="How much y changes when x goes up by one and the others stay the same.")
    st.dataframe(r["table"].style.format({c: "{:,.4g}" for c in ("Coefficient", "From", "To", "Standard error")} | {"p": t.show_p}), hide_index=True, width="stretch", column_config=headings(r["table"]))
    notes = [f"{r['n']:,} rows used" + (f", {r['left_out']:,} left out because something is missing." if r["left_out"] else ".")]
    notes += [f"{x} is measured against “{v}”." for x, v in r["base"].items()]
    if r["dropped"]:
        notes.append(f"Removed because they can be calculated from the others: {', '.join(r['dropped'])}.")
    if r["robust"]:
        notes.append("The error grows with the level, so intervals and p-values are calculated with robust standard errors (HC3).")
    st.caption(" ".join(notes) + " A relation is not the same as a cause.")

    if r["r"] is not None and xs[0] in nums:
        stats_learn_page.formulas(sl.line_formulas(df[xs[0]], df[y]), {xs[0]: df[xs[0]], y: df[y]}, "line")

    st.markdown("**Calculate a prediction**", help="Puts your values into the equation.")
    box = st.columns(min(4, len(xs)))
    values = {}
    for i, x in enumerate(xs):
        spot = box[i % len(box)]
        if x in r["base"]:
            values[x] = spot.selectbox(x, sorted(df[x].dropna().astype(str).unique()), key=f"stat_r_v_{x}", help="Choose the group the row belongs to.")
        else:
            values[x] = spot.number_input(x, value=float(f"{df[x].median():.6g}"), format="%.6g", key=f"stat_r_v_{x}", help="Starts at the median.")
    p = t.predict(r, values)
    a, b, c = st.columns(3)
    a.metric(f"Prediction for {y}", _num(p["value"]), help="The mean the model expects for such rows.")
    b.metric("Uncertainty of the mean", _span(*p["mean"]), help=tip("Confidence interval"))
    c.metric("Interval for one row", _span(*p["row"]), help=tip("Prediction interval"))
    if p["outside"]:
        st.warning(f"{', '.join(p['outside'])} is outside what the model has seen. Nobody knows whether the line continues there.")
    with st.expander("Can you trust the model?"):
        checks = model_checks.regression_checks(r["X"], r["y"], r["fit"].fittedvalues, r["r2_new"], [x for x in xs if x not in r["base"]])
        left, right = st.columns([3, 2])
        left.dataframe(checks["table"], hide_index=True, width="stretch")
        if checks["fig"] is not None:
            with right:
                _show(checks["fig"])


def render(df, dataset: str):
    nums, cats = _numbers(df), _groups(df)
    steps = {"1 · Describe": ("stat_d_",), "2 · Probability": ("stat_n_",), "3 · Samples and means": ("stat_c_", "stat_v_"),
             "4 · Interval and test": ("stat_t", "stat_s", "stat_l_", "stat_m_"), "5 · How many rows?": ("stat_p_",), "6 · Regression": ("stat_r_",), "7 · Calculator": ("stat_k_",)}
    stats_learn_page.guide()
    describe, probability, samples, tests, plan, regression, calculator = lazy_tabs("part9_tab", steps, dataset)
    need_numbers = "The dataset has no numeric columns with different values."
    if describe.open:
        with describe:
            _describe(df, nums, cats)
    for tab, draw in ((probability, _probability), (samples, _samples)):
        if tab.open:
            with tab:
                draw(df, nums) if nums else st.info(need_numbers)
    if tests.open:
        with tests:
            _tests(df, nums, cats)
    if plan.open:
        with plan:
            _plan(df, nums)
    if regression.open:
        with regression:
            _regression(df, nums, cats)
    if calculator.open:
        with calculator:
            stats_learn_page.calculator(_answer, _num)
