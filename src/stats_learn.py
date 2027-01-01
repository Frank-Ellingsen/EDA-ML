"""Statistics from typed numbers, a test one step at a time, what a confidence level means, and the same calculations as Excel formulas."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy import stats

from src import stats_tests as t

MOST = 100_000              # rows copied into the workbook with formulas

# The question, where to find the answer, and what it tells. The same order as the work: describe, estimate, test, predict
GUIDE = [
    ("What does a typical row look like, and how different are they?", "1 · Describe", "Mean, median, spread, skewness and outliers"),
    ("How likely is a value, or what limit are 95 % of the rows below?", "2 · Probability", "Normal curve, z-score, and the share counted in the data"),
    ("How sure can I be when I only have a sample?", "3 · Samples and means", "Standard error, the central limit theorem, and what a confidence level means"),
    ("What is the real mean or share, give or take?", "4 · Interval and test", "Confidence interval"),
    ("Is there a real difference, or is it chance?", "4 · Interval and test", "Hypothesis test with p-value and effect size"),
    ("How many rows do I need?", "5 · How many rows?", "Sample size for a margin, or for finding a difference"),
    ("What goes with what, and what can I expect next time?", "6 · Regression", "Correlation, line, R² and prediction"),
    ("I only have the mean, the spread and the count", "7 · Calculator", "The same tests from numbers you type in"),
]


# ---- Tests from typed numbers -------------------------------------------------
def _enough(n: int, name: str) -> tuple:
    return (f"Enough rows: {name}", t.OK if n >= 30 else t.WATCH, f"{n:,} rows." + ("" if n >= 30 else " With fewer than 30 rows the numbers should be roughly normally distributed. That cannot be checked from a mean and a spread."))


def _need(sd: float, n: int) -> None:
    if n < 2:
        raise ValueError("Needs at least 2 rows in each group.")
    if not sd > 0:
        raise ValueError("The standard deviation must be above 0.")


def mean_from(mean: float, sd: float, n: int, null: float = 0.0, tail: str = "two", level: float = 0.95) -> t.Test:
    """The one-sample t-test from a mean, a standard deviation and a count. Also for paired rows, with the numbers of the differences."""
    _need(sd, n)
    r = t._t("Mean", mean, sd / np.sqrt(n), n - 1, null, tail, level, f"{n:,} rows")
    d = (mean - null) / sd
    r.effect, r.checks = ("Cohens d", float(d), t._word(d, (0.2, 0.5, 0.8))), [_enough(n, "the sample")]
    return r


def two_means_from(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int, names=("A", "B"), tail: str = "two", level: float = 0.95) -> t.Test:
    """Welch's t-test from two means, standard deviations and counts."""
    _need(s1, n1), _need(s2, n2)
    va, vb = s1 ** 2 / n1, s2 ** 2 / n2
    df = (va + vb) ** 2 / (va ** 2 / (n1 - 1) + vb ** 2 / (n2 - 1))
    r = t._t(f"Mean {names[0]} − mean {names[1]}", m1 - m2, np.sqrt(va + vb), df, 0.0, tail, level, f"{n1:,} and {n2:,} rows")
    d = (m1 - m2) / np.sqrt((s1 ** 2 + s2 ** 2) / 2)
    r.effect, r.checks = ("Cohens d", float(d), t._word(d, (0.2, 0.5, 0.8))), [_enough(n1, names[0]), _enough(n2, names[1])]
    rows = []
    for name, m, s, n in ((names[0], m1, s1, n1), (names[1], m2, s2, n2)):
        reach = stats.t.ppf(1 - (1 - level) / 2, n - 1) * s / np.sqrt(n)
        rows.append({"Group": name, "Rows": n, "Mean": m, "From": m - reach, "To": m + reach})
    r.groups = pd.DataFrame(rows)
    return r


# ---- One step at a time -------------------------------------------------------
def critical(r: t.Test) -> float:
    """How far from 0 the test value must be before the null hypothesis is rejected."""
    return float(r.dist.ppf(1 - r.alpha / (2 if r.tail == "two" else 1)))


def missed(r: t.Test, size: float) -> float:
    """The chance of a type II error: that a test like this one misses a real difference of `size` from the null hypothesis."""
    edge, move = critical(r), (abs(size) if r.tail != "less" else -abs(size)) / r.se
    df = r.dist.kwds.get("df", r.dist.args[0] if r.dist.args else None)
    over = (lambda x: stats.nct.sf(x, df, move)) if df is not None else (lambda x: stats.norm.sf(x - move))
    under = (lambda x: stats.nct.cdf(x, df, move)) if df is not None else (lambda x: stats.norm.cdf(x - move))
    found = {"two": lambda: over(edge) + under(-edge), "greater": lambda: over(edge), "less": lambda: under(-edge)}[r.tail]()
    return float(np.clip(1 - found, 0, 1))


def steps(r: t.Test, null: str, show) -> list:
    """(step, what it is here). `show` writes a number."""
    other = {"two": "is not true: it is higher or lower", "greater": "is not true: it is higher", "less": "is not true: it is lower"}[r.tail]
    edge = critical(r)
    area = {"two": f"below −{edge:.3f} or above {edge:.3f}", "greater": f"above {edge:.3f}", "less": f"below −{edge:.3f}"}[r.tail]
    return [("1. Null hypothesis", f"{null}."), ("2. Alternative hypothesis", f"“{null}” {other}."),
            ("3. Significance level", f"{r.alpha:.2g}. So often a test finds something when the null hypothesis is true (type I error)."),
            ("4. Test value", f"{r.name} = ({show(r.estimate)} − {show(r.null)}) / {show(r.se)} = {r.stat:.3f}. The last number is the standard error."),
            ("5. Critical value", f"The null hypothesis is rejected when {r.name} is {area}."),
            ("6. p-value", f"{t.show_p(r.p)}. The chance of a result at least this far away when the null hypothesis is true."),
            ("7. Conclusion", "The null hypothesis is rejected." if r.found else "The null hypothesis stands. That does not prove it is true.")]


# ---- What the confidence level means ------------------------------------------
def coverage(s: pd.Series, size: int, level: float = 0.95, times: int = 100, seed: int = 0) -> pd.DataFrame:
    """One confidence interval per random sample, and whether it hits the mean of all the rows."""
    v = s.dropna().to_numpy(float)
    if len(v) < 3 or np.ptp(v) == 0:
        raise ValueError("Needs at least 3 rows with different values.")
    pick = v[np.random.default_rng(seed).integers(0, len(v), (times, size))]
    mean, se = pick.mean(axis=1), pick.std(axis=1, ddof=1) / np.sqrt(size)
    reach = stats.t.ppf(1 - (1 - level) / 2, size - 1) * se
    out = pd.DataFrame({"Mean": mean, "From": mean - reach, "To": mean + reach})
    out["Hit"] = (out.From <= v.mean()) & (out.To >= v.mean())
    return out


# ---- The same in Excel --------------------------------------------------------
def _n(v) -> str:
    return f"{float(v):.10g}"


def test_formulas(r: t.Test) -> list:
    """(what, formula, result here)."""
    a, top = r.alpha, 2 if r.tail == "two" else 1
    out = [("Test value", f"=({_n(r.estimate)}-{_n(r.null)})/{_n(r.se)}", r.stat)]
    if r.name == "t":
        df = r.dist.args[0] if r.dist.args else r.dist.kwds["df"]
        whole = float(df).is_integer()
        edge = f"T.INV.2T({_n(a)},{_n(df)})" if top == 2 else f"T.INV({_n(1 - a)},{_n(df)})"
        p = {"two": f"=T.DIST.2T({_n(abs(r.stat))},{_n(df)})", "greater": f"=T.DIST.RT({_n(r.stat)},{_n(df)})", "less": f"=T.DIST({_n(r.stat)},{_n(df)},TRUE)"}[r.tail]
        out += [("Critical value" + ("" if whole else " (Excel rounds the degrees of freedom down)"), f"={edge}", critical(r)), ("p-value" + ("" if whole else " (Excel rounds the degrees of freedom down)"), p, r.p), ("Margin of error" + ("" if whole else " (Excel rounds the degrees of freedom down)"), f"={edge}*{_n(r.se)}", critical(r) * r.se)]
    else:
        edge = f"NORM.S.INV({_n(1 - a / top)})"
        p = {"two": f"=2*(1-NORM.S.DIST({_n(abs(r.stat))},TRUE))", "greater": f"=1-NORM.S.DIST({_n(r.stat)},TRUE)", "less": f"=NORM.S.DIST({_n(r.stat)},TRUE)"}[r.tail]
        out += [("Critical value", f"={edge}", critical(r)), ("p-value from the normal curve", p, t._p(r.dist, r.stat, r.tail))]
    return out


def column_formulas(s: pd.Series, low=None, high=None) -> list:
    """(what, formula, result here) for a column that is in A2 and down."""
    v = s.dropna().astype(float).iloc[:MOST]
    a = f"A2:A{len(v) + 1}"
    out = [("Mean", f"=AVERAGE({a})", v.mean()), ("Median", f"=MEDIAN({a})", v.median()), ("Standard deviation", f"=STDEV.S({a})", v.std()), ("Variance", f"=VAR.S({a})", v.var()),
           ("Lower quartile", f"=QUARTILE.INC({a},1)", v.quantile(0.25)), ("Upper quartile", f"=QUARTILE.INC({a},3)", v.quantile(0.75)), ("Range", f"=MAX({a})-MIN({a})", v.max() - v.min())]
    if len(v) > 2 and v.std() > 0:
        mean, sd, n = f"AVERAGE({a})", f"STDEV.S({a})", f"COUNT({a})"
        out += [("Skewness", f"=SKEW({a})", v.skew()), *([("Coefficient of variation", f"={sd}/{mean}", v.std() / v.mean())] if v.mean() > 0 else []), ("Standard error of the mean", f"={sd}/SQRT({n})", v.std() / np.sqrt(len(v))),
                ("Margin of error, 95 %", f"=CONFIDENCE.T(0.05,{sd},{n})", stats.t.ppf(0.975, len(v) - 1) * v.std() / np.sqrt(len(v))),
                ("Value that 95 % are below, by the normal curve", f"=NORM.INV(0.95,{mean},{sd})", stats.norm.ppf(0.95, v.mean(), v.std()))]
        cdf = lambda x: stats.norm.cdf(x, v.mean(), v.std())
        if low is not None or high is not None:
            one = lambda x: f"NORM.DIST({_n(x)},{mean},{sd},TRUE)"
            out.append(("Share in the interval, by the normal curve", "=" + (f"{one(high)}-{one(low)}" if low is not None and high is not None else one(high) if low is None else f"1-{one(low)}"), (cdf(high) if high is not None else 1) - (cdf(low) if low is not None else 0)))
    return out


def line_formulas(x: pd.Series, y: pd.Series) -> list:
    """(what, formula, result here) for a line with x in column A and y in column B."""
    d = pd.DataFrame({"x": x, "y": y}).dropna().astype(float).iloc[:MOST]
    a, b = f"A2:A{len(d) + 1}", f"B2:B{len(d) + 1}"
    fit = stats.linregress(d.x, d.y)
    error = float(np.sqrt(((d.y - fit.intercept - fit.slope * d.x) ** 2).sum() / (len(d) - 2)))
    return [("Correlation (r)", f"=CORREL({a},{b})", fit.rvalue), ("Slope", f"=SLOPE({b},{a})", fit.slope), ("Intercept", f"=INTERCEPT({b},{a})", fit.intercept), ("R²", f"=RSQ({b},{a})", fit.rvalue ** 2),
            ("Standard error of the regression", f"=STEYX({b},{a})", error), ("Prediction at the mean of x", f"=FORECAST.LINEAR(AVERAGE({a}),{b},{a})", d.y.mean())]


def workbook(rows: list, columns: dict | None = None) -> bytes:
    """The formulas as a workbook. Excel shows them in its own language. `columns` are put from A and on."""
    import xlsxwriter
    out, columns = io.BytesIO(), columns or {}
    with xlsxwriter.Workbook(out, {"in_memory": True, "use_future_functions": True, "strings_to_formulas": False, "strings_to_urls": False}) as book:
        ws, head = book.add_worksheet("Statistics"), book.add_format({"bold": True, "bottom": 1})
        table = pd.DataFrame(columns).dropna().iloc[:MOST] if columns else pd.DataFrame()
        for i, c in enumerate(table):
            ws.write_string(0, i, str(c)[:255], head)
            ws.write_column(1, i, table[c].astype(float).tolist())
            ws.set_column(i, i, 14)
        at = len(table.columns) + 1 if len(table.columns) else 0
        ws.write_row(0, at, ["What", "Excel", "The app"], head)
        ws.set_column(at, at, 58)
        ws.set_column(at + 1, at + 2, 16)
        for r, (what, formula, value) in enumerate(rows, 1):
            value = float(value)
            ws.write_string(r, at, what)
            ws.write_formula(r, at + 1, formula, None, value)
            ws.write_number(r, at + 2, value)
    return out.getvalue()
