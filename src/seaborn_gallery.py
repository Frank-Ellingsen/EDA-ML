"""
Every chart in seaborn, drawn on the user's own data.

A chart is described once, as the seaborn function and its arguments. The picture and the code on the page are both made
from that, so the code always gives the chart that is shown.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from src import chart_finder as cf
from src.viz_style import DIVERGING_CMAP, INK, MUTED, SEQUENTIAL_CMAP, TEAL, categorical_palette

GROUPS = {
    "Relations": "How do two measures follow each other, or one measure follow time?",
    "Distributions": "Which values occur, and how often?",
    "Categories": "How do groups differ?",
    "Regression": "Is there a straight line in it, and does the line fit?",
    "Tables of colour": "Where are the high and low values in a table?",
    "Several charts in one": "The same chart for each group, or several views at once.",
}
POINTS, MOST, SWARM = 3000, 20_000, 900     # rows drawn when each row is a mark, when a curve is fitted, and in a swarm
GROUPS_SHOWN = 12                            # categories along an axis
CI = ("se", 1.96)                            # a 95% interval that is exact to repeat, and quick on a million rows
LABEL = {"num": "Measure", "num2": "Second measure", "cat": "Category", "cat2": "Second category", "date": "Date"}


@dataclass(frozen=True)
class Plot:
    name: str
    group: str
    func: str                     # the name in seaborn
    needs: tuple
    use: str
    avoid: str
    args: dict = field(default_factory=dict)      # argument -> the role of the column, as "@num", or a fixed value
    hue: bool = True              # can be split in colours
    rows: int | None = None       # most rows that are drawn. None: all rows are used
    table: str = ""               # "mean": category x category. "profile": category x measures


PLOTS = [
    Plot("Scatter plot", "Relations", "scatterplot", ("num", "num2"), "Two measures on the same rows. Shows groups, curves and odd rows.", "Many thousand rows on top of each other. Use a histogram of both, or a joint plot.", {"x": "@num", "y": "@num2", "alpha": 0.6}, rows=POINTS),
    Plot("Line plot", "Relations", "lineplot", ("date", "num"), "The mean over time. The band is the 95% interval for the mean.", "Dates with few rows each, since the band then says little.", {"x": "@date", "y": "@num", "errorbar": CI}),
    Plot("Histogram", "Distributions", "histplot", ("num",), "The shape of one measure: where most rows are, and how long the tails are.", "Comparing many groups. Use box or ECDF.", {"x": "@num", "bins": "auto", "element": "step"}),
    Plot("Density curve (KDE)", "Distributions", "kdeplot", ("num",), "Comparing the shape of a few groups without the steps of a histogram.", "Few rows, or values that cannot be below zero: the curve can show values that do not exist.", {"x": "@num", "fill": True, "common_norm": False, "alpha": 0.35, "cut": 0}, rows=MOST),
    Plot("Cumulative curve (ECDF)", "Distributions", "ecdfplot", ("num",), "Reading shares directly: how many rows are below a value. Nothing is smoothed.", "Readers who have not seen one before, without an explanation.", {"x": "@num"}),
    Plot("Rug plot", "Distributions", "rugplot", ("num",), "One small line per row. Shows gaps and repeated values in small data.", "More than some hundred rows, where the lines become one block.", {"x": "@num", "height": 0.3, "alpha": 0.4}, rows=1000),
    Plot("Strip plot", "Categories", "stripplot", ("cat", "num"), "Every row, for small groups. Nothing is hidden in an average.", "Large groups, where the points cover each other.", {"x": "@num", "y": "@cat", "alpha": 0.5, "size": 4}, rows=POINTS),
    Plot("Swarm plot", "Categories", "swarmplot", ("cat", "num"), "Every row side by side, so that the width shows how many there are.", "More than some hundred rows. Use violin.", {"x": "@num", "y": "@cat", "size": 3}, rows=SWARM),
    Plot("Box plot", "Categories", "boxplot", ("cat", "num"), "Median, the middle half and odd values for many groups.", "Groups with two peaks, which a box hides.", {"x": "@num", "y": "@cat", "fliersize": 2, "width": 0.6}),
    Plot("Violin plot", "Categories", "violinplot", ("cat", "num"), "The whole shape per group, also when there are two peaks.", "Groups with few rows: the shape is then a guess.", {"x": "@num", "y": "@cat", "cut": 0, "inner": "quart", "density_norm": "width"}, rows=MOST),
    Plot("Boxen plot", "Categories", "boxenplot", ("cat", "num"), "Like a box plot for large data: more steps, so that the tails are seen.", "Less than about 200 rows per group.", {"x": "@num", "y": "@cat"}),
    Plot("Point plot", "Categories", "pointplot", ("cat", "num"), "The mean per group with a 95% interval. Good for seeing if a difference is clear.", "Showing size, since the axis does not start at zero.", {"x": "@num", "y": "@cat", "errorbar": CI, "linestyle": "none"}),
    Plot("Bar plot", "Categories", "barplot", ("cat", "num"), "The mean per group from zero, with a 95% interval.", "Showing how the values spread. Use box or violin.", {"x": "@num", "y": "@cat", "errorbar": CI}),
    Plot("Count plot", "Categories", "countplot", ("cat",), "How many rows each category has.", "Amounts: it counts rows, it does not sum.", {"y": "@cat"}),
    Plot("Regression line", "Regression", "regplot", ("num", "num2"), "A straight line through the points, with the uncertainty of the line.", "Relations that bend. Look at the residuals first.", {"x": "@num", "y": "@num2", "n_boot": 200, "seed": 0, "scatter_kws": {"alpha": 0.35, "s": 14}, "line_kws": {"color": INK}}, hue=False, rows=POINTS),
    Plot("Residual plot", "Regression", "residplot", ("num", "num2"), "What the straight line misses. An even cloud around zero means that the line fits.", "Showing the relation itself.", {"x": "@num", "y": "@num2", "scatter_kws": {"alpha": 0.35, "s": 14}}, hue=False, rows=POINTS),
    Plot("Heat map", "Tables of colour", "heatmap", ("cat", "cat2", "num"), "The mean for each pair of categories. Finds the high and low corners.", "Reading exact values from the colour alone.", hue=False, table="mean"),
    Plot("Cluster map", "Tables of colour", "clustermap", ("cat", "num", "num2"), "Puts categories that are alike next to each other, across all the measures.", "Few categories. The order is found by the method, so give it a check.", hue=False, table="profile"),
    Plot("Joint plot", "Several charts in one", "jointplot", ("num", "num2"), "A scatter plot with the spread of each measure along the sides.", "Small screens.", {"x": "@num", "y": "@num2", "height": 6, "alpha": 0.5}, rows=POINTS),
    Plot("Pair plot", "Several charts in one", "pairplot", ("num", "num2"), "Every measure against every other. A good first look at new data.", "More than five or six measures. The first five are used here.", {"vars": "@nums", "corner": True, "height": 2.0, "plot_kws": {"alpha": 0.5, "s": 12}}, rows=1000),
    Plot("Small scatter plots (relplot)", "Several charts in one", "relplot", ("num", "num2", "cat"), "One scatter plot per group, on the same axes.", "More than six or so groups.", {"x": "@num", "y": "@num2", "col": "@cat", "col_wrap": 3, "height": 2.8, "alpha": 0.6}, rows=POINTS),
    Plot("Small histograms (displot)", "Several charts in one", "displot", ("num", "cat"), "One distribution per group, on the same axes.", "Groups of very different size: the small ones become flat.", {"x": "@num", "col": "@cat", "col_wrap": 3, "height": 2.6, "element": "step"}),
    Plot("Small box plots (catplot)", "Several charts in one", "catplot", ("num", "cat", "cat2"), "Two categories at once: one box plot for each value of the second.", "Combinations that have few rows.", {"x": "@num", "y": "@cat", "col": "@cat2", "col_wrap": 3, "kind": "box", "height": 2.8, "fliersize": 2}),
    Plot("Small regressions (lmplot)", "Several charts in one", "lmplot", ("num", "num2", "cat"), "One line per group. Shows if the relation is the same everywhere.", "Groups with few rows, where one row can turn the line.", {"x": "@num", "y": "@num2", "col": "@cat", "col_wrap": 3, "height": 2.8, "n_boot": 100, "seed": 0, "scatter_kws": {"alpha": 0.4, "s": 12}}, rows=POINTS),
]
FACETS = ("relplot", "displot", "catplot", "lmplot")


def _largest(s: pd.Series, most: int) -> pd.Series:
    """Text, with the most common values by name and the rest as Other. Empty stays empty."""
    text = s.astype(str).where(s.notna()).astype(object)
    top = text.value_counts().index
    if len(top) <= most:
        return text
    other = next(n for n in ("Other", "All other", "(the rest)") if n not in set(top))
    return text.where(text.isna() | text.isin(top[:most - 1]), other)


def prepare(df: pd.DataFrame, plot: Plot, chosen: dict, hue: str | None = None) -> tuple[pd.DataFrame, dict, list]:
    """(data, arguments, what was done to the data). Raises ValueError with a reason when it cannot be drawn."""
    notes, hue = [], hue if plot.hue else None
    nums = list(dict.fromkeys([chosen[r] for r in ("num", "num2") if r in plot.needs and r in chosen]))
    if plot.func in ("pairplot", "clustermap"):
        nums = list(dict.fromkeys([*nums, *chosen.get("nums", [])]))[:5 if plot.func == "pairplot" else 12]
    cats = [chosen[r] for r in ("cat", "cat2") if r in plot.needs]
    date = chosen.get("date") if "date" in plot.needs else None
    data = pd.DataFrame(index=df.index)
    for c in nums:
        data[c] = pd.to_numeric(df[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    if date:
        data[date] = pd.to_datetime(df[date], errors="coerce")
    for c in cats:
        most = 6 if plot.func in FACETS and c == cats[-1] else 30 if plot.table else GROUPS_SHOWN
        data[c] = _largest(df[c], most)
        if df[c].nunique() > most:
            notes.append(f"{c}: the {most - 1} most common values are shown by name, the rest together")
    if hue and hue not in data:
        data[hue] = _largest(df[hue], 4)
        if df[hue].nunique() > 4:
            notes.append(f"{hue}: the 3 most common values have their own colour")
    need = [*cats, *([date] if date else []), *([] if plot.func == "clustermap" else nums), *([hue] if hue else [])]
    before = len(data)
    data = data.dropna(subset=list(dict.fromkeys(need)))
    if len(data) < before:
        notes.append(f"{before - len(data):,} rows without a value are left out")
    if data.empty:
        raise ValueError("No row has a value in all the columns you chose.")
    if plot.table:
        t = data.groupby(cats, observed=True)[nums if plot.table == "profile" else nums[0]].mean()
        t = t.unstack() if plot.table == "mean" else t.dropna()
        if plot.table == "profile":
            t = t.loc[:, t.std() > 0]
            if len(t) < 2 or t.shape[1] < 2:
                raise ValueError("It needs at least two categories and two measures that differ between them.")
            small = t.size <= 120
            return t, {"z_score": 1, "cmap": DIVERGING_CMAP, "center": 0, "figsize": (8, max(4, 0.35 * len(t) + 2)), "annot": small, "fmt": ".1f"}, [*notes, "each measure is put on the same scale: 0 is its average, 1 is one standard deviation above"]
        signed = float(np.nanmin(t.to_numpy())) < 0 < float(np.nanmax(t.to_numpy()))
        return t, {"cmap": DIVERGING_CMAP if signed else SEQUENTIAL_CMAP, **({"center": 0} if signed else {}), "annot": t.size <= 120, "fmt": ",.0f" if t.abs().max().max() >= 1000 else ".3g", "linewidths": 1}, notes
    for c in nums:
        if data[c].nunique() < 2:
            raise ValueError(f"{c} has the same value in every row that is left.")
    if date:
        span, steps = (data[date].max() - data[date].min()).days, data[date].nunique()
        if steps > 120:
            unit, name = ("W", "week") if span < 900 else ("M", "month")
            data[date] = data[date].dt.to_period(unit).dt.start_time
            notes.append(f"the dates are put together by {name}")
    if plot.rows and len(data) > plot.rows:
        notes.append(f"a random selection of {plot.rows:,} of {len(data):,} rows is drawn")
        data = data.sample(plot.rows, random_state=0)
    args = {}
    for k, v in plot.args.items():
        args[k] = nums if v == "@nums" else chosen[v[1:]] if isinstance(v, str) and v.startswith("@") else v
    if plot.group == "Categories" or plot.func == "catplot":
        order = data[cats[0]].value_counts().index if plot.func == "countplot" else data.groupby(cats[0], observed=True)[nums[0]].median().sort_values(ascending=False).index
        args["order"] = list(order)
    if plot.func in FACETS:
        args["col_order"] = list(data[args["col"]].value_counts().index)
        args["col_wrap"] = min(3, len(args["col_order"]))
    if hue:
        args.update(hue=hue, hue_order=sorted(data[hue].unique()), palette=categorical_palette(data[hue].nunique()))
        if plot.func in ("histplot", "displot"):
            args["fill"] = False                # filled shapes on top of each other hide the ones behind
        if plot.func == "pointplot":
            args["dodge"] = 0.4
        if plot.func in ("stripplot", "swarmplot") and hue != cats[0]:
            args["dodge"] = plot.func == "stripplot"
    elif plot.func == "lmplot":
        args["scatter_kws"] = {**args["scatter_kws"], "color": TEAL}
        args["line_kws"] = {"color": INK}
    elif plot.func == "pairplot":
        args["plot_kws"] = {**args["plot_kws"], "color": TEAL}
        args["diag_kws"] = {"color": TEAL}
    else:
        args["color"] = TEAL
    return data, args, notes


def _short(v, _=None) -> str:
    for size, letter in ((1e9, "B"), (1e6, "M"), (1e4, "k")):
        if abs(v) >= size:
            return f"{v / (1e3 if letter == 'k' else size):,.3g}{letter}"
    return f"{v:,.4g}"


def draw(plot: Plot, data: pd.DataFrame, args: dict) -> plt.Figure:
    """The chart as a figure, with plain numbers on the axes."""
    plt.close("all")
    func = getattr(sns, plot.func)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if plot.func in ("clustermap", "jointplot", "pairplot", *FACETS):
            made = func(data, **args) if plot.table else func(data=data, **args)
            fig = made.figure
            axes = [made.ax_heatmap] if plot.func == "clustermap" else [a for a in fig.axes if a.get_visible()]
        else:
            tall = max(3.2, 0.42 * len(args["order"]) + 1.4) if "order" in args else max(3.5, 0.4 * len(data) + 1.5) if plot.table else 4.6
            if plot.func == "rugplot":
                tall = 2.4
            fig, ax = plt.subplots(figsize=(8.5, tall))
            (func(data, ax=ax, **args) if plot.table else func(data=data, ax=ax, **args))
            axes = [ax]
    for ax in axes:
        if plot.table:
            ax.tick_params(axis="x", rotation=45 if plot.func == "clustermap" or max(map(len, map(str, data.columns))) > 8 else 0)
            ax.tick_params(axis="y", rotation=0)
            ax.grid(False)
            continue
        for side, name in ((ax.xaxis, args.get("x")), (ax.yaxis, args.get("y"))):
            numeric = name in data and pd.api.types.is_float_dtype(data[name]) or name is None and plot.func in ("histplot", "displot", "pairplot", "countplot")
            if numeric and len(side.get_ticklabels()) and not isinstance(side.get_major_formatter(), plt.FixedFormatter) and side.get_scale() == "linear" and not (name is None and plot.func == "countplot" and side is ax.yaxis):
                side.set_major_formatter(FuncFormatter(_short))
        if plot.func == "rugplot":
            ax.set_yticks([])
            ax.set_ylabel("")
        if len(axes) == 1:
            ax.tick_params(colors=MUTED)
            ax.xaxis.label.set_color(INK)
    if plot.func == "lineplot":
        fig.autofmt_xdate(rotation=0, ha="center")
    plt.close(fig)               # the figure can still be shown and saved, and does not stay in the list of open ones
    return fig


def code(plot: Plot, args: dict, data: pd.DataFrame, chosen: dict) -> str:
    """Python that gives the same chart from a table named df."""
    def say(v):
        return '"vlag"' if v is DIVERGING_CMAP else 'sns.light_palette("teal", as_cmap=True)' if v is SEQUENTIAL_CMAP else repr([str(c) for c in v] if isinstance(v, list) and v and isinstance(v[0], str) else v)
    lines = ["import matplotlib.pyplot as plt", "import seaborn as sns", ""]
    if plot.table == "mean":
        lines.append(f"table = df.groupby([{chosen['cat']!r}, {chosen['cat2']!r}])[{chosen['num']!r}].mean().unstack()")
    elif plot.table:
        lines.append(f"table = df.groupby({chosen['cat']!r})[{list(map(str, data.columns))!r}].mean()")
    inside = ["table" if plot.table else "data=df", *(f"{k}={say(v)}" for k, v in args.items() if k != "palette")]
    return "\n".join([*lines, f"sns.{plot.func}(", *(f"    {a}," for a in inside), ")", "plt.show()"])


def missing(plot: Plot, roles: dict) -> list:
    """What the data lacks for this chart, in plain words."""
    return cf.missing_roles(plot, roles)
