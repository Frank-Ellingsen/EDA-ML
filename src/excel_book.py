"""
Excel specialist: the prepared data as one workbook that is ready for PivotTables, the Analysis ToolPak, Python in Excel and Copilot.

The data is one clean Excel table. Summaries and charts are live: they are formulas on that table, so they follow when rows are added. Where a
formula could count wrong (categories with wildcards, or that only differ in case), the numbers are written as values instead.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import chart_finder as cf
from src import infer, scan
from src import time_profile as tp
from src import visual_expert as ve

TABLE = "tblData"
MOST_ROWS, MOST_CELLS, MANY_CELLS = 1_048_575, 5_000_000, 1_000_000
LONGEST_TEXT, REGRESSION_X, GROUPS, POINTS = 32_767, 16, 15, 5000
RED, GREEN, TEAL, NAVY, GREY = "#C00000", "#2E8B57", "#008080", "#1F4E79", "#BFBFBF"
CLOUD = "Python in Excel and Copilot run in Microsoft's cloud. Think about personal data before you use them on this file."


@dataclass
class Plan:
    """What the workbook is about: the columns that are used, and how the measure is added up."""
    num: str | None = None
    num2: str | None = None             # budget when `budget` is true, otherwise the number that follows `num` closest
    budget: bool = False
    date: str | None = None
    cat: str | None = None
    cat2: str | None = None
    how: str = "mean"
    freq: str = "Month"
    day: pd.Timestamp | None = None     # running totals count on this day only; otherwise the last day that is reported
    running: bool = False
    target: str | None = None           # what the ToolPak explains
    numbers: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# ---- The table --------------------------------------------------------------
def column_names(columns) -> dict:
    """old -> new. Excel wants text that is filled in, at most 255 characters, and different also when case is ignored."""
    out, used = {}, set()
    for i, c in enumerate(columns):
        name = re.sub(r"[\x00-\x1f]+", " ", str(c)).strip()[:240] or f"Column {i + 1}"
        new, n = name, 2
        while new.casefold() in used:
            new, n = f"{name} ({n})", n + 1
        used.add(new.casefold())
        out[c] = new
    return out


def tidy(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """(the table with types that Excel knows, what was changed). Text dates become dates."""
    if len(df) > MOST_ROWS:
        raise ValueError(f"The table has {len(df):,} rows, and an Excel sheet holds {MOST_ROWS:,}. Group the rows first, or use the Power BI specialist.")
    if df.size > MOST_CELLS:
        raise ValueError(f"The table has {df.size:,} cells, which would take too much memory. Leave out columns or rows, or use the Power BI specialist.")
    names, notes = column_names(df.columns), []
    out = pd.DataFrame(index=range(len(df)))
    dates = set(infer.date_columns(df))
    for c in df.columns:
        s = df[c].reset_index(drop=True)
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(s.cat.categories.dtype if not isinstance(s.cat.categories, pd.IntervalIndex) else str).where(s.notna())
        if c in dates and not pd.api.types.is_datetime64_any_dtype(s) and not infer.is_year(s):
            t = infer.parse_dates(s)
            if t.notna().sum() == s.notna().sum():
                s = t
                notes.append(f"{names[c]} was text and is now a date")
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            s = s.dt.tz_localize(None)
            notes.append(f"{names[c]} has lost its time zone, which Excel does not have")
        if pd.api.types.is_datetime64_any_dtype(s):
            if (s < pd.Timestamp("1900-03-01")).any():
                s = s.dt.strftime("%Y-%m-%d").where(s.notna())
                notes.append(f"{names[c]} is text, since Excel has no dates before 1900")
        elif pd.api.types.is_timedelta64_dtype(s):
            s = s.dt.total_seconds() / 86400
            notes.append(f"{names[c]} is in days")
        elif pd.api.types.is_bool_dtype(s):
            s = s.astype(object).map({True: "Yes", False: "No"})
        elif pd.api.types.is_numeric_dtype(s):
            s = s.astype(float).replace([np.inf, -np.inf], np.nan) if pd.api.types.is_float_dtype(s) or s.isna().any() else s
            if len(s) and s.abs().max() >= 1e15 and (s.dropna() % 1 == 0).all():
                s = df[c].reset_index(drop=True).map(lambda v: None if pd.isna(v) else str(int(v)))
                notes.append(f"{names[c]} is text, since Excel keeps only 15 digits of a number")
        else:
            kinds = s.dropna().map(type)
            s = s.map(lambda v: None if v is None or (not isinstance(v, (list, tuple, dict, set, np.ndarray)) and pd.isna(v)) else str(v)) if len(kinds) else s
            if len(kinds) and s.dropna().str.len().max() > LONGEST_TEXT:
                s = s.str[:LONGEST_TEXT]
                notes.append(f"{names[c]} has texts that were cut, since a cell holds {LONGEST_TEXT:,} characters")
        out[names[c]] = s
    return out, notes


def plan(df: pd.DataFrame, budget: dict | None, target: str | None = None) -> Plan:
    """What to show, judged from the values. `df` comes from `tidy`, and `budget` has its column names."""
    roles, p = cf.column_roles(df), Plan()
    few = df.sample(5000, random_state=1) if len(df) > 5000 else df
    cats = [c for c in roles["cat"] if few[c].nunique() <= 50]
    lines = infer.line_columns(df, roles["date"][0]) if roles["date"] else []           # account codes and the like: numbers that only name something
    follow = lambda a, b: df.groupby(a, observed=True)[b].nunique(dropna=False).max() == 1
    lines += [c for c in roles["num"] if c not in lines and pd.api.types.is_integer_dtype(df[c]) and any(follow(x, c) and follow(c, x) for x in lines)]      # a code with its name in another column
    p.numbers = [c for c in roles["num"] if c not in lines and not infer.is_identifier(df[c], df) and not infer.is_year(df[c])]
    amounts = [c for c in p.numbers if c not in cats] or p.numbers
    p.texts = [c for c in infer.text_columns(df) if scan._sentences(few[c])][:3]
    cats = [c for c in cats if c not in p.texts and few[c].nunique() <= max(2, few[c].notna().sum() / 3)]        # a name per row is no group
    p.date = roles["date"][0] if roles["date"] else None
    if budget:
        p.num, p.num2, p.budget = budget["actual"], budget["budget"], True
        p.day = budget.get("through")
    strong = None
    measures = [p.num] if p.num else amounts[:10]
    groups = [c for c in cats if c not in measures][:12]            # a column cannot be split by itself
    if groups and measures:
        strong = scan._differences(few, measures, groups)
    if p.num is None and amounts:
        p.num = strong[1] if strong and strong[0] >= 0.05 else amounts[0]
    p.cat = strong[2] if strong and strong[1] == p.num else next((c for c in cats if c != p.num), None)
    p.cat2 = min((c for c in cats if c not in (p.cat, p.num) and few[c].nunique() <= 8), key=lambda c: few[c].nunique(), default=None)
    if p.num2 is None and p.num is not None:
        others = [c for c in amounts if c != p.num][:12]
        tie = few[others].corrwith(few[p.num], method="spearman").abs() if others else pd.Series(dtype=float)
        tie = tie[tie < 0.98].dropna()
        p.num2 = tie.idxmax() if len(tie) else None
    if p.num is not None and p.date is not None:
        kind = infer.measure_kind(df, p.date, p.num, infer.line_columns(df, p.date))
        p.how, p.running = ("sum" if kind.how == "last" else kind.how), kind.how == "last"
        p.freq = tp.suggest_frequency(infer.parse_dates(df[p.date]).dropna())
        if p.running:
            p.day = cf.one_date(df if p.day is None else df[df[p.date] <= p.day], p.date, p.num)[1]
    able = [c for c in amounts if df[c].notna().sum() >= 10]
    p.target = target if target in able else p.num if p.num in able else next(iter(able), None)
    return p


# ---- Writing ----------------------------------------------------------------
def _ref(column: str) -> str:
    safe = re.sub(r"([\[\]#'])", r"'\1", column)
    return f"{TABLE}[{safe}]"


def _plain(groups: list) -> bool:
    """True when a formula finds each group and nothing else."""
    text = [str(g) for g in groups]
    return not any(re.search(r"[*?~]", t) or len(t) > 200 or t != t.strip() for t in text) and len({t.casefold() for t in text}) == len(text)


def _py(name: str) -> str:
    return repr(str(name))


class _Book:
    def __init__(self, df: pd.DataFrame, p: Plan, title: str, prepared: list):
        import xlsxwriter
        self.df, self.p, self.title, self.prepared = df, p, title, prepared
        self.out = io.BytesIO()
        self.book = xlsxwriter.Workbook(self.out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "strings_to_numbers": False, "nan_inf_to_errors": False,
                                                   "default_date_format": "yyyy-mm-dd"})
        f = self.book.add_format
        self.f = {"h1": f({"bold": True, "font_size": 18, "font_color": NAVY}), "h2": f({"bold": True, "font_size": 12, "font_color": TEAL}), "head": f({"bold": True, "bottom": 1, "text_wrap": True, "valign": "top"}),
                  "wrap": f({"text_wrap": True, "valign": "top"}), "note": f({"italic": True, "font_color": "#595959", "text_wrap": True, "valign": "top"}), "int": f({"num_format": "#,##0"}), "dec": f({"num_format": "#,##0.00"}),
                  "pct": f({"num_format": "0.0%"}), "date": f({"num_format": "yyyy-mm-dd"}), "time": f({"num_format": "yyyy-mm-dd hh:mm"}), "var": f({"num_format": "+#,##0;-#,##0;0"}), "varpct": f({"num_format": "+0.0%;-0.0%;0.0%"}),
                  "red": f({"font_color": RED}), "green": f({"font_color": GREEN}), "code": f({"font_name": "Consolas", "font_size": 10, "text_wrap": True, "valign": "top", "bg_color": "#F2F2F2", "border": 1, "border_color": "#D9D9D9"}),
                  "link": f({"font_color": "#0563C1", "underline": 1}), "bold": f({"bold": True})}
        names = ["Start here", "Data", "Visuals", "Summary", "ToolPak", "ToolPak groups", "Python", "Copilot", "Chart data"]
        self.s = {n: self.book.add_worksheet(n) for n in names}
        self.at = {c: i for i, c in enumerate(df.columns)}
        self.charts: list = []
        self.row = 0                                            # the next free row on Chart data
        for n in ("Start here", "Visuals", "Python", "Copilot"):
            self.s[n].hide_gridlines(2)

    # -- helpers
    def number(self, v) -> float | None:
        return None if v is None or pd.isna(v) else float(v)

    def formula(self, sheet, r, c, text, value, form=None) -> None:
        value = self.number(value)
        self.s[sheet].write_formula(r, c, text, form, "" if value is None else value)

    def form(self, column):
        v = self.df[column].dropna()
        return self.f["int"] if len(v) and v.abs().median() >= 100 or len(v) and (v % 1 == 0).all() else self.f["dec"]

    def rows(self) -> pd.DataFrame:
        """The rows that count: one day for running totals, and the reported days for a budget."""
        p = self.p
        if p.day is None or p.date is None:
            return self.df
        return self.df[self.df[p.date] == p.day] if p.running else self.df[self.df[p.date] <= p.day]

    def when(self, cell: str) -> str:
        """The same choice as `rows`, as part of a formula."""
        if self.p.day is None or self.p.date is None:
            return ""
        return f",{_ref(self.p.date)},\"{'=' if self.p.running else '<='}\"&{cell}"

    def range(self, column) -> list:
        """The cells of a column on Data, for a chart."""
        return ["Data", 1, self.at[column], max(1, min(len(self.df), POINTS)), self.at[column]]

    def axis(self, column) -> dict:
        """Decimals on the axis only when the numbers are small."""
        v = self.df[column].dropna()
        wide = float(v.max() - v.min()) if len(v) else 0
        return {"num_format": "#,##0" if wide >= 10 else "0.0" if wide >= 1 else "0.00"}

    # -- sheets
    def data(self) -> None:
        ws, df = self.s["Data"], self.df
        ws.freeze_panes(1, 0)
        columns = []
        for i, c in enumerate(df.columns):
            s, form = df[c], None
            if pd.api.types.is_datetime64_any_dtype(s):
                form = self.f["time" if (s.dropna() != s.dropna().dt.normalize()).any() else "date"]
                for r in np.flatnonzero(s.notna().to_numpy()):
                    ws.write_datetime(r + 1, i, s.iloc[r].to_pydatetime(), form)
            elif pd.api.types.is_numeric_dtype(s):
                form = None if infer.is_identifier(s, df) or infer.is_year(s) else self.form(c)
                for r, v in enumerate(s.tolist()):
                    if v == v and v is not None:
                        ws.write_number(r + 1, i, v, form)
            else:
                for r, v in enumerate(s.tolist()):
                    if isinstance(v, str) and v != "":
                        ws.write_string(r + 1, i, v)
            columns.append({"header": c, "format": form} if form else {"header": c})
            sample = s.dropna().head(200).astype(str).str.len()
            ws.set_column(i, i, min(45, max(10, len(c) + 3, 11 if pd.api.types.is_datetime64_any_dtype(s) else float(sample.quantile(0.9)) + 2 if len(sample) else 0)))
        ws.add_table(0, 0, max(1, len(df)), len(df.columns) - 1, {"name": TABLE, "columns": columns, "style": "Table Style Light 9"})

    def summary(self) -> None:
        ws, p, df = self.s["Summary"], self.p, self.df
        ws.write(0, 0, "Summary", self.f["h1"])
        ws.write(1, 0, "Formulas on the table in Data. They follow when you add or change rows.", self.f["note"])
        ws.set_column(0, 0, 32)
        ws.set_column(1, 8, 16)
        ws.write_row(3, 0, ["Column", "Filled in", "Sum", "Average", "Median", "Lowest", "Highest", "Spread (st. dev.)"], self.f["head"])
        r = 4
        for c in p.numbers[:12]:
            v, form = df[c].dropna(), self.form(c)
            ws.write_string(r, 0, c)
            for k, (fn, got) in enumerate((("COUNT", v.count()), ("SUM", v.sum()), ("AVERAGE", v.mean()), ("MEDIAN", v.median()), ("MIN", v.min()), ("MAX", v.max()), ("STDEV.S", v.std()))):
                name = "_xlfn.STDEV.S" if fn == "STDEV.S" else fn
                self.formula("Summary", r, k + 1, f"=IFERROR({name}({_ref(c)}),\"\")", got, self.f["int"] if fn == "COUNT" else form)
            r += 1
        if not p.numbers:
            ws.write(r, 0, "The file has no numbers that measure something.")
            r += 1
        ws.write(r, 0, "A sum only has meaning for amounts and quantities, not for prices, rates and balances.", self.f["note"])
        r += 2
        self.day_cell = None
        if p.cat is None:
            return
        if p.day is not None and p.date is not None:
            ws.write(r, 0, f"{p.date}: " + ("running totals are read on this day" if p.running else "counted up to and including"), self.f["bold"])
            ws.write_datetime(r, 1, p.day.to_pydatetime(), self.f["date"])
            self.day_cell = f"Summary!$B${r + 1}"
            r += 2
        self.groups(r)

    def groups(self, r: int) -> None:
        ws, p, d = self.s["Summary"], self.p, self.rows()
        by = d.groupby(d[p.cat], observed=True)
        size = by.size()
        order = by[p.num].sum() - by[p.num2].sum() if p.budget else by[p.num].sum() if p.how == "sum" else by[p.num].mean() if p.num else size
        few = 0
        if p.num and p.how == "mean" and not p.budget and (size >= 5).sum() >= 2:      # an average of one or two rows is mostly chance
            few = int((size < 5).sum())
            order = order[size >= 5]
        order = order.dropna().sort_values(ascending=False)
        names = list(order.index[:GROUPS])
        live = _plain(list(self.df[p.cat].dropna().unique()))
        when = self.when(self.day_cell) if self.day_cell else ""
        ws.write(r, 0, f"By {p.cat}" + (f", the {GROUPS} largest of {len(order)}" if len(order) > GROUPS else "") + (f" ({few} groups with fewer than 5 rows are left out)" if few else ""), self.f["h2"])
        r += 1
        verb = {"sum": "Sum of", "mean": "Average of"}[p.how]
        heads = [p.cat, "Rows"] + ([p.num, p.num2, "Variance (actual − budget)", "Variance %"] if p.budget else [f"Sum of {p.num}", f"Average of {p.num}"] if p.num else [])
        ws.write_row(r, 0, heads, self.f["head"])
        top = r + 1
        for i, g in enumerate(names):
            r += 1
            own, a = by.get_group(g), f"$A{r + 1}"
            ws.write(r, 0, g if not isinstance(g, (np.integer, np.floating)) else g.item())
            test = f'{_ref(p.cat)},"="&{a}{when}'

            def cell(col, text, value, form):
                if live:
                    self.formula("Summary", r, col, text, value, form)
                elif self.number(value) is not None:
                    ws.write_number(r, col, float(value), form)
            cell(1, f"=COUNTIFS({test})", len(own), self.f["int"])
            if p.budget:
                x, y = own[p.num].sum(), own[p.num2].sum()
                cell(2, f"=SUMIFS({_ref(p.num)},{test})", x, self.f["int"])
                cell(3, f"=SUMIFS({_ref(p.num2)},{test})", y, self.f["int"])
                self.formula("Summary", r, 4, f"=C{r + 1}-D{r + 1}", x - y, self.f["var"])
                self.formula("Summary", r, 5, f'=IF(D{r + 1}=0,"",E{r + 1}/D{r + 1})', (x - y) / y if y else None, self.f["varpct"])
            elif p.num:
                cell(2, f"=SUMIFS({_ref(p.num)},{test})", own[p.num].sum(), self.form(p.num))
                cell(3, f'=IFERROR(AVERAGEIFS({_ref(p.num)},{test}),"")', own[p.num].mean(), self.form(p.num))
        last = r
        if p.budget and names:
            r += 1
            ws.write(r, 0, "Total shown", self.f["bold"])
            x, y = (d.loc[d[p.cat].isin(names), c].sum() for c in (p.num, p.num2))
            for col, v, form in ((1, int(size[names].sum()), "int"), (2, x, "int"), (3, y, "int"), (4, x - y, "var")):
                letter = "ABCDE"[col]
                self.formula("Summary", r, col, f"=SUM({letter}{top + 1}:{letter}{last + 1})", v, self.f[form])
            self.formula("Summary", r, 5, f'=IF(D{r + 1}=0,"",E{r + 1}/D{r + 1})', (x - y) / y if y else None, self.f["varpct"])
            for col in (4, 5):
                ws.conditional_format(top, col, r, col, {"type": "cell", "criteria": ">", "value": 0, "format": self.f["red"]})
                ws.conditional_format(top, col, r, col, {"type": "cell", "criteria": "<", "value": 0, "format": self.f["green"]})
            ws.write(r + 1, 0, "Overspend is positive and red, underspend is negative and green.", self.f["note"])
        if not live:
            ws.write(r + 2, 0, f"These are values, not formulas: some names in {p.cat} have signs that a formula reads as wildcards, or only differ in case.", self.f["note"])
        # What the charts need: first and last row, and the column with the value
        self.block = (top, last, 4 if p.budget else 2 if p.how == "sum" else 3, verb) if names else None

    # -- charts
    def add(self, kind, title, note, series, x="", y="", **more) -> None:
        chart = self.book.add_chart(kind)
        for one in series:
            chart.add_series(one)
        chart.set_title({"name": title, "overlay": False, "name_font": {"size": 13, "bold": True, "color": "#262626"}})
        chart.set_legend({"position": "bottom"} if len(series) > 1 else {"none": True})
        soft = {"visible": True, "line": {"color": "#E5E5E5", "width": 0.75}}
        side = kind["type"] == "bar"
        chart.set_x_axis({"name": x, "num_font": {"size": 9}, "major_gridlines": soft if side else {"visible": False}, **more.get("x_axis", {})})
        chart.set_y_axis({"name": y, "num_font": {"size": 9}, "major_gridlines": {"visible": False} if side else soft, **({"reverse": True, "label_position": "low"} if side else {}), **more.get("y_axis", {})})
        chart.show_na_as_empty_cell()
        chart.show_blanks_as("gap")
        chart.set_size({"width": 620, "height": 340})
        self.charts.append((chart, title, note))

    def by_group(self, _=None) -> None:
        if not getattr(self, "block", None) or self.p.num is None:
            return
        p, (top, last, col, verb) = self.p, self.block
        low = self.df[p.num].min()                  # a bar that does not start at zero exaggerates the difference
        series = {"name": "Variance" if p.budget else f"{verb} {p.num}", "categories": ["Summary", top, 0, last, 0], "values": ["Summary", top, col, last, col], "gap": 45, "fill": {"color": RED if p.budget else TEAL}}
        if p.budget:
            series |= {"invert_if_negative": True, "invert_if_negative_color": GREEN}
            self.add({"type": "bar"}, f"{p.num} minus {p.num2} by {p.cat}", "Overspend is to the right and red.", [series], x_axis={"num_format": "#,##0"})
        else:
            self.add({"type": "bar"}, f"{verb} {p.num} by {p.cat}", "Largest first. The order is set when the file is made.", [series], x_axis={**self.axis(p.num), **({"min": 0} if low >= 0 else {})})

    def over_time(self) -> None:
        p = self.p
        if p.date is None or p.num is None:
            return
        df = self.df if p.day is None else self.df[self.df[p.date] <= p.day]
        columns = [p.num, *([p.num2] if p.budget else [])]
        wide = []
        for c in columns:
            kind = infer.measure_kind(df, p.date, c, infer.line_columns(df, p.date)) if c == p.num else None
            how = "last" if p.running else p.how
            try:
                wide.append(tp.aggregate(df, p.date, c, p.freq, how, lines=infer.line_columns(df, p.date) if how == "last" else (), average=kind.average if kind else None).iloc[:, 0])
            except ValueError:
                return
        n = len(wide[0])
        if n < 3 or n > 2000:
            return
        ws, top = self.s["Chart data"], self.row + 1
        ws.write_row(self.row, 0, [f"{p.freq} from", "To (not included)", *columns], self.f["head"])
        ends = [*wide[0].index[1:], wide[0].index[-1] + tp_offset(p.freq)]
        for i, (a, b) in enumerate(zip(wide[0].index, ends)):
            r = top + i
            ws.write_datetime(r, 0, a.to_pydatetime(), self.f["date"])
            ws.write_datetime(r, 1, b.to_pydatetime(), self.f["date"])
            for k, c in enumerate(columns):
                v = self.number(wide[k].iloc[i])
                if p.running:
                    if v is not None:
                        ws.write_number(r, 2 + k, v, self.f["int"])
                    continue
                test = f'{_ref(p.date)},">="&$A{r + 1},{_ref(p.date)},"<"&$B{r + 1}'
                fn = "SUMIFS" if p.how == "sum" else "AVERAGEIFS"
                text = f"{fn}({_ref(c)},{test})"
                self.s["Chart data"].write_formula(r, 2 + k, f"=IF(COUNTIFS({test})=0,NA(),{text})" if p.how == "sum" else f"=IFERROR({text},NA())", self.f["int"] if p.how == "sum" else self.f["dec"], "#N/A" if v is None else v)
        last = top + n - 1
        form = {"Month": "mmm yy", "Quarter": "mmm yy", "Year": "yyyy"}.get(p.freq, "d mmm yy")
        series = [{"name": ["Chart data", self.row, 2 + k], "categories": ["Chart data", top, 0, last, 0], "values": ["Chart data", top, 2 + k, last, 2 + k], **({"marker": {"type": "circle", "size": 4, "fill": {"color": NAVY if k == 0 else GREY}, "border": {"none": True}}} if n <= 60 else {}),
                   "line": {"color": NAVY if k == 0 else GREY, "width": 2.25, **({"dash_type": "dash"} if k else {})}} for k in range(len(columns))]
        verb = "Running total of" if p.running else {"sum": "Sum of", "mean": "Average of"}[p.how]
        self.add({"type": "line"}, f"{verb} {' and '.join(columns)} per {p.freq.lower()}", "A period without rows is a gap, not zero.", series, x_axis={"num_format": form, **self.labels(n)}, y_axis=self.axis(p.num))
        self.row = last + 3

    def labels(self, n: int) -> dict:
        step = math.ceil(n / 10)
        unit = {"Year": ("years", 1), "Quarter": ("months", 3), "Month": ("months", 1), "Week": ("days", 7), "Day": ("days", 1)}.get(self.p.freq)
        return {"date_axis": True, "major_unit": step * unit[1], "major_unit_type": unit[0]} if unit else {"interval_unit": step}

    def unreported(self) -> bool:
        """True when some rows have no accounts yet, or every row is a running total: then one dot or count per row misleads."""
        p = self.p
        return p.running or bool(p.day is not None and p.date is not None and (self.df[p.date] > p.day).any())

    def scatter(self) -> None:
        p = self.p
        if p.num is None or p.num2 is None or self.unreported() or len(self.df[[p.num, p.num2]].dropna()) < 10:
            return
        x, y = (p.num2, p.num)
        few = len(self.df) > POINTS
        self.add({"type": "scatter"}, f"{y} against {x}", f"One dot per row{f', the first {POINTS:,} rows' if few else ''}. The line shows the straight-line relation; it does not prove a cause.",
                 [{"name": y, "categories": self.range(x), "values": self.range(y), "marker": {"type": "circle", "size": 4, "fill": {"color": TEAL, "transparency": 50}, "border": {"none": True}},
                   "trendline": {"type": "linear", "line": {"color": RED, "width": 1.5}, "display_r_squared": True}}], x, y, x_axis=self.axis(x), y_axis=self.axis(y))

    def histogram(self) -> None:
        p, v = self.p, self.df[self.p.num].dropna() if self.p.num else pd.Series(dtype=float)
        if len(v) < 20 or v.nunique() < 3 or self.unreported():
            return
        whole = bool((v % 1 == 0).all())
        each = whole and v.max() - v.min() < 15             # a rating or a count: one column per value
        rough = 1 if each else (v.quantile(0.99) - v.quantile(0.01)) / min(20, max(6, int(math.sqrt(len(v)))))
        if rough <= 0:
            return
        unit = 10 ** math.floor(math.log10(rough))
        width = next(unit * k for k in (1, 2, 5, 10) if unit * k >= rough * 0.999)
        width = max(1, width) if whole else width
        if each:
            bounds = [(k, k + 1) for k in range(int(v.min()), int(v.max()) + 1)]
        else:
            first = math.floor(v.quantile(0.01) / width) * width
            edges = [first + k * width for k in range(int(math.ceil((v.quantile(0.99) - first) / width)) + 1)]
            edges = edges[1:] if len(edges) > 3 and not (v < edges[0]).any() else edges            # no empty column at either end
            edges = edges[:-1] if len(edges) > 3 and not (v >= edges[-1]).any() else edges
            bounds = [(None, edges[0]), *zip(edges[:-1], edges[1:]), (edges[-1], None)]
        ws, top = self.s["Chart data"], self.row + 1
        ws.write_row(self.row, 0, [f"{p.num} from", "To (not included)", "Interval", "Rows"], self.f["head"])
        show = lambda x: f"{x:,.0f}" if width >= 1 else f"{x:g}" if abs(x) < 1e-9 or width >= 0.01 else f"{x:.3g}"
        for i, (a, b) in enumerate(bounds):
            r = top + i
            if a is not None:
                ws.write_number(r, 0, round(a, 10))
            if b is not None:
                ws.write_number(r, 1, round(b, 10))
            ws.write_string(r, 2, show(a) if each else f"under {show(b)}" if a is None else f"{show(a)} and over" if b is None else f"{show(a)}–{show(b)}")
            test = ",".join([*([f'{_ref(p.num)},">="&$A{r + 1}'] if a is not None else []), *([f'{_ref(p.num)},"<"&$B{r + 1}'] if b is not None else [])])
            low = v >= round(a, 10) if a is not None else pd.Series(True, index=v.index)
            high = v < round(b, 10) if b is not None else pd.Series(True, index=v.index)
            got = int((low & high).sum())
            self.formula("Chart data", r, 3, f"=COUNTIFS({test})", got, self.f["int"])
        last = top + len(bounds) - 1
        self.add({"type": "column"}, f"How {p.num} is spread", "Rows per value." if each else "Rows per interval. The first and last columns gather the extremes.", [{"name": "Rows", "categories": ["Chart data", top, 2, last, 2], "values": ["Chart data", top, 3, last, 3], "gap": 4, "fill": {"color": TEAL}}], p.num, "Rows")
        self.row = last + 3

    def mix(self) -> None:
        p = self.p
        if p.cat is None or p.cat2 is None:
            return
        d = self.df[[p.cat, p.cat2]].dropna()
        rows, parts = list(d[p.cat].value_counts().index[:10]), list(d[p.cat2].value_counts().index[:8])
        if not rows or len(parts) < 2:
            return
        share = pd.crosstab(d[p.cat], d[p.cat2], normalize="index").loc[rows, parts]
        if float((share.max() - share.min()).max()) < 0.05:          # the same mix everywhere says nothing
            return
        live = _plain(list(d[p.cat].unique())) and _plain(list(d[p.cat2].unique()))
        ws, head = self.s["Chart data"], self.row
        plain = lambda g: g.item() if isinstance(g, (np.integer, np.floating)) else g
        ws.write(head, 0, p.cat, self.f["head"])
        for k, b in enumerate(parts):
            ws.write(head, k + 1, plain(b), self.f["head"])
        count = d.groupby([p.cat, p.cat2], observed=True).size()
        from xlsxwriter.utility import xl_col_to_name as letter
        for i, a in enumerate(rows):
            r = head + 1 + i
            ws.write(r, 0, plain(a))
            for k, b in enumerate(parts):
                n = int(count.get((a, b), 0))
                if live:
                    self.formula("Chart data", r, k + 1, f'=COUNTIFS({_ref(p.cat)},"="&$A{r + 1},{_ref(p.cat2)},"="&{letter(k + 1)}${head + 1})', n, self.f["int"])
                else:
                    ws.write_number(r, k + 1, n, self.f["int"])
        last = head + len(rows)
        colors = [TEAL, NAVY, "#F0AD4E", "#7FB8B8", "#8C8C8C", "#B5651D", "#9DC3E6", GREY]
        self.add({"type": "bar", "subtype": "percent_stacked"}, f"Share of {p.cat2} within each {p.cat}", "Every bar is 100 % of the rows in its group.",
                 [{"name": ["Chart data", head, k + 1], "categories": ["Chart data", head + 1, 0, last, 0], "values": ["Chart data", head + 1, k + 1, last, k + 1], "gap": 45, "fill": {"color": colors[k]}} for k in range(len(parts))], x_axis={"num_format": "0%"})
        self.row = last + 3

    def visuals(self, wanted: list) -> None:
        """The charts the visual expert has chosen come first. A chart that Excel does not have is replaced by the closest one."""
        closest = {"Deviation": self.by_group, "Ranking": self.by_group, "Magnitude": self.by_group, "Change over time": self.over_time, "Correlation": self.scatter, "Distribution": self.histogram, "Part-to-whole": self.mix, "Flow": self.mix}
        done = []
        for make in [*(closest[w] for w in wanted), self.by_group, self.over_time, self.scatter, self.histogram, self.mix]:
            if make not in done:
                done.append(make)
                make()
        ws = self.s["Visuals"]
        ws.write(0, 0, "Visuals", self.f["h1"])
        ws.write(1, 0, "Ordinary Excel charts. Click one to change it. They follow the table in Data.")
        ws.set_column(0, 30, 9.3)
        for i, (chart, title, note) in enumerate(self.charts):
            r, c = 3 + (i // 2) * 20, (i % 2) * 10
            ws.write(r, c, note, self.book.add_format({"italic": True, "font_color": "#595959"}))
            ws.insert_chart(r + 1, c, chart, {"description": f"{title}. {note}"})
        if not self.charts:
            ws.write(3, 0, "The file has no numbers or categories to draw.")

    # -- ToolPak
    def toolpak(self) -> None:
        from xlsxwriter.utility import xl_col_to_name as letter
        ws, p, df = self.s["ToolPak"], self.p, self.df
        ws.freeze_panes(1, 0)
        guide: list = []
        if p.target is None:
            ws.write(0, 0, "The file has no number with at least 10 values, so there is nothing for the ToolPak to work on.")
            return
        X = {c: df[c].astype(float) for c in p.numbers if c != p.target and df[c].nunique() > 1 and df[c].notna().mean() >= 0.7}
        for c in cf.column_roles(df)["cat"]:
            if c in X or c == p.target or c in p.texts or pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() > 8 or df[c].notna().mean() < 0.7:
                continue
            levels = list(df[c].value_counts().index)
            for g in levels[1:]:            # the most common group is what the others are compared with
                X[f"{c} = {g}"] = (df[c] == g).astype(float).where(df[c].notna())
            guide.append(f"{c}: the columns show the difference from “{levels[0]}”.")
        table = pd.DataFrame({p.target: df[p.target].astype(float), **X}).dropna()
        # A column that follows from the others stops the regression in Excel
        keep, base = [], np.ones((len(table), 1))
        for c in table.columns[1:]:
            v = table[c].to_numpy(float)
            if len(table) < 3 or v.std() == 0:
                continue
            z = ((v - v.mean()) / v.std())[:, None]
            left = z - base @ np.linalg.lstsq(base, z, rcond=None)[0]
            if float((left ** 2).mean()) > 1e-6:
                keep.append(c)
                base = np.hstack([base, z])
        dropped = [c for c in table.columns[1:] if c not in keep]
        order = sorted(keep, key=lambda c: -abs(np.nan_to_num(table[c].corr(table[p.target]))))
        keep = [c for c in keep if c in order[:REGRESSION_X]]
        table = table[[p.target, *keep]]
        names = column_names(table.columns)
        for i, c in enumerate(table.columns):
            ws.write_string(0, i, names[c], self.f["head"])
            ws.set_column(i, i, min(28, max(11, len(names[c]) + 2)))
            for r, v in enumerate(table[c].tolist()):
                ws.write_number(r + 1, i, v)
        last, end, g = len(table) + 1, letter(len(table.columns) - 1), len(table.columns) + 1
        ws.set_column(g, g, 24)
        ws.set_column(g + 1, g + 1, 95)
        ws.write(0, g, "How to use it", self.f["h2"])
        lines = [("Turn it on (once)", "File > Options > Add-ins > Manage: Excel Add-ins > Go > Analysis ToolPak. It is then under Data > Data Analysis."),
                 ("Descriptive Statistics", f"Input Range: $A$1:${end}${last} · tick Labels in First Row and Summary statistics"),
                 ("Correlation", f"Input Range: $A$1:${end}${last} · tick Labels in First Row")]
        if keep:
            lines += [("Regression", f"Input Y Range: $A$1:$A${last} · Input X Range: $B$1:${end}${last} · tick Labels and Residual Plots"),
                      ("Read the regression", f"R Square is the share of {p.target} that is explained. A P-value under 0.05 means that the column is hardly there by chance. It does not prove a cause.")]
        lines += [("Histogram", f"Input Range: $A$1:$A${last} · leave Bin Range empty · tick Labels and Chart Output"), ("Rows", f"{len(table):,} of {len(df):,} rows. The ToolPak does not accept empty cells, so rows with gaps are left out."), ("Not live", "This sheet holds values. Make the file again when the data changes.")]
        if dropped:
            lines.append(("Left out", f"{', '.join(dropped[:6])}: these follow from the other columns, and would stop the regression."))
        if len(order) > REGRESSION_X:
            lines.append(("At most 16", f"Excel's regression takes {REGRESSION_X} X columns. The {REGRESSION_X} that follow {p.target} closest are kept, of {len(order)}."))
        lines += [("Categories", t) for t in guide]
        for i, (a, b) in enumerate(lines):
            ws.write_string(i + 1, g, a, self.f["bold"])
            ws.write_string(i + 1, g + 1, b)
        self.toolgroups()

    def toolgroups(self) -> None:
        from xlsxwriter.utility import xl_col_to_name as letter
        ws, p = self.s["ToolPak groups"], self.p
        cat = p.cat if p.cat != p.target else p.cat2
        d = self.df[[p.target, cat]].dropna() if cat and cat != p.target else None
        size = d[cat].value_counts() if d is not None else pd.Series(dtype=int)
        groups = list(size[size >= 2].index[:12])
        if len(groups) < 2:
            ws.write(0, 0, "The file has no category with at least two groups to compare.")
            return
        ws.freeze_panes(1, 0)
        names = column_names([str(g) for g in groups])
        for i, g in enumerate(groups):
            ws.write_string(0, i, names[str(g)], self.f["head"])
            ws.set_column(i, i, min(24, max(11, len(names[str(g)]) + 2)))
            for r, v in enumerate(d.loc[d[cat] == g, p.target].tolist()):
                ws.write_number(r + 1, i, v)
        k, last = len(groups) + 1, int(size[groups].max()) + 1
        ws.set_column(k, k, 24)
        ws.set_column(k + 1, k + 1, 95)
        ws.write(0, k, f"{p.target}, one column per {cat}", self.f["h2"])
        pair = [int(size[g]) + 1 for g in groups[:2]]
        for i, (a, b) in enumerate((("ANOVA: Single Factor", f"Input Range: $A$1:${letter(len(groups) - 1)}${last} · Grouped By: Columns · tick Labels in First Row"),
                                    ("t-Test: Two-Sample Assuming Unequal Variances", f"Variable 1: $A$1:$A${pair[0]} · Variable 2: $B$1:$B${pair[1]} · tick Labels"),
                                    ("Read it", "A P-value under 0.05 means that the averages hardly differ by chance alone. Look at how large the difference is before you act on it."))):
            ws.write_string(i + 1, k, a, self.f["bold"])
            ws.write_string(i + 1, k + 1, b)

    # -- Python and Copilot
    def scripts(self) -> list:
        """(title, code). Each can be pasted into its own cell."""
        p, load = self.p, f'df = xl("{TABLE}[#All]", headers=True)'
        out = [("Read the table and describe it", f"{load}\ndf.describe(include='all').T")]
        if p.cat and p.num:
            out.append((f"{p.num} by {p.cat}", f"{load}\n(df.groupby({_py(p.cat)})[{_py(p.num)}]\n   .agg(['count', '{'sum' if p.how == 'sum' else 'mean'}', 'median', 'std'])\n   .sort_values('{'sum' if p.how == 'sum' else 'mean'}', ascending=False))"))
        if p.cat and p.num and p.budget and not p.running:
            keep = f"df = df[pd.to_datetime(df[{_py(p.date)}]) <= '{p.day:%Y-%m-%d}']\n" if p.day is not None else ""
            out.append(("Overspend, positive = over budget", f"{load}\n{keep}v = df.groupby({_py(p.cat)})[[{_py(p.num)}, {_py(p.num2)}]].sum()\nv['Variance'] = v[{_py(p.num)}] - v[{_py(p.num2)}]\nv['Variance %'] = v['Variance'] / v[{_py(p.num2)}]\nv.sort_values('Variance', ascending=False)"))
        if p.cat and p.num:
            out.append((f"Box plot of {p.num}", f"import seaborn as sns\nimport matplotlib.pyplot as plt\n{load}\nfig, ax = plt.subplots(figsize=(8, 5))\nsns.boxplot(data=df, x={_py(p.num)}, y={_py(p.cat)}, orient='h', ax=ax)\nfig"))
        x = [c for c in p.numbers if c != p.target][:8]
        if p.target and x:
            out.append((f"Regression: what goes with {p.target}", f"import statsmodels.api as sm\n{load}\nx = {x!r}\nd = df[[{_py(p.target)}, *x]].astype(float).dropna()\nfit = sm.OLS(d[{_py(p.target)}], sm.add_constant(d[x])).fit()\npd.DataFrame({{'Effect': fit.params, 'P-value': fit.pvalues}})"))
        if len(p.numbers) > 2:
            out.append(("Correlations as a heat map", f"import seaborn as sns\nimport matplotlib.pyplot as plt\n{load}\nfig, ax = plt.subplots(figsize=(7, 6))\nsns.heatmap(df[{p.numbers[:10]!r}].corr(method='spearman'), vmin=-1, vmax=1, cmap='coolwarm', annot=True, fmt='.1f', ax=ax)\nfig"))
        return out

    def python(self) -> None:
        ws = self.s["Python"]
        ws.set_column(0, 0, 34)
        ws.set_column(1, 1, 110)
        ws.write(0, 0, "Python in Excel", self.f["h1"])
        ws.merge_range(1, 0, 1, 1, "Choose an empty cell on a new sheet, then Formulas > Insert Python (or type =PY and press Tab). Copy the code from the grey cell, paste it, and press Ctrl+Enter. Needs a Microsoft 365 plan with Python in Excel. " + CLOUD, self.f["note"])
        ws.set_row(1, 45)
        for i, (title, code) in enumerate(self.scripts()):
            ws.write_string(3 + i, 0, title, self.f["wrap"])
            ws.write_string(3 + i, 1, code, self.f["code"])
            ws.set_row(3 + i, min(400, 15 * (code.count("\n") + 1) + 6))

    def questions(self) -> list:
        p, out = self.p, []
        if p.num and p.cat:
            out += [f"Which {p.cat} has the highest {p.num}, and how large is the difference to the others?", f"Create a PivotTable with {p.cat} in rows and the {p.how if p.how == 'sum' else 'average'} of {p.num} in values."]
        if p.budget:
            out += [f"Add a column called Variance that is {p.num} minus {p.num2}, and highlight values above 0 in red.", "Where is the largest overspend, and which rows cause it? Overspend is a positive number."]
        if p.num and p.date:
            out += [f"Show {p.num} per {p.freq.lower()} as a line chart, and point out what stands out.", f"Is there a trend or a season in {p.num}?"]
        if p.num and p.num2 and not p.budget:
            out.append(f"Is there a relation between {p.num2} and {p.num}? Show it in a scatter chart, and say what else could explain it.")
        if p.num:
            out.append(f"Are there unusual values in {p.num}? List the rows.")
        if p.texts:
            out.append(f"Summarise the main themes in {p.texts[0]}, with the number of rows for each.")
        return out + ["What are the three most important findings in this table, and how sure are they?"]

    def copilot(self) -> None:
        ws = self.s["Copilot"]
        ws.set_column(0, 0, 130, self.f["wrap"])
        ws.write(0, 0, "Copilot", self.f["h1"])
        ws.write(1, 0, "Save the file to OneDrive or SharePoint first. Copilot does not work on a file that only is on your computer. Click a cell in the table on Data, open Copilot, and paste a question. Check the numbers against Summary. " + CLOUD, self.f["note"])
        ws.set_row(1, 45)
        for i, q in enumerate(self.questions()):
            ws.write_string(3 + i, 0, q, self.f["wrap"])

    def start(self) -> None:
        ws, df, p = self.s["Start here"], self.df, self.p
        ws.set_column(0, 0, 20)
        ws.set_column(1, 1, 105, self.f["wrap"])
        ws.write(0, 0, self.title, self.f["h1"])
        ws.write(1, 0, f"{len(df):,} rows and {len(df.columns)} columns, prepared in EDA-ML.")
        r = 3
        ws.write(r, 0, "Sheets", self.f["h2"])
        about = {"Data": f"The prepared data as one table called {TABLE}. Ready for PivotTables (Insert > PivotTable), slicers (Table Design > Insert Slicer) and Power Query.", "Visuals": "Charts chosen for this file. They follow the table.", "Summary": "Key figures as live formulas" + (", with overspend as a positive number." if p.budget else "."),
                 "ToolPak": "Numbers only and no gaps, with the exact ranges for correlation and regression.", "ToolPak groups": "One column per group, for ANOVA and t-tests.", "Python": "Code to paste into Python in Excel.", "Copilot": "Questions to ask Copilot about this file.", "Chart data": "What the charts are drawn from."}
        for name, text in about.items():
            r += 1
            ws.write_url(r, 0, f"internal:'{name}'!A1", self.f["link"], name)
            ws.write_string(r, 1, text, self.f["wrap"])
        for head, lines in (("What was prepared", [*self.prepared, *p.notes] or ["Nothing was changed."]), ("Next steps", self.steps()), ("Keep in mind", [CLOUD, "The workbook shows where to look. A pattern in the data does not prove what causes it."])):
            r += 2
            ws.write(r, 0, head, self.f["h2"])
            for t in lines:
                r += 1
                ws.write_string(r, 1, t, self.f["wrap"])
        ws.activate()

    def steps(self) -> list:
        p = self.p
        out = ["Look through Visuals, and pick the chart that answers your question."]
        if p.budget:
            out.append(f"Read the variance by {p.cat or 'group'} on Summary, and follow the largest overspend down to the rows in Data.")
        if p.cat and p.num:
            out.append(f"Make a PivotTable from Data with {p.cat} in rows and {p.num} in values.")
        if p.target and len(p.numbers) > 1:
            out.append(f"Run the regression on ToolPak to see what goes together with {p.target}.")
        return out


def tp_offset(freq: str):
    return pd.tseries.frequencies.to_offset(tp.FREQUENCIES[freq][1])


def build(df: pd.DataFrame, title: str = "Data", budget: dict | None = None, question: str = "", target: str | None = None, prepared: list = ()) -> bytes:
    """The workbook as bytes. `budget` comes from src.infer, and `prepared` says in words what has been done with the data."""
    if df.empty or not len(df.columns):
        raise ValueError("The table has no rows.")
    clean, notes = tidy(df)
    names = column_names(df.columns)
    budget = {**budget, **{k: names[budget[k]] for k in ("actual", "budget", "date")}} if budget else None
    p = plan(clean, budget, names.get(target))
    p.notes = notes
    picks = ve.suggest(clean, cf.column_roles(clean), budget, question)[0]
    asked = ve.named(question, list(clean.columns)) if question else []          # the columns in the question decide what the summary is about
    roles = cf.column_roles(clean)
    if cat := next((c for c in asked if c in roles["cat"] and c not in p.texts and c != p.num and clean[c].nunique() <= 50), None):
        p.cat, p.cat2 = cat, p.cat if p.cat2 == cat or p.cat2 is None else p.cat2
        p.cat2 = None if p.cat2 is not None and clean[p.cat2].nunique() > 8 else p.cat2
    num = next((c for c in asked if c in p.numbers and c != p.cat), None)
    if num and num != p.num and not p.budget and not p.running:
        p.num2 = p.num if p.num2 in (num, None) else p.num2
        p.num, p.target = num, p.target if target else num
        if p.date is not None:
            kind = infer.measure_kind(clean, p.date, num, infer.line_columns(clean, p.date))
            p.how, p.running = ("sum" if kind.how == "last" else kind.how), kind.how == "last"
            p.day = cf.one_date(clean, p.date, num)[1] if p.running else None
    b = _Book(clean, p, title, list(prepared))
    b.data()
    b.summary()
    b.visuals([x.chart.purpose for x in picks])
    b.toolpak()
    b.python()
    b.copilot()
    b.start()
    b.book.close()
    return b.out.getvalue()
