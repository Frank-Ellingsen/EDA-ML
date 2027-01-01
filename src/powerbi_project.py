"""
Power BI specialist: the prepared data as a Power BI project (PBIP) with a star schema, a date table and measures.

The model is written as TMDL, which is text. The data are Parquet files, which keep the types and load fast. Power BI reads them
from the folder in the parameter DataFolder, so that is the only thing to change when the folder is moved.
"""
from __future__ import annotations

import io
import json
import re
import uuid
import zipfile
from dataclasses import dataclass, field

import pandas as pd

from src import chart_finder as cf
from src import excel_book as xb
from src import infer
from src import visual_expert as ve

FACT, DATES, MEASURES, DAY_KEY = "Fact", "DimDate", "_Measures", "Date key"
MOST_DIMS, MOST_LEVELS, NUMBERS = 6, 5000, 12
RED, GREEN = "#C00000", "#2E8B57"
WHOLE, DECIMAL, PERCENT, CHANGE = "#,0", "#,0.00", "0.0%", "+#,0;-#,0;0"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"


@dataclass
class Measure:
    name: str
    dax: str
    form: str = WHOLE
    folder: str = "Key figures"
    about: str = ""


@dataclass
class Model:
    tables: dict                        # name -> table, the fact table first
    links: list                         # (column in the fact table, dimension, its key)
    plan: xb.Plan
    measures: list = field(default_factory=list)
    main: str = ""                      # the measure that the visuals start from
    notes: list = field(default_factory=list)
    more: list = field(default_factory=list)    # links from other tables: (table, column, dimension, its key)
    of: dict = field(default_factory=dict)      # number -> the measure to show it with


# ---- Names ------------------------------------------------------------------
def _q(name: str) -> str:
    """A name in TMDL."""
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else "'" + name.replace("'", "''") + "'"


def _col(table: str, column: str) -> str:
    return f"'{table.replace(chr(39), chr(39) * 2)}'[{column.replace(']', ']]')}]"


def _ref(measure: str) -> str:
    return f"[{measure.replace(']', ']]')}]"


def _date(day) -> str:
    return f"DATE ( {day.year}, {day.month}, {day.day} )"


def _id(*parts) -> str:
    """The same model gives the same ids, so Git only shows what has changed."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "eda-ml/" + "/".join(parts)))


# ---- The star ---------------------------------------------------------------
def _same_in_power_bi(s: pd.Series) -> bool:
    """True when two different values are the same key in Power BI, which ignores case and spaces at the end."""
    v = pd.Series(s.dropna().unique()).astype(str)
    return v.str.rstrip().str.casefold().duplicated().any()


def star(df: pd.DataFrame, p: xb.Plan) -> tuple[dict, list]:
    """(tables, links). Each category becomes a dimension, and takes with it the columns that follow from it, such as the name of an account."""
    number = set(p.numbers)
    codes = [c for c in df.columns if c not in number and c not in p.texts and not pd.api.types.is_datetime64_any_dtype(df[c]) and not pd.api.types.is_float_dtype(df[c]) and not infer.is_year(df[c])]
    levels = {c: df[c].nunique() for c in codes}
    able = [c for c in codes if 2 <= levels[c] <= min(MOST_LEVELS, max(2, df[c].notna().sum() / 3)) and not _same_in_power_bi(df[c])]
    fact, tables, links, taken = df.copy(), {}, [], {FACT.casefold(), DATES.casefold(), MEASURES.casefold()}
    used: set = set()
    for key in sorted(able, key=lambda c: -levels[c]):           # the finest first, since the others can follow from it
        if key in used or len(links) >= MOST_DIMS:
            continue
        rows = df[df[key].notna()]
        follows = [c for c in able if c != key and c not in used and levels[c] <= levels[key] and rows.groupby(key, observed=True)[c].nunique(dropna=False).max() == 1]
        name = f"Dim {re.sub(r'[^0-9A-Za-zÀ-ÿ _-]+', ' ', key).strip() or len(links) + 1}"[:80]
        while name.casefold() in taken:
            name += " 2"
        taken.add(name.casefold())
        tables[name] = rows[[key, *follows]].drop_duplicates(key).sort_values(key).reset_index(drop=True)
        links.append((key, name, key))
        used |= {key, *follows}
        fact = fact.drop(columns=follows)
    return {FACT: fact, **tables}, links


def _dates(days: pd.Series) -> pd.DataFrame:
    """Whole years, without holes, which time intelligence needs."""
    d = pd.DataFrame({"Date": pd.date_range(f"{days.min().year}-01-01", f"{days.max().year}-12-31", freq="D")})
    t = d.Date.dt
    d["Year"], d["Quarter"], d["Month no"] = t.year.astype("int64"), "Q" + t.quarter.astype(str), t.month.astype("int64")
    d["Month"] = t.month.map(dict(enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)))
    d["Year month"] = t.year.astype(str) + "-" + t.month.astype(str).str.zfill(2)
    d["Weekday no"] = (t.dayofweek + 1).astype("int64")
    d["Weekday"] = t.dayofweek.map(dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split())))
    return d


# ---- Measures ---------------------------------------------------------------
def _measures(m: Model, df: pd.DataFrame) -> None:
    p, out, names = m.plan, m.measures, set()

    def add(name, dax, form=WHOLE, folder="Key figures", about="") -> str:
        base, n = name, 2
        while name.casefold() in names:
            name, n = f"{base} ({n})", n + 1
        names.add(name.casefold())
        out.append(Measure(name, dax, form, folder, about))
        return name

    form = lambda c: WHOLE if df[c].dropna().abs().median() >= 100 else DECIMAL
    add("Rows", f"COUNTROWS ( '{FACT}' )", about="Number of rows")
    day = f"'{DATES}'[Date]"
    total = {}
    lines = infer.line_columns(df, p.date) if p.date is not None else []
    hows = {c: infer.measure_kind(df, p.date, c, lines).how if p.date is not None else None for c in p.numbers[:NUMBERS]}
    running = [c for c, how in hows.items() if how == "last"]
    if p.running:
        running = list(dict.fromkeys([p.num, *([p.num2] if p.budget else []), *running]))
    if p.budget and p.day is not None:
        last = add("Last reported day", _date(p.day), "yyyy-mm-dd", "Budget", "Budget after this day is left out of the variance. Change it when new accounts are in")
    if running:
        day_read = p.day if p.day is not None else df[p.date].max()
        last = last if p.budget and p.day is not None else add("Last reported day", _date(day_read), "yyyy-mm-dd", "Key figures", "Running totals are read up to this day")
        for c in running:
            total[c] = add(f"{c} to date", (f"VAR Reported = {_ref(last)}\nVAR LastDay =\n    CALCULATE (\n        MAX ( {_col(FACT, DAY_KEY)} ),\n        REMOVEFILTERS ( '{FACT}' ),\n        VALUES ( {day} ),\n        KEEPFILTERS ( {day} <= Reported )\n    )\n"
                                                   f"RETURN\n    CALCULATE ( SUM ( {_col(FACT, c)} ), KEEPFILTERS ( {day} = LastDay ) )"), form(c), "Key figures", f"{c} is a running total, so it is read on the last reported day and never summed over time")
    for c in p.numbers[:NUMBERS]:
        if c in total:
            continue
        flow = c == p.num and p.how == "sum" or c == p.num2 and p.budget
        if hows[c] != "mean" or flow:
            total[c] = add(f"Total {c}", f"SUM ( {_col(FACT, c)} )", form(c), "Key figures" if flow else "Numbers", "" if flow else "Only has meaning for amounts and quantities, not for prices and rates")
        average = add(f"Average {c}", f"AVERAGE ( {_col(FACT, c)} )", form(c) if form(c) == DECIMAL else WHOLE, "Key figures" if c == p.num else "Numbers")
        if c == p.num and not flow:
            total[c] = average
    for c in hows:                      # a price or a rate has only an average
        if c not in total:
            total[c] = next(x.name for x in out if x.name.startswith("Average ") and _col(FACT, c) in x.dax)
    m.of = total
    main = m.main = total.get(p.num, "Rows")
    shape = next(x.form for x in out if x.name == main)
    if p.budget:
        plan = total[p.num2]
        if p.day is not None and not p.running:
            plan = add(f"{p.num2} to date", f"VAR Reported = {_ref(last)}\nRETURN\n    CALCULATE ( {_ref(plan)}, KEEPFILTERS ( {day} <= Reported ) )", WHOLE, "Budget", "Budget for the days that have accounts")
            actual = add(f"{p.num} to date", f"VAR Reported = {_ref(last)}\nRETURN\n    CALCULATE ( {_ref(main)}, KEEPFILTERS ( {day} <= Reported ) )", WHOLE, "Budget")
        else:
            actual = main
        gap = add("Variance", f"VAR Actual = {_ref(actual)}\nVAR Budget = {_ref(plan)}\nRETURN\n    IF ( NOT ISBLANK ( Actual ) || NOT ISBLANK ( Budget ), Actual - Budget )", CHANGE, "Budget", "Actual - budget. Overspend is positive")
        add("Variance %", f"VAR Gap = {_ref(gap)}\nVAR Budget = {_ref(plan)}\nRETURN\n    DIVIDE ( Gap, ABS ( Budget ) )", "+0.0%;-0.0%;0.0%", "Budget", "Variance as a share of the budget. Overspend is positive")
        add("Variance colour", f"VAR Gap = {_ref(gap)}\nRETURN\n    SWITCH ( TRUE (), Gap > 0, \"{RED}\", Gap < 0, \"{GREEN}\", \"#595959\" )", "", "Budget", "For conditional formatting: red is overspend")
    if DATES in m.tables and p.num is not None and not p.running:
        span = m.tables[FACT][DAY_KEY].dropna()
        if p.how == "sum":
            add(f"{main} year to date", f"TOTALYTD ( {_ref(main)}, {day} )", shape, "Over time")
            add(f"{main} mean per month, last 3", f"VAR LastThree = DATESINPERIOD ( {day}, MAX ( {day} ), -3, MONTH )\nVAR Months = CALCULATE ( DISTINCTCOUNT ( '{DATES}'[Year month] ), LastThree )\nRETURN\n    DIVIDE ( CALCULATE ( {_ref(main)}, LastThree ), Months )", shape, "Over time")
        if span.dt.year.nunique() > 1:
            before = add(f"{main} last year", f"CALCULATE ( {_ref(main)}, SAMEPERIODLASTYEAR ( {day} ) )", shape, "Over time")
            move = add(f"{main} change", f"VAR ThisYear = {_ref(main)}\nVAR LastYear = {_ref(before)}\nRETURN\n    IF ( NOT ISBLANK ( ThisYear ) && NOT ISBLANK ( LastYear ), ThisYear - LastYear )", CHANGE if shape == WHOLE else "+#,0.00;-#,0.00;0.00", "Over time", "Compared with the same period last year")
            add(f"{main} change %", f"VAR Change = {_ref(move)}\nVAR LastYear = {_ref(before)}\nRETURN\n    DIVIDE ( Change, ABS ( LastYear ) )", "+0.0%;-0.0%;0.0%", "Over time")
    if p.how == "sum" and p.num is not None and not p.budget:
        add(f"{main} share", f"VAR Part = {_ref(main)}\nVAR Whole = CALCULATE ( {_ref(main)}, ALLSELECTED () )\nRETURN\n    DIVIDE ( Part, Whole )", PERCENT, "Key figures", "Share of everything that is selected on the page")


def model(df: pd.DataFrame, budget: dict | None = None) -> Model:
    """Star schema and measures. Everything is judged from the values."""
    if df.empty or not len(df.columns):
        raise ValueError("The table has no rows.")
    clean, notes = xb.tidy(df)
    names = xb.column_names(df.columns)
    budget = {**budget, **{k: names[budget[k]] for k in ("actual", "budget", "date")}} if budget else None
    p = xb.plan(clean, budget)
    tables, links = star(clean, p)
    if p.date is not None:
        fact = tables[FACT]
        key = DAY_KEY
        while key.casefold() in {c.casefold() for c in fact.columns}:
            fact = fact.rename(columns={next(c for c in fact.columns if c.casefold() == key.casefold()): f"{key} (source)"})
        fact[key] = fact[p.date].dt.normalize()                  # a time of day would not match the date table
        tables[FACT] = fact
        tables[DATES] = _dates(fact[key].dropna())
        links.append((key, DATES, "Date"))
    m = Model(tables, links, p, notes=notes)
    _measures(m, clean)
    return m


def _links(m: Model) -> list:
    return [*((FACT, a, t, k) for a, t, k in m.links), *m.more]


# ---- TMDL -------------------------------------------------------------------
def _block(text: str, tabs: int) -> str:
    return "\n".join("\t" * tabs + line for line in text.split("\n"))


def _table(name: str, df: pd.DataFrame, m: Model) -> str:
    keys = {(f, a) for f, a, _, _ in _links(m)}
    ones = {(t, k) for _, _, t, k in _links(m)}
    out = [f"table {_q(name)}", f"\tlineageTag: {_id(name)}", *(["\tdataCategory: Time"] if name == DATES else []), ""]
    order = {"Month": "Month no", "Weekday": "Weekday no"} if name == DATES else {}
    for c in df.columns:
        s = df[c]
        kind, form = "string", None
        if pd.api.types.is_datetime64_any_dtype(s):
            timed = (s.dropna() != s.dropna().dt.normalize()).any()
            kind, form = "dateTime", "yyyy-mm-dd hh:nn" if timed else "yyyy-mm-dd"
        elif pd.api.types.is_integer_dtype(s):
            kind, form = "int64", "0"
        elif pd.api.types.is_float_dtype(s):
            kind, form = "double", DECIMAL
        out += [f"\tcolumn {_q(c)}", f"\t\tdataType: {kind}", *(["\t\tisKey"] if (name, c) in ones else []), *(["\t\tisHidden"] if (name, c) in keys or c in order.values() else []), *([f"\t\tformatString: {form}"] if form else []),
                f"\t\tlineageTag: {_id(name, c)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {c}", *([f"\t\tsortByColumn: {_q(order[c])}"] if c in order else []), ""]
    source = f'let\n    Source = Parquet.Document(File.Contents(DataFolder & "{_file(name)}"))\nin\n    Source'
    return "\n".join([*out, f"\tpartition {_q(name)} = m", "\t\tmode: import", "\t\tsource =", _block(source, 4), ""])


def _file(name: str) -> str:
    return re.sub(r"[^0-9A-Za-zÀ-ÿ_-]+", "_", name) + ".parquet"


def _measure_table(m: Model) -> str:
    out = [f"table {MEASURES}", f"\tlineageTag: {_id(MEASURES)}", ""]
    for x in m.measures:
        out += [*([f"\t/// {x.about}"] if x.about else []), f"\tmeasure {_q(x.name)} =", _block(x.dax, 3), *([f"\t\tformatString: {x.form}"] if x.form else []), f"\t\tdisplayFolder: {x.folder}", f"\t\tlineageTag: {_id(MEASURES, x.name)}", ""]
    return "\n".join([*out, "\tcolumn Empty", "\t\tdataType: string", "\t\tisHidden", f"\t\tlineageTag: {_id(MEASURES, 'column', 'Empty')}", "\t\tsummarizeBy: none", "\t\tsourceColumn: Empty", "", f"\tpartition {MEASURES} = m", "\t\tmode: import",
                      "\t\tsource = #table(type table [Empty = text], {})", ""])


def tmdl(m: Model, folder: str) -> dict:
    """path -> text, for the folder `definition` in the semantic model."""
    folder = folder.strip().rstrip("\\/") + "\\data\\"
    names = [*m.tables, MEASURES]
    links = "\n".join(f"relationship {_id('link', *([] if f == FACT else [f]), a, t)}\n\tfromColumn: {_q(f)}.{_q(a)}\n\ttoColumn: {_q(t)}.{_q(k)}\n" for f, a, t, k in _links(m))
    out = {"database.tmdl": "database\n\tcompatibilityLevel: 1606\n",
           "model.tmdl": "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: en-US\n\tdiscourageImplicitMeasures\n\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
                         f"annotation __PBI_TimeIntelligenceEnabled = 0\n\nannotation PBI_QueryOrder = {json.dumps(['DataFolder', *names], ensure_ascii=False)}\n\n" + "\n".join(f"ref table {_q(n)}" for n in names) + "\n",
           "expressions.tmdl": "/// The folder with the Parquet files. Change it under Transform data when the project is moved\n" + f'expression DataFolder = "{folder.replace(chr(34), "")}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n\tlineageTag: {_id("DataFolder")}\n\n\tannotation PBI_ResultType = Text\n'}
    if links:
        out["relationships.tmdl"] = links
    for name, df in m.tables.items():
        out[f"tables/{re.sub(r'[^0-9A-Za-zÀ-ÿ _-]+', '_', name)}.tmdl"] = _table(name, df, m)
    out[f"tables/{MEASURES}.tmdl"] = _measure_table(m)
    return out


# ---- Scripts and guides -----------------------------------------------------
def dax(m: Model) -> str:
    """All the measures as text, for a model you already have."""
    head = [f"// Measures for the table '{FACT}' with the date table '{DATES}'.", "// Variance = actual - budget. Overspend is positive."]
    return "\n\n".join(["\n".join(head), *(f"// {x.folder}{'. ' + x.about if x.about else ''}{'. Format: ' + x.form if x.form else ''}\n{x.name} =\n{x.dax}" for x in m.measures)]) + "\n"


def scripts(m: Model, folder: str) -> dict:
    """Two scripts: one that is a data source, and one that is a step in Power Query."""
    p = m.plan
    folder = folder.strip().rstrip("\\/") + "\\data\\"
    numbers = [c for c in p.numbers if c in m.tables[FACT]][:NUMBERS]
    work = (f"numbers = {numbers!r}\nfor c in numbers:\n    v = pd.to_numeric(dataset[c], errors='coerce')\n    low, high = v.quantile(0.25), v.quantile(0.75)\n    edge = 1.5 * (high - low)\n"
            "    dataset[c + ' unusual'] = ((v < low - edge) | (v > high + edge)).map({True: 'Yes', False: 'No'})\n")
    return {"python/source.py": ("# Power BI Desktop: Get data > Python script. Paste all of this, and choose the table `dataset`.\n# Needs Python with pandas and pyarrow on the same machine. Marks unusual values (outside 1.5 x the interquartile range).\n"
                                 f"import pandas as pd\n\ndataset = pd.read_parquet({folder + _file(FACT)!r})\n\n{work}"),
            "python/step.py": ("# Power Query: select the table Fact, then Transform > Run Python script. Power BI gives the table the name `dataset`.\n# Dates come back as text after a Python step, so set the type of the date columns again afterwards.\n"
                               f"import pandas as pd\n\n{work}")}


CLOSEST = {"Ordered bar": "Clustered bar chart, sorted by value", "Lollipop": "Clustered bar chart, sorted by value", "Diverging bar": "Clustered bar chart", "Bar against a target": "Clustered bar chart", "Variance to average": "Clustered column chart with an average line",
           "Scatterplot": "Scatter chart", "Bubble": "Scatter chart with a size field", "XY heatmap": "Matrix with background colour", "Correlation matrix": "Scatter chart, one pair at a time", "Histogram": "Clustered column chart on a binned column (right-click the column > New group)",
           "Boxplot": "Table with lowest, median and highest per group", "Line": "Line chart", "Moving average": "Line chart", "Running total": "Area chart", "Area": "Area chart", "Share of total area": "100% stacked area chart", "Sparklines": "Line chart with small multiples",
           "Columns over time": "Clustered column chart", "Columns and line": "Line and clustered column chart", "100 % stacked bar": "100% stacked bar chart", "Marimekko": "100% stacked bar chart", "Treemap": "Treemap", "Waterfall": "Waterfall chart", "Sankey": "Matrix with background colour",
           "Column": "Clustered column chart", "Paired bar": "Clustered bar chart"}


def visuals(m: Model, df: pd.DataFrame, picks: list) -> list:
    """(what it shows, visual in Power BI, fields). Python visuals are not suggested, since Microsoft retires them in 2027."""
    p, out = m.plan, []
    home = {c: t for t, d in m.tables.items() if t != FACT for c in d.columns}
    place = lambda c: _col(home.get(c, FACT), c)
    gap = next((x.name for x in m.measures if x.name == "Variance"), None)
    if gap:
        out.append(("Overspend and underspend", "Clustered bar chart, sorted by value", f"Y-axis: {place(p.cat)}. " * bool(p.cat) + f"X-axis: {_ref(gap)}. Colour: conditional formatting > field value > [Variance colour]"))
    out.append(("Key figures", "Card", ", ".join(_ref(x.name) for x in m.measures if x.folder in ("Budget", "Key figures") and x.form not in ("", "yyyy-mm-dd"))[:400]))
    if DATES in m.tables and p.num:
        out.append(("Over time", "Line chart", f"X-axis: {_col(DATES, 'Year month')}. Y-axis: {_ref(m.main)}"))
    for x in picks:
        c = x.columns
        if gap and x.chart.purpose == "Deviation" or x.chart.name == "Line" and DATES in m.tables and c.get("num") == p.num:
            continue                    # already at the top of the list
        fields = [f"Category: {place(c[r])}" for r in ("cat", "cat2") if r in c] + ([f"X-axis: {_col(DATES, 'Year month')}"] if "date" in c and DATES in m.tables else []) + [f"Value: {place(c[r]) if x.chart.purpose in ('Correlation', 'Distribution') else _ref(m.of[c[r]])}" for r in ("num", "num2") if r in c and c[r] in m.of]
        if fields:
            out.append((x.chart.name, CLOSEST.get(x.chart.name, "Table or matrix"), ". ".join(fields) + f". {x.why}"))
    return out


def _python(m: Model) -> str:
    """About the scripts, when the project has any."""
    return """
## Python
`python/source.py` is a data source, and `python/step.py` is a step in Power Query. Both mark unusual values. The model does not need them. A scheduled refresh of Python scripts needs a personal gateway.
""" if m.plan.numbers else ""


def guide(m: Model, title: str, folder: str, shown: list, prepared: list) -> str:
    rows = "\n".join(f"| {a} | {b} | {c.replace('|', '/')} |" for a, b, c in shown)
    links = "\n".join(f"- `{f}[{a}]` → `{t}[{k}]`" for f, a, t, k in _links(m)) or "- None: the file has no categories or dates that make a dimension."
    done = "\n".join(f"- {t}" for t in [*prepared, *m.notes]) or "- Nothing was changed."
    return f"""# {title}: Power BI project

## Open it
1. Unzip everything to `{folder}`.
2. Open `{title}.pbip` in Power BI Desktop, and press **Refresh**.
3. Another folder? **Transform data > Edit parameters > DataFolder**. It must end with `\\data\\`.

If Power BI says that the format is not turned on: File > Options > Preview features > Power BI Project (.pbip).

## The model
`{FACT}` has {len(m.tables[FACT]):,} rows. Relationships, many to one:

{links}

The measures are in `{MEASURES}`. Variance = actual - budget, so overspend is positive. {'Compare [Rows] and the main figure' if any(x.name == 'Rows' for x in m.measures) else 'Compare the total'} with the app before you share the report.

## Suggested visuals
| Shows | Visual | Fields |
|---|---|---|
{rows}

## What was prepared
{done}

## New data
Make the project again in the app, and replace the files in `data`. Your report pages are in the folder that ends with `.Report`, so keep that one.
{_python(m)}"""


# ---- The zip ----------------------------------------------------------------
def _json(x) -> str:
    return json.dumps(x, indent=2, ensure_ascii=False) + "\n"


def _report(name: str) -> dict:
    theme = {"name": "EDA-ML", "dataColors": ["#1F4E79", "#008080", "#F0AD4E", "#7FB8B8", "#8C8C8C", "#B5651D"], "background": "#FFFFFF", "foreground": "#262626", "tableAccent": "#1F4E79", "good": GREEN, "bad": RED, "neutral": "#8C8C8C"}
    page = "start"
    return {"definition.pbir": _json({"$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0", "datasetReference": {"byPath": {"path": f"../{name}.SemanticModel"}}}),
            "definition/version.json": _json({"$schema": SCHEMA + "item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"}),
            "definition/report.json": _json({"$schema": SCHEMA + "item/report/definition/report/3.5.0/schema.json", "themeCollection": {"customTheme": {"name": "EDA-ML.json", "reportVersionAtImport": {"visual": "2.15.0", "report": "3.4.0", "page": "2.3.1"}, "type": "RegisteredResources"}},
                                             "resourcePackages": [{"name": "RegisteredResources", "type": "RegisteredResources", "items": [{"name": "EDA-ML.json", "path": "EDA-ML.json", "type": "CustomTheme"}]}], "settings": {"useStylableVisualContainerHeader": True, "defaultDrillFilterOtherVisuals": True, "useEnhancedTooltips": True}}),
            "definition/pages/pages.json": _json({"$schema": SCHEMA + "item/report/definition/pagesMetadata/1.1.0/schema.json", "pageOrder": [page], "activePageName": page}),
            f"definition/pages/{page}/page.json": _json({"$schema": SCHEMA + "item/report/definition/page/2.1.0/schema.json", "name": page, "displayName": "Page 1", "displayOption": "FitToPage", "height": 720, "width": 1280}),
            "StaticResources/RegisteredResources/EDA-ML.json": _json(theme)}


def _platform(kind: str, name: str) -> str:
    return _json({"$schema": SCHEMA + "gitIntegration/platformProperties/2.0.0/schema.json", "metadata": {"type": kind, "displayName": name}, "config": {"version": "2.0", "logicalId": _id(kind, name)}})


def file_name(title: str) -> str:
    return re.sub(r"[^0-9A-Za-zÀ-ÿ_-]+", "_", title).strip("_")[:60] or "project"


def build(df: pd.DataFrame, title: str = "Data", folder: str = "", budget: dict | None = None, question: str = "", csv: bool = False, prepared: list = ()) -> bytes:
    """The project as a zip. `folder` is where it will be unzipped."""
    name = file_name(title)
    folder = (folder.strip() or f"C:\\PowerBI\\{name}").replace("/", "\\").rstrip("\\")
    m = model(df, budget)
    flat = xb.tidy(df)[0]
    names = xb.column_names(df.columns)
    found = {**budget, **{k: names[budget[k]] for k in ("actual", "budget", "date")}} if budget else None
    shown = visuals(m, flat, ve.suggest(flat, cf.column_roles(flat), found, question)[0])
    return package(m, name, folder, shown, prepared, csv)


def package(m: Model, title: str, folder: str, shown: list, prepared: list = (), csv: bool = False) -> bytes:
    """The zip with a finished model. `shown` is the suggested visuals: (what, visual, fields)."""
    name = file_name(title)
    folder = (folder.strip() or f"C:\\PowerBI\\{name}").replace("/", "\\").rstrip("\\")
    files = {f"{name}.pbip": _json({"$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0", "artifacts": [{"report": {"path": f"{name}.Report"}}], "settings": {"enableAutoRecovery": True}}),
             f"{name}.SemanticModel/.platform": _platform("SemanticModel", name), f"{name}.Report/.platform": _platform("Report", name),
             f"{name}.SemanticModel/definition.pbism": _json({"$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json", "version": "4.2", "settings": {}}),
             **{f"{name}.SemanticModel/definition/{k}": v for k, v in tmdl(m, folder).items()}, **{f"{name}.Report/{k}": v for k, v in _report(name).items()},
             "measures.dax": dax(m), **(scripts(m, folder) if m.plan.numbers else {}), "README.md": guide(m, name, folder, shown, list(prepared)), ".gitignore": "data/\n**/.pbi/localSettings.json\n**/.pbi/cache.abf\n"}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in files.items():
            z.writestr(path, text)
        for t, d in m.tables.items():
            raw = io.BytesIO()
            d.to_parquet(raw, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
            z.writestr(f"data/{_file(t)}", raw.getvalue(), zipfile.ZIP_STORED)
            if csv:
                z.writestr(f"csv/{_file(t)[:-8]}.csv", d.to_csv(index=False).encode("utf-8-sig"))
    return out.getvalue()
