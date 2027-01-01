"""The plan, the limits and the scenarios as an Excel workbook with live formulas, and as a Power BI project."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src import excel_book as xb
from src import optimize as op
from src import powerbi_project as pb

NOTE = "The best plan for the numbers that were given. It is support for a decision, and a person decides."


def excel(s: op.Solution, table: pd.DataFrame, title: str) -> bytes:
    """A workbook where the plan can be changed by hand: the total and what is used follow. `table` compares the scenarios."""
    import xlsxwriter
    from xlsxwriter.utility import xl_rowcol_to_cell as cell
    p, out = s.problem, io.BytesIO()
    with xlsxwriter.Workbook(out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "nan_inf_to_errors": False}) as book:
        f = book.add_format
        h1, h2, head, wrap = f({"bold": True, "font_size": 18, "font_color": xb.NAVY}), f({"bold": True, "font_size": 12, "font_color": xb.TEAL}), f({"bold": True, "bottom": 1, "text_wrap": True, "valign": "top"}), f({"text_wrap": True, "valign": "top"})
        num, own, bold, red = f({"num_format": "#,##0.##"}), f({"num_format": "#,##0.##", "bg_color": "#FFF2CC"}), f({"bold": True, "num_format": "#,##0.##", "top": 1}), f({"font_color": xb.RED})
        start, model, compare = book.add_worksheet("Plan"), book.add_worksheet("Model"), book.add_worksheet("Scenarios")
        n, rows = len(p.decisions), list(p.limits)
        plan, top = np.zeros(n) if s.plan is None else s.plan.to_numpy(), 6 + n

        start.write(0, 0, title, h1)
        start.set_column(0, 0, 34)
        start.set_column(1, 6, 16)
        start.set_column(8, 8, 90)
        start.write(1, 0, NOTE, f({"italic": True, "font_color": "#595959"}))
        start.write_row(3, 0, ["Decision", "Plan (can be changed)", "Worth per unit", p.measure], head)
        for i, d in enumerate(p.decisions):
            r = 4 + i
            start.write_string(r, 0, d.name)
            start.write_number(r, 1, float(plan[i]), own)
            start.write_number(r, 2, d.worth, num)
            start.write_formula(r, 3, f"=B{r + 1}*C{r + 1}", num, float(plan[i] * d.worth))
        start.write(4 + n, 0, p.measure, bold)
        start.write_formula(4 + n, 3, f"=SUM(D5:D{4 + n})", bold, float(plan @ [d.worth for d in p.decisions]))
        start.write_row(top, 0, ["Limit", "Rule", "Amount", "Used", "Left", "Worth of one more", "Holds?"], head)
        used = op._matrix(p) @ plan if rows else []
        for i, x in enumerate(rows):
            r = top + 1 + i
            start.write_string(r, 0, x.name)
            start.write_string(r, 1, x.sense)
            start.write_number(r, 2, x.amount, own)
            a, b = cell(3 + i, 1, True, True), cell(3 + i, n, True, True)
            start.write_array_formula(r, 3, r, 3, f"=SUM(TRANSPOSE(B$5:B${4 + n})*Model!{a}:{b})", num, float(used[i]))
            least = x.sense == op.AT_LEAST
            start.write_formula(r, 4, f"=D{r + 1}-C{r + 1}" if least else f"=C{r + 1}-D{r + 1}", num, float(used[i] - x.amount if least else x.amount - used[i]))
            worth = s.limits["Worth of one more"].iloc[i] if s.solved else np.nan
            start.write(r, 5, "" if pd.isna(worth) else float(worth), num)
            ok = abs(used[i] - x.amount) < 1e-6 if x.sense == op.EXACTLY else (used[i] >= x.amount - 1e-6 if least else used[i] <= x.amount + 1e-6)
            test = f"ABS(E{r + 1})<0.000001" if x.sense == op.EXACTLY else f"E{r + 1}>=-0.000001"
            start.write_formula(r, 6, f'=IF({test},"Yes","No")', None, "Yes" if ok else "No")
        if rows:
            start.conditional_format(top + 1, 6, top + len(rows), 6, {"type": "cell", "criteria": "==", "value": '"No"', "format": red})
        start.write(3, 8, "In words", h2)
        for i, t in enumerate([*op.words(s), "Change a yellow cell, and the total and the limits follow. “Worth of one more” is a value from the solver and does not follow."]):
            start.write_string(4 + i, 8, t, wrap)
        if s.solved and n <= 40:
            chart = book.add_chart({"type": "bar"})
            chart.add_series({"name": "Plan", "categories": ["Plan", 4, 0, 3 + n, 0], "values": ["Plan", 4, 1, 3 + n, 1], "fill": {"color": xb.TEAL}, "gap": 45})
            chart.set_title({"name": "The plan", "name_font": {"size": 13}})
            chart.set_legend({"none": True})
            chart.set_y_axis({"reverse": True})
            start.insert_chart(top + len(rows) + 3, 0, chart, {"description": "The amount of each decision in the plan"})

        model.write(0, 0, "How much one unit of each decision uses of each limit", h2)
        model.write_row(2, 0, ["Limit", *[d.name for d in p.decisions]], head)
        for i, x in enumerate(rows):
            model.write_string(3 + i, 0, x.name)
            for j, d in enumerate(p.decisions):
                model.write_number(3 + i, 1 + j, float(x.terms.get(d.name, 0.0)), own)
        model.set_column(0, 0, 34)
        model.write_row(5 + len(rows), 0, ["Decision", "Lowest", "Highest", "Kind"], head)
        for i, d in enumerate(p.decisions):
            low, high = op._bounds(d)
            model.write_row(6 + len(rows) + i, 0, [d.name, low, "no limit" if high == np.inf else high, d.kind])

        clean = table.copy()
        for c in clean.columns:
            clean[c] = clean[c].astype(object).where(clean[c].notna(), None)
        compare.add_table(0, 0, max(1, len(clean)), len(clean.columns) - 1, {"name": "tblScenarios", "columns": [{"header": c, "format": None if c in ("Scenario", "Result", "Bottlenecks") else num} for c in xb.column_names(clean.columns).values()], "data": clean.values.tolist(), "style": "Table Style Light 9"})
        compare.set_column(0, len(clean.columns) - 1, 18)
    return out.getvalue()


def _tables(found: dict) -> dict:
    """The plan and the limits for each scenario, one row per decision or limit."""
    plan, limits, totals = [], [], []
    for name, s in found.items():
        worth = {d.name: d.worth for d in s.problem.decisions}
        totals.append({"Scenario": name, "Order": len(totals) + 1, "Possible": "Yes" if s.solved else "No"})
        if s.solved:
            plan += [{"Scenario": name, "Decision": k, "Amount": float(v), "Result": float(v * worth[k])} for k, v in s.plan.items()]
            limits += [{"Scenario": name, "Limit": r["Limit"], "Rule": r["Rule"], "Available": r["Available"], "Used": r["Used"], "Left": r["Left"], "Worth of one more": r["Worth of one more"], "Bottleneck": "Yes" if r["Bottleneck"] else "No"} for r in op.open_limits(s).to_dict("records")]
    first = next(iter(found.values())).problem
    return {pb.FACT: pd.DataFrame(plan, columns=["Scenario", "Decision", "Amount", "Result"]), "Limits": pd.DataFrame(limits, columns=["Scenario", "Limit", "Rule", "Available", "Used", "Left", "Worth of one more", "Bottleneck"]),
            "Scenario": pd.DataFrame(totals), "Decision": pd.DataFrame({"Decision": [d.name for d in first.decisions], "Kind": [d.kind for d in first.decisions]})}


def clash(found: dict) -> str | None:
    """Why Power BI cannot take the names, or None when it can."""
    t = _tables(found)
    if any(pb._same_in_power_bi(t[k][k]) for k in ("Scenario", "Decision")):
        return "Two scenarios or decisions have names that only differ in capital letters or spaces. Power BI sees them as the same, so rename one."
    return None


def power_bi(found: dict, title: str, folder: str = "") -> bytes:
    """A Power BI project with the allocation, the bottlenecks and the scenarios."""
    p = next(iter(found.values())).problem
    tables = _tables(found)
    if text := clash(found):
        raise ValueError(text)
    m = pb.Model(tables, [("Scenario", "Scenario", "Scenario"), ("Decision", "Decision", "Decision")], xb.Plan(), more=[("Limits", "Scenario", "Scenario", "Scenario")], main=p.measure)
    base = "CALCULATE ( [Total result], 'Scenario'[Order] = 1, REMOVEFILTERS ( 'Scenario'[Scenario] ) )"
    m.measures = [pb.Measure("Total result", "SUM ( 'Fact'[Result] )", "#,0.00", "Plan", f"{p.measure}. Choose one scenario at a time"), pb.Measure("Amount in the plan", "SUM ( 'Fact'[Amount] )", "#,0.00", "Plan"),
                  pb.Measure("Change from as it is", f"VAR Now = [Total result]\nVAR Before = {base}\nRETURN\n    IF ( NOT ISBLANK ( Now ), Now - Before )", "+#,0.00;-#,0.00;0.00", "Scenarios", "The scenario minus the model as it is"),
                  pb.Measure("Share used", "VAR Used = SUM ( 'Limits'[Used] )\nVAR Available = SUM ( 'Limits'[Available] )\nRETURN\n    DIVIDE ( Used, Available )", "0.0%", "Limits", "Only for one limit at a time, since the units differ"),
                  pb.Measure("Worth of one more unit", "SUM ( 'Limits'[Worth of one more] )", "+#,0.00;-#,0.00;0.00", "Limits", "What one more unit of the limit changes the total by"), pb.Measure("Number of bottlenecks", "COUNTROWS ( FILTER ( 'Limits', 'Limits'[Bottleneck] = \"Yes\" ) )", "0", "Limits")]
    shown = [("Best use of the resources", "Clustered bar chart", "Y-axis: 'Decision'[Decision]. X-axis: [Amount in the plan]. Slicer: 'Scenario'[Scenario]"), ("Bottlenecks", "Table", "'Limits'[Limit], 'Limits'[Available], 'Limits'[Used], [Share used], [Worth of one more unit]. Filter: 'Limits'[Bottleneck] = Yes"),
             ("Economic effect", "Clustered bar chart, sorted by value", "Y-axis: 'Scenario'[Scenario]. X-axis: [Total result], with [Change from as it is] as tooltip")]
    return pb.package(m, title, folder, shown, [NOTE])
