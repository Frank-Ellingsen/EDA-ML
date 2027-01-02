"""The three-statement model as an Excel workbook with live formulas: change a yellow cell, and the statements follow."""
from __future__ import annotations

import io
import re

import pandas as pd

from src import excel_book as xb
from src import finmodel as fm

WORK = (      # the lines the statements are built from: key, label, how, formula, opening value
    ("month", "Month number", "One more than the month before", "={month-}+1", 0),
    ("end", "End of the month", "Counted from the first month", "=EOMONTH({start@},{month}-1)", None),
    ("days", "Days in the month", "", "=DAY({end})", None),
    ("year", "Model year", "12 months each", "=INT(({month}-1)/12)+1", None),
    ("first", "First month of the year", "1 is yes", "=IF(MOD({month}-1,12)=0,1,0)", None),
    ("last", "Last month of the year", "1 is yes", "=IF(MOD({month},12)=0,1,0)", None),
    ("price", "Price", "The price of the year", "=INDEX({price@},{year})", None),
    ("volume", "Volume", "The volume of the year × the share of the month", "=INDEX({volume@},{year})*INDEX({season@},MONTH({end}))", None),
    ("factor", "Cost growth since the start", "Grows in the first month of a year", "={factor-}*IF({first}=1,1+INDEX({inflation@},{year}),1)", 1),
    ("unit", "Cost per unit", "With cost growth, if chosen", '={unit_cost@}*IF({rises@}="Yes",{factor},1)', None),
    ("capex", "Investments", "First month of the year", "={first}*INDEX({capex@},{year})", None),
    ("equity_in", "Money from owners", "First month of the year", "={first}*INDEX({equity@},{year})", None),
    ("loan_in", "New loans", "First month of the year", "={first}*INDEX({loan@},{year})", None),
    ("loan_out", "Repaid on loans", "Last month of the year", "={last}*INDEX({repaid@},{year})", None),
    ("dividends_out", "Dividends", "Last month of the year", "={last}*INDEX({dividends@},{year})", None),
    ("dep_new", "Depreciation of new equipment", "Investments of the last months, as many as it lasts ÷ that number", '=SUMIFS({capex:},{month:},">"&{month}-{life@},{month:},"<="&{month})/{life@}', None),
    ("dep_old", "Depreciation of equipment from before", "", "=IF({month}<={open_life@},{open_assets@}/{open_life@},0)", None),
    ("ebt_ytd", "Profit before tax so far this year", "", "=IF({first}=1,0,{ebt_ytd-})+{ebt}", 0),
    ("losses", "Losses from earlier years", "Lowers the tax until it is used up", "=IF({first}=1,MAX({losses-}-{ebt_ytd-},0),{losses-})", 0),
    ("tax_ytd", "Tax so far this year", "", "={tax@}*MAX({ebt_ytd}-{losses},0)", 0),
)
FIELDS = {"price": "Price per unit", "volume": "Units sold in the year", "inflation": "Cost growth", "capex": "Investments", "equity": "Money from owners", "loan": "New loans", "repaid": "Repaid on loans", "dividends": "Dividends"}
NUMBERS = (("unit_cost", "Cost per unit in the first year", "num"), ("receivable_days", "Days until customers pay", "num"), ("inventory_days", "Days in stock", "num"), ("payable_days", "Days until you pay suppliers", "num"), ("life", "Years equipment lasts", "num"),
           ("interest", "Interest per year", "pct"), ("tax", "Tax rate", "pct"), ("open_cash", "Cash at the start", "num"), ("open_receivables", "Owed by customers at the start", "num"), ("open_inventory", "Stock at the start", "num"), ("open_assets", "Equipment at the start", "num"),
           ("open_life", "Years that equipment has left", "num"), ("open_payables", "Owed to suppliers at the start", "num"), ("open_loan", "Loans at the start", "num"))
RISES = "Cost per unit follows the cost growth"
FIRST = 3          # the column of the first month. The one before holds the opening balances


def excel(x: fm.Inputs, title: str) -> bytes:
    import xlsxwriter
    from xlsxwriter.utility import xl_col_to_name as col
    t, out = fm.run(x), io.BytesIO()
    a, opening, n = fm.annual(t), t.attrs["opening"], len(t)
    t["days"], t["last"] = t.end.dt.day, (t.month % 12 == 0).astype(int)
    with xlsxwriter.Workbook(out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "default_date_format": "mmm yyyy"}) as book:
        f = book.add_format
        h1, h2, head, note = f({"bold": True, "font_size": 18, "font_color": xb.NAVY}), f({"bold": True, "font_size": 12, "font_color": xb.TEAL}), f({"bold": True, "bottom": 1, "align": "right"}), f({"font_color": "#595959", "font_size": 9})
        money, bold = "#,##0;[Red]-#,##0;–", {"bold": True, "top": 1}
        form = {"num": f({"num_format": money}), "total": f({"num_format": money, **bold}), "fine": f({"num_format": "#,##0.00##"}), "date": f({"num_format": "mmm yy", "bold": True, "bottom": 1}), "label": f({"bold": True}), "pct": f({"num_format": "0.0%"}),
                "in_num": f({"num_format": "#,##0.##", "bg_color": "#FFF2CC", "font_color": "#1F3FBF"}), "in_pct": f({"num_format": "0.0%", "bg_color": "#FFF2CC", "font_color": "#1F3FBF"}), "in_text": f({"bg_color": "#FFF2CC", "font_color": "#1F3FBF"}), "in_date": f({"num_format": "yyyy-mm-dd", "bg_color": "#FFF2CC", "font_color": "#1F3FBF"})}
        read, inp, model, years, test = (book.add_worksheet(s) for s in ("Read me", "Inputs", "Model", "Years", "Checks"))

        # ---- Inputs
        fixed: dict = {}                    # name -> cell or range on the sheet
        inp.write(0, 0, "Inputs", h1)
        inp.write(1, 0, "Yellow cells can be changed. Everything else in the workbook is formulas.", note)
        inp.set_column(0, 0, 36)
        inp.set_column(1, 13, 12)
        r = 3
        inp.write(r, 0, "First month", form["label"])
        inp.write_datetime(r, 1, pd.Timestamp(t.begin.iloc[0]).to_pydatetime(), form["in_date"])
        fixed["start"] = f"Inputs!$B${r + 1}"
        r += 2
        inp.write(r, 0, "Per year", h2)
        inp.write_row(r, 1, [f"Year {i + 1}" for i in range(x.years)], head)
        for key, label in FIELDS.items():
            r += 1
            inp.write(r, 0, label)
            inp.write_row(r, 1, x.yearly(key).tolist(), form["in_pct" if key == "inflation" else "in_num"])
            fixed[key] = f"Inputs!$B${r + 1}:${col(x.years)}${r + 1}"
        r += 2
        inp.write(r, 0, "Share of the year's volume", h2)
        inp.write_row(r, 1, fm.MONTHS, head)
        inp.write(r, 13, "Sum", head)
        r += 1
        inp.write(r, 0, "Share of the year")
        inp.write_row(r, 1, list(x.season), form["in_pct"])
        inp.write_formula(r, 13, f"=SUM(B{r + 1}:M{r + 1})", form["pct"], 1.0)
        fixed["season"], season = f"Inputs!$B${r + 1}:$M${r + 1}", f"Inputs!$N${r + 1}"
        r += 2
        inp.write(r, 0, "Fixed costs per year, at the start", h2)
        top = r + 1
        for name, amount in x.fixed or (("None", 0.0),):
            r += 1
            inp.write_string(r, 0, name, form["in_text"])
            inp.write_number(r, 1, float(amount), form["in_num"])
        r += 1
        inp.write(r, 0, "Sum", form["label"])
        inp.write_formula(r, 1, f"=SUM(B{top + 1}:B{r})", form["total"], float(sum(v for _, v in x.fixed)))
        fixed["fixed"] = f"Inputs!$B${r + 1}"
        r += 2
        inp.write(r, 0, "Other numbers", h2)
        for key, label, kind in NUMBERS:
            r += 1
            inp.write(r, 0, label)
            inp.write_number(r, 1, float(getattr(x, key)), form[f"in_{kind}"])
            fixed[key] = f"Inputs!$B${r + 1}"
            if key in ("life", "open_life"):
                inp.write_formula(r, 2, f"=MAX(1,ROUND(B{r + 1}*12,0))", form["num"], fm.months(getattr(x, key)))
                inp.write(r, 3, "months", note)
                fixed[key] = f"Inputs!$C${r + 1}"
        r += 1
        inp.write(r, 0, RISES)
        inp.write(r, 1, "Yes" if x.unit_cost_rises else "No", form["in_text"])
        inp.data_validation(r, 1, r, 1, {"validate": "list", "source": ["Yes", "No"]})
        fixed["rises"] = f"Inputs!$B${r + 1}"
        r += 1
        inp.write(r, 0, "A check may be off by")
        inp.write_number(r, 1, fm.TOLERANCE, form["in_num"])
        fixed["tolerance"] = f"Inputs!$B${r + 1}"
        inp.freeze_panes(3, 1)

        # ---- Model
        rows, r = {}, 4
        for key, *_ in WORK:
            rows[key], r = r, r + 1
        for lines in fm.STATEMENTS.values():
            r += 2
            for line in lines:
                rows[line.key], r = r, r + 1
        end = col(FIRST + n - 1)

        def text(template: str, c: int) -> str:
            def put(m):
                name, kind = m[1], m[2]
                if kind == "@":
                    return fixed[name]
                if kind == ":":
                    return f"${col(FIRST)}${rows[name] + 1}:${end}${rows[name] + 1}"
                return f"{col(c - 1 if kind == '-' else c)}{rows[name] + 1}"
            return re.sub(r"\{(\w+)([@:-]?)\}", put, template)

        def age(flow: str, days: str, c: int) -> str:
            """What is not settled: the flow of the last days, counted back through the months."""
            first, here = col(FIRST), col(c)
            span = lambda k: f"${first}{rows[k] + 1}:{here}{rows[k] + 1}"
            left = f"({fixed[days]}-({here}{rows['end'] + 1}-{span('end')}))"
            return f"={'-' if flow == 'cogs' else ''}SUM({span(flow)}*IF({left}<=0,0,IF({left}>={span('days')},1,{left}/{span('days')})))"

        model.write(0, 0, "Model, month by month", h1)
        model.write(1, 0, "Every row has the same formula in all the months. The column before the first month holds what there was at the start.", note)
        model.set_column(0, 0, 36)
        model.set_column(1, 1, 52, note)
        model.set_column(2, FIRST + n, 11)
        model.write_row(2, 0, ["", "How", "At the start"], head)
        for c in range(n):
            model.write_formula(2, FIRST + c, text("={end}", FIRST + c), form["date"], (t.end.iloc[c] - pd.Timestamp("1899-12-30")).days)
        model.write(3, 0, "Building blocks", h2)
        for key, label, how, template, start in WORK:
            r = rows[key]
            model.write_row(r, 0, [label, how])
            if start is not None:
                model.write_number(r, FIRST - 1, start, form["num"])
            style = form["date"] if key == "end" else form["fine"] if key in ("price", "factor", "unit") else form["num"]
            values = (t.end - pd.Timestamp("1899-12-30")).dt.days if key == "end" else t[key]
            for c, v in enumerate(values):
                model.write_formula(r, FIRST + c, text(template, FIRST + c), style, float(v))
        for name, lines in fm.STATEMENTS.items():
            model.write(rows[lines[0].key] - 1, 0, name, h2)
            for line in lines:
                r, style = rows[line.key], form["total" if line.total else "num"]
                model.write_row(r, 0, [line.label, line.how], form["label"] if line.total else None)
                if line.key in opening:
                    if line.key == "paid_in":
                        formula = "=" + "+".join(fixed[k] for k in ("open_cash", "open_receivables", "open_inventory", "open_assets")) + f"-{fixed['open_payables']}-{fixed['open_loan']}"
                    elif line.key in ("total_assets", "total_funding"):
                        formula = text(line.excel, FIRST - 1)
                    else:
                        formula = "=0" if line.key == "retained" else f"={fixed['open_loan' if line.key == 'loan_end' else 'open_' + line.key]}"
                    model.write_formula(r, FIRST - 1, formula, style, opening[line.key])
                for c, v in enumerate(t[line.key]):
                    if line.excel.startswith("AGE:"):
                        model.write_array_formula(r, FIRST + c, r, FIRST + c, "{" + age(*line.excel.split(":")[1:], FIRST + c) + "}", style, float(v))
                    else:
                        model.write_formula(r, FIRST + c, text(line.excel, FIRST + c), style, float(v))
        model.freeze_panes(3, FIRST)

        # ---- Years
        whole = lambda k: f"Model!${col(FIRST)}${rows[k] + 1}:${end}${rows[k] + 1}"
        years.write(0, 0, "Year by year", h1)
        years.set_column(0, 0, 36)
        years.set_column(1, x.years, 14)
        years.write(2, 0, "Model year", form["label"])
        years.write_row(2, 1, list(range(1, x.years + 1)), head)
        years.write(3, 0, "Ends", form["label"])
        for i in range(x.years):
            years.write_formula(3, 1 + i, f"=EOMONTH({fixed['start']},12*{col(1 + i)}$3-1)", form["date"], (t.end.iloc[12 * i + 11] - pd.Timestamp("1899-12-30")).days)
        r, at = 4, {}
        for name, lines in fm.STATEMENTS.items():
            years.write(r + 1, 0, name, h2)
            r += 2
            for line in lines:
                at[line.key] = r
                years.write(r, 0, line.label, form["label"] if line.total else None)
                for i in range(x.years):
                    c = f"{col(1 + i)}$3"
                    formula = f"=SUMIFS({whole(line.key)},{whole('month')},12*{c})" if line.balance else f"=SUMIFS({whole(line.key)},{whole('year')},{c})"
                    years.write_formula(r, 1 + i, formula, form["total" if line.total else "num"], float(a[line.key].iloc[i]))
                r += 1
        years.write(r + 1, 0, "Lowest cash in the year", form["label"])
        for i in range(x.years):
            years.write_formula(r + 1, 1 + i, f"=_xlfn.MINIFS({whole('cash')},{whole('year')},{col(1 + i)}$3)", form["num"], float(a.lowest_cash.iloc[i]))
        years.freeze_panes(4, 1)
        chart = book.add_chart({"type": "column"})
        for key, color in (("net", xb.TEAL), ("cash", xb.NAVY)):
            chart.add_series({"name": ["Years", at[key], 0], "categories": ["Years", 2, 1, 2, x.years], "values": ["Years", at[key], 1, at[key], x.years], "fill": {"color": color}, "gap": 80})
        chart.set_title({"name": "Profit after tax and cash", "name_font": {"size": 13}})
        chart.set_legend({"position": "bottom"})
        chart.set_y_axis({"num_format": "#,##0", "major_gridlines": {"visible": True, "line": {"color": "#E6E6E6"}}})
        years.insert_chart(3, x.years + 2, chart, {"description": "Profit after tax and cash at the end of each year"})

        # ---- Checks
        test.write(0, 0, "Checks", h1)
        test.set_column(0, 0, 52)
        test.set_column(1, 3, 15)
        test.write_row(2, 0, ["Check", "Kind", "Off by", "OK?"], head)
        tests = [("Assets equal debt and equity every month", True, f"=MAX(INDEX(ABS({whole('total_assets')}-{whole('total_funding')}),0))"), ("The months add up to the years", True, f"=ABS(SUM({whole('net')})-SUM(Years!B{at['net'] + 1}:{col(x.years)}{at['net'] + 1}))"),
                 ("Cash follows the cash flow", True, f"=ABS(Model!{end}{rows['cash'] + 1}-{fixed['open_cash']}-SUM({whole('change')}))"), ("The shares of the months add up to 100%", True, f"=ABS({season}-1)"),
                 ("No more is repaid than is owed", True, f"=MAX(0,-MIN({whole('loan_end')}))"), ("Cash never goes below zero", False, f"=MAX(0,-MIN({whole('cash')}))")]
        for i, (name, must, formula) in enumerate(tests):
            r = 3 + i
            off = float(max(0.0, -t.cash.min())) if not must else 0.0
            test.write_row(r, 0, [name, "Must hold" if must else "Worth knowing"])
            test.write_formula(r, 2, formula, form["fine"], off)
            test.write_formula(r, 3, f'=IF(C{r + 1}<{fixed["tolerance"]},"Yes","No")', None, "Yes" if off < 0.01 else "No")
        r = 3 + len(tests)
        good = bool(fm.checks(x, t).query("Kind == 'Must hold'").OK.all())
        test.write(r + 1, 0, "All that must hold", form["label"])
        test.write_formula(r + 1, 3, f'=IF(COUNTIFS(B4:B{r},"Must hold",D4:D{r},"No")=0,"Yes","No")', form["label"], "Yes" if good else "No")
        red = f({"font_color": xb.RED, "bold": True})
        test.conditional_format(3, 3, r + 1, 3, {"type": "cell", "criteria": "==", "value": '"No"', "format": red})

        # ---- Read me
        read.set_column(0, 0, 110, f({"text_wrap": True, "valign": "top"}))
        read.write(0, 0, title, h1)
        read.write_formula(1, 0, f'="All checks that must hold: "&Checks!D{r + 2}', form["label"], "All checks that must hold: " + ("Yes" if good else "No"))
        about = ["Inputs: what you believe. Model: every month. Years: the same added up. Checks: whether it hangs together.", "Costs and payments are negative in the statements.",
                 "Investments, new loans and money from owners come in the first month of a year. Repayments and dividends come in the last one.", "Tax is paid as the result is earned. Losses are used against later profit. Interest is on the loan at the start of the month, so there is no circular formula.",
                 "What customers owe is the sales of the last days, counted back through the months. 45 days is this month and half the one before.", "The model is what follows from the inputs. It is not a forecast of what will happen, and a person decides."]
        for i, line in enumerate([*about, "", "When this file was made:", *(re.sub(r"\*\*", "", w) for _, w in fm.words(x, t))]):
            read.write_string(3 + i, 0, line)
    return out.getvalue()
