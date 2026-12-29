"""PART V tab: budget against actuals, year-end forecast and time charts."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.glossary import tip
from src import forecasting as fc
from src import infer
from src import viz_style as ft
from src import viz_time as vt
from src.registry import Registry, sha256_file
from src.ui import facts

MAX_UNITS = 16


def _columns(df: pd.DataFrame):
    dates, nums = infer.date_columns(df), facts.measures(df)
    if len(nums) < 2 or not dates:
        return None
    found = facts.budget_columns(df)
    if found is None:
        st.info("Fant ingen to tallkolonner som følger hverandre slik budsjett og regnskap gjør. Velg kolonnene selv.")
    elif not found["sure"]:
        st.info("Budsjett og regnskap er gjettet ut fra tallene. Kontroller valget.")
    found = found or {"date": dates[0], "budget": nums[0], "actual": nums[1], "units": [], "cumulative": False, "through": None}
    pick = lambda box, label, options, value, key: box.selectbox(label, options, index=options.index(value), key=key,
                                                                help=tip(key))
    a, b, c = st.columns(3)
    date = pick(a, "Datokolonne", dates, found["date"], "bud_date")
    budget = pick(b, "Budsjett", nums, found["budget"], "bud_budget")
    actual = pick(c, "Regnskap", nums, found["actual"], "bud_actual")
    used = (date, budget, actual)
    lines = [c for c in found["units"] if c not in used]
    texts = lines + [c for c in df.columns if c not in (*used, *lines) and df[c].dtype == object and 2 <= df[c].nunique() <= 50]
    unit = st.selectbox("Enhet", texts, key="bud_unit", help=tip("bud_unit")) if texts else None
    cumulative = st.checkbox("Beløpene er akkumulert hittil i år", value=found["cumulative"], key="bud_cumulative",
                             help="Forslaget bygger på om tallene vokser fra null gjennom året. "
                                  "Akkumulerte tall gjøres om til beløp per måned.")
    through = infer.unreported(df, date).get(actual) if actual != found["actual"] else found["through"]
    if through is not None:
        use = st.checkbox(f"Regnskapet er ført til og med {through:%d.%m.%Y}", value=True, key="bud_through",
                          help="Etter denne datoen er regnskapet 0 i alle rader. Slå av hvis nullene er reelle.")
        through = through if use else infer.parse_dates(df[date]).max()
    # The forecast is made per line and shown per unit
    return (date, budget, actual, unit, [c for c in lines if c != unit], cumulative, through) if unit else None


def render(df: pd.DataFrame, path: str):
    st.subheader("Budsjett, regnskap og årsprognose", help=tip("Avvik"))
    st.caption("Avvik = regnskap − budsjett. Merforbruk er positivt og rødt.")
    chosen = _columns(df)
    if chosen is None:
        st.info("Datasettet trenger to tallkolonner (budsjett og regnskap), en dato og en enhet å gruppere på.")
        return
    date, budget, actual, unit, rest, cumulative, through = chosen
    try:
        units = [unit, *rest]
        monthly = fc.monthly_budget_actual(df, date, budget, actual, units, cumulative, through)
    except ValueError as e:
        st.warning(f"Kan ikke beregne månedstall: {e}")
        return

    by_unit = monthly.groupby([unit, "period"])[["budget", "actual"]].sum(min_count=1)
    known = monthly.groupby("period").actual.apply(lambda s: s.notna().any())
    known = known[known].index
    b, a = (by_unit[c].unstack("period") for c in ("budget", "actual"))
    order = b.sum(axis=1).nlargest(MAX_UNITS).index
    bt, at = b.sum(), a[known].sum().reindex(b.columns)
    bk, ak = b[known], a[known].fillna(0.0)
    var_total = float(ak.sum().sum() - bk.sum().sum())
    word = "merforbruk" if var_total > 0 else "mindreforbruk"
    period = f"{vt.MONTHS[known[0].month - 1]}–{vt.MONTHS[known[-1].month - 1]} {known[-1].year}"

    forecast = None
    if len(known) < len(b.columns):
        label = {None: "Velg automatisk (lavest feil i test)", **fc.METHODS}
        method = st.selectbox("Prognosemetode", list(label), format_func=label.get, key="bud_method", help=tip("bud_method"))
        forecast = fc.forecast_year(monthly, units, method)

    m = st.columns(4)
    m[0].metric("Regnskap hittil", vt.compact(ak.sum().sum()), help=tip("Regnskap hittil"))
    m[1].metric("Avvik hittil", vt.signed(var_total), help=tip("Avvik"))
    if forecast:
        t = forecast["total"]
        m[2].metric("Årsprognose", vt.compact(t.forecast_year), help=tip("Årsprognose"))
        m[3].metric("Ventet avvik ved årsslutt", vt.signed(t.variance_year), help=tip("Ventet avvik ved årsslutt"))

    charts = {}
    if forecast:
        t = forecast["total"]
        charts["Årsprognose med usikkerhet"] = lambda: vt.forecast_fan(
            forecast["path"], f"Prognosen gir {vt.signed(t.variance_year)} mot budsjett ved årsslutt",
            f"Akkumulert · {fc.METHODS[forecast['method']].lower()} · felt = veiledende 50 % og 80 % intervall"
            if pd.notna(t.margin) else "Akkumulert · for få måneder til å anslå usikkerhet")
    charts["Akkumulert mot budsjett"] = lambda: vt.cumulative_vs_budget(
        b.columns, bt.cumsum(), at.cumsum(), f"{vt.compact(abs(var_total))} i {word} hittil", f"Akkumulert, {period}")
    def band():
        fig = ft.surplus_deficit_lines(
            range(len(known)), at[known], bt[known], "Regnskap", "Budsjett",
            f"{int((at[known] > bt[known]).sum())} av {len(known)} måneder over budsjett",
            f"Beløp per måned, {period} · rødt = merforbruk, grønt = mindreforbruk", positive_is_good=False)
        vt._months(fig.axes[0], known)
        vt._money(fig.axes[0])
        return fig

    if len(known) > 1:
        charts["Når gikk vi over budsjett?"] = band
    charts["Regnskap mot budsjett per måned"] = lambda: vt.bar_in_bar(
        b.columns, bt, at, f"Regnskap mot budsjett, {period}", "Grå = budsjett · blå = regnskap · rød = over budsjett")
    charts["Avvik per måned"] = lambda: vt.variance_columns(
        known, at[known] - bt[known], f"Størst avvik i {vt.MONTHS[(at[known] - bt[known]).abs().idxmax().month - 1]}",
        "Regnskap − budsjett per måned · rødt = merforbruk")
    var_unit = (ak - bk).sum(axis=1)
    charts["Avvik per enhet"] = lambda: vt.connected_dots(
        bk.sum(axis=1)[order], ak.sum(axis=1)[order], f"{unit} {var_unit.idxmax()} har størst merforbruk"
        if var_unit.max() > 0 else "Ingen enheter har merforbruk", f"Grå = budsjett · farget = regnskap, {period}")
    if len(known) > 1:
        half = len(known) // 2
        charts["Hvem endret seg mest?"] = lambda: vt.slope_graph(
            ak[known[:half]].mean(axis=1)[order], ak[known[-half:]].mean(axis=1)[order],
            f"Første {half} mnd.", f"Siste {half} mnd.", "Største endringer i forbruk",
            "Snitt per måned · rødt = økning, grønt = nedgang")
        charts["Rangering etter merforbruk"] = lambda: vt.bump_chart(
            (ak - bk).cumsum(axis=1).loc[order], f"{unit} med størst akkumulert merforbruk", "1 = høyest avvik hittil i år")
        charts["Oversikt per enhet"] = lambda: vt.sparkline_table(
            ak.loc[order], bk.loc[order], f"Utvikling per {unit.lower()}", f"{period} · sortert etter avvik")
        charts["Samme graf per enhet"] = lambda: vt.small_multiples(
            ak.loc[order], bk.loc[order], f"Regnskap mot budsjett per {unit.lower()}", "Stiplet = budsjett · felles skala")

    days = infer.parse_dates(df[date])
    if not cumulative and days.nunique() > 40:      # calendar and weekday pattern need daily data
        daily = (df[actual] - df[budget]).groupby(days).sum()
        charts["Kalender: avvik per dag"] = lambda: vt.calendar_heatmap(
            daily, f"Høyest merforbruk {daily.idxmax():%d.%m.%Y}", "Regnskap − budsjett per dag · rødt = merforbruk, blått = mindreforbruk")
        spend = df[actual].groupby(days).sum()
        charts["Ukedagsmønster"] = lambda: vt.cycle_plot(
            spend, "Regnskap per ukedag", "Linje = utvikling over tid · svart strek = snitt for dagen")

    choice = st.selectbox("Diagram", list(charts), key="bud_chart", help=tip("bud"))
    st.pyplot(charts[choice]())
    if len(b) > MAX_UNITS:
        st.caption(f"Diagrammer per enhet viser de {MAX_UNITS} største av {len(b)}.")

    if not forecast:
        st.info("Årsprognose krever måneder med budsjett der regnskapet ikke er klart ennå.")
        return
    left, right = st.columns([3, 2])
    left.write("#### Prognose per enhet")
    names = {"budget_year": "Årsbudsjett", "actual_ytd": "Regnskap hittil", "forecast_year": "Prognose",
             "variance_year": "Ventet avvik"}
    s = forecast["summary"].assign(unit=lambda d: d.unit.str.split(" · ").str[0]).groupby("unit")[list(names)].sum()
    left.dataframe(s.sort_values("variance_year", ascending=False).rename(columns=names).style.format("{:,.0f}"),
                   width="stretch")
    right.write("#### Test av metodene")
    right.dataframe(forecast["backtest"][["description", "error_pct", "origins"]].rename(columns={
        "description": "Metode", "error_pct": "Feil i %", "origins": "Antall tester"}).style.format({"Feil i %": "{:.2f}"}),
        width="stretch", hide_index=True)
    right.caption("Metodene er prøvd på tidligere måneder i år. Få måneder gir usikkert svar, og sesong er ikke med.")
    if st.button("Lagre prognosen i loggen", key="btn_save_forecast"):
        reg = Registry()
        with reg.run("forecast", input_name=Path(path).name, input_hash=sha256_file(path)) as run:
            reg.save_forecast(run["run_id"], forecast["rows"])
            run.update(row_count=len(df), message=forecast["method"])
        st.success(f"Lagret som kjøring {run['run_id']}.")
