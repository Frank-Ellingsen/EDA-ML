"""PART V tabs: SARIMAX forecasts on a dated, aggregated series."""
import pandas as pd
import streamlit as st

from src import viz_time as vt
from src.time_series import FREQUENCIES, build_dated_series, fit_sarimax


def _date_options(df: pd.DataFrame) -> list:
    """Date columns first, then text columns where most values are dates."""
    dates = df.select_dtypes("datetime").columns.tolist()
    for c in df.select_dtypes("object").columns:
        sample = df[c].dropna().head(50)
        if len(sample) and pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9:
            dates.append(c)
    return dates


def render(df: pd.DataFrame, num_cols: list, with_exog: bool):
    k = "m" if with_exog else "u"
    if with_exog:
        st.subheader("3. Multivariat prognose (SARIMAX med eksogene faktorer)")
    else:
        st.subheader("2. Univariat prognose (ARIMA / SARIMA)")
    st.caption("Radene samles per periode i datorekkefølge før modellen trenes.")
    dates = _date_options(df)
    if not dates or not num_cols:
        st.info("Prognose krever en datokolonne og minst én tallkolonne.")
        return

    a, b, c, d = st.columns(4)
    date_col = a.selectbox("Datokolonne", dates, key=f"ts_{k}_date")
    target = b.selectbox("Mål (y)", num_cols, key=f"ts_{k}_target_select")
    freq = c.selectbox("Frekvens", list(FREQUENCIES), index=2, key=f"ts_{k}_freq")
    how = d.radio("Samle med", ["Sum", "Snitt"], horizontal=True, key=f"ts_{k}_how",
                  help="Sum for beløp og antall. Snitt for priser, rater og saldoer.")
    exog_cols, scenario = [], None
    if with_exog:
        a, b = st.columns(2)
        others = [n for n in num_cols if n != target]
        exog_cols = a.multiselect("Eksogene faktorer (X)", others, default=others[:1], key="ts_m_exog_select")
        scenario = b.radio("Fremtidige verdier for X", ["Siste kjente verdi", "Vekst +2 % per periode", "Historisk snitt"],
                           key="ts_m_exog_scenario")
        if not exog_cols:
            st.warning("Velg minst én eksogen faktor.")
            return
    try:
        data = build_dated_series(df, date_col, [target, *exog_cols], FREQUENCIES[freq], "sum" if how == "Sum" else "mean")
    except ValueError as e:
        st.warning(str(e))
        return
    y = data[target]
    n = int(y.notna().sum())
    st.caption(f"{n} perioder med data fra {data.index[0]:%d.%m.%Y} til {data.index[-1]:%d.%m.%Y}.")
    if len(y) > 2 and (y.iloc[-2:] == 0).all():
        st.warning("De siste periodene er 0. Er de ikke ført ennå, blir prognosen feil. "
                   "Bruk fanen for budsjett og årsprognose til regnskapstall hittil i år.")
    if n < 8:
        st.info("Minst 8 perioder trengs. Velg en høyere frekvens, for eksempel ukentlig.")
        return

    horizon = st.slider("Antall perioder fram", 1, 60, min(12, max(1, n // 4)), key=f"ts_{k}_horizon")
    cols = st.columns(7)
    labels = [("AR (p)", 5, 1), ("Diff (d)", 2, 1), ("MA (q)", 5, 1), ("Sesong P", 3, 0), ("Sesong D", 2, 0),
              ("Sesong Q", 3, 0), ("Sesonglengde s", 52, 0)]
    p, d_, q, P, D, Q, s = (int(col.number_input(label, 0, top, start, key=f"ts_{k}_par{i}"))
                            for i, (col, (label, top, start)) in enumerate(zip(cols, labels)))
    if not st.button("🚀 Tren modell og lag prognose", key=f"btn_run_{k}_sarimax"):
        return
    with st.spinner("Trener modellen..."):
        try:
            exog = future = None
            if with_exog:
                exog = data[exog_cols].ffill().bfill()
                last = exog.iloc[-1]
                rows = {"Siste kjente verdi": lambda i: last, "Vekst +2 % per periode": lambda i: last * 1.02 ** i,
                        "Historisk snitt": lambda i: exog.mean()}[scenario]
                future = pd.DataFrame([rows(i) for i in range(1, horizon + 1)], columns=exog_cols)
            _, table, _, m, effect = fit_sarimax(y, exog, future, p, d_, q, P, D, Q, s, horizon)
        except Exception as e:
            st.error(f"Modellen kunne ikke trenes: {e}")
            return

    c = st.columns(4)
    c[0].metric("Feil på testperioder (MAE)", vt.compact(m["MAE"]) or "–")
    c[1].metric("Feil for enkel prognose", vt.compact(m["Naive MAE"]) or "–",
                help="Gjentar siste verdi, eller verdien én sesong tilbake.")
    c[2].metric("AIC", f"{m['AIC']:.1f}")
    c[3].metric("BIC", f"{m['BIC']:.1f}")
    if m["Holdout periods"]:
        text = f"Målt på de siste {m['Holdout periods']} periodene, som ikke var med i treningen."
        if m["MAE"] >= m["Naive MAE"]:
            st.warning(f"Modellen er ikke bedre enn en enkel prognose. {text}")
        else:
            st.caption(text + (" Faktiske verdier for X er brukt i testen, så feilen kan være noe for lav." if with_exog else ""))
    season = f"({P},{D},{Q},{s})" if s else ""
    st.pyplot(vt.dated_forecast(y, table, f"{target}: {vt.compact(table.forecast.iloc[-1])} i {table.index[-1]:%m.%Y}",
                                f"SARIMAX({p},{d_},{q}){season} · felt = 95 % intervall", target))
    if with_exog:
        st.write("#### Effekt av eksogene faktorer")
        st.dataframe(effect, width="stretch", hide_index=True)
    st.dataframe(table, width="stretch")
    st.download_button("📥 Last ned prognose (CSV)", table.to_csv(index_label="period").encode("utf-8-sig"),
                       f"{target}_prognose.csv", "text/csv", key=f"dl_{k}_forecast_csv")
