"""PART V tabs: SARIMAX, trend + season regression and Prophet forecasts on a dated, aggregated series."""
import pandas as pd
import streamlit as st

from src.glossary import tip
from src import infer
from src import prophet_model as pm
from src import trend_season as tr
from src import viz_time as vt
from src.time_series import (FREQUENCIES, SCENARIOS, backtest, build_dated_series, fit_sarimax, frequency_choices, future_exog,
                             holdout_metrics, mape, recent, sarimax_min_train, sarimax_predictor, season_hint, with_data)
from src.ui import facts

SARIMAX, REGRESSION, PROPHET = MODELS = ["SARIMAX", "Regresjon", "Prophet"]
MODES = {"additive": "Fast beløp (additiv)", "multiplicative": "Vokser med nivået (multiplikativ)"}


def _sarimax_settings(k, y, freq) -> tuple:
    st.write("**SARIMAX**")
    cols = st.columns(7)
    labels = [("AR (p)", 5, 1), ("Diff (d)", 2, 1), ("MA (q)", 5, 1), ("Sesong P", 3, 0), ("Sesong D", 2, 0),
              ("Sesong Q", 3, 0), ("Sesonglengde s", 52, 0)]
    p, d_, q, P, D, Q, s = (int(col.number_input(label, 0, top, start, key=f"ts_{k}_par{i}", help=tip(label)))
                            for i, (col, (label, top, start)) in enumerate(zip(cols, labels)))
    season = season_hint(y, freq)
    if season and s != season:
        st.info(f"Endringene gjentar seg hver {season}. periode, men modellen bruker ikke det. "
                f"Prøv Sesong P = 1, Sesong D = 1, Sesong Q = 1 og Sesonglengde s = {season}.")
    if (P or D or Q) and s * len(y) > 20_000:
        st.warning("SARIMAX med sesong er treg på så mange perioder og kan bruke flere minutter. Tren på færre perioder, "
                   "eller bruk regresjon eller Prophet.")
    return (p, d_, q), (P, D, Q, s)


def _regression_settings(k, v, name) -> dict:
    st.write("**Regresjon med trend og sesong**")
    options = tr.seasons_in(v.index)
    seasons, mode = tr.suggest(v)
    a, b = st.columns([2, 1])
    key = f"{name}_{v.index.freqstr}_{len(v)}"       # another series gets its own suggestion
    seasons = a.multiselect("Sesonger", options, default=seasons, format_func=lambda s: tr.SEASONS[s][0], key=f"ts_{k}_seasons_{key}",
                            disabled=not options, placeholder="Ingen",
                            help="Forslaget bygger på tallene. Bare sesonger som dataene dekker minst to ganger kan velges.")
    positive = bool((v.dropna() > 0).all())
    mode = b.radio("Sesongutslag og trend", list(MODES)[:1 + positive], format_func=MODES.get, index=int(mode == tr.MULTIPLICATIVE),
                   key=f"ts_{k}_regmode_{key}", help="Multiplikativ gir vekst i prosent per periode og krever at alle verdier er over 0.")
    if not options:
        st.caption("Dataene dekker ingen sesong to ganger, så modellen er bare en rett trend.")
    return {"seasons": tuple(s for s in options if s in seasons), "mode": mode}


def _prophet_settings(k, freq) -> dict:
    st.write("**Prophet**")
    a, b, c = st.columns(3)
    flexibility = a.select_slider("Hvor lett trenden kan snu", [0.001, 0.01, 0.05, 0.1, 0.5], 0.05, key=f"ts_{k}_flex",
                                  help="Lav verdi gir en rolig trend. Høy verdi følger brå endringer, men kan overtilpasse.")
    mode = b.radio("Sesongutslag", list(MODES), format_func=MODES.get, key=f"ts_{k}_mode",
                   help="Velg multiplikativ når svingningene blir større etter hvert som nivået øker.")
    country = None
    if freq in ("H", "D"):     # a holiday is a single day, so it cannot be placed in longer periods
        codes = [None, *pm.countries()]
        country = c.selectbox("Helligdager i", codes, format_func=lambda x: x or "Ingen", key=f"ts_{k}_holidays",
                              help="Landkode, for eksempel NO for Norge.")
    return {"flexibility": flexibility, "mode": mode, "country": country}


def _parts(y, exog, future, horizon, prophet):
    try:
        return pm.components(y, exog, future, horizon, **prophet)
    except Exception:       # the forecast is still useful without this chart
        return None


def render(df: pd.DataFrame, num_cols: list, with_exog: bool):
    k = "m" if with_exog else "u"
    if with_exog:
        st.subheader("3. Multivariat prognose (SARIMAX, regresjon eller Prophet med eksogene faktorer)", help=tip("Eksogen faktor"))
    else:
        st.subheader("2. Univariat prognose (ARIMA / SARIMA, regresjon eller Prophet)", help=tip("H: 2. Univariat prognose"))
    st.caption("Radene samles per periode i datorekkefølge før modellen trenes.")
    dates = infer.date_columns(df)
    if not dates or not num_cols:
        st.info("Prognose krever en datokolonne og minst én tallkolonne.")
        return

    a, b, c, d = st.columns(4)
    date_col = a.selectbox("Datokolonne", dates, key=f"ts_{k}_date", help=tip("ts_date"))
    target = b.selectbox("Mål (y)", num_cols, key=f"ts_{k}_target_select", help=tip("ts_target_select_2"))
    freqs, best = frequency_choices(facts.parsed(df[date_col]))
    if st.session_state.get(f"ts_{k}_freq_best") != (date_col, best):       # new dates: start from the suggestion
        st.session_state[f"ts_{k}_freq_best"], st.session_state[f"ts_{k}_freq"] = (date_col, best), best
    freq = c.selectbox("Frekvens", freqs, key=f"ts_{k}_freq", help="Forslaget bygger på avstanden mellom datoene.")
    kind = facts.measure_kind(df, date_col, target)
    how = d.radio("Samle med", ["Sum", "Snitt"], index=int(kind.how == "mean"), horizontal=True, key=f"ts_{k}_how_{target}",
                  help="Sum for beløp og antall. Snitt for priser, rater og saldoer. Forslaget bygger på tallene.")
    if kind.how == "last":
        st.warning(f"'{target}' ser ut til å være akkumulert gjennom året. Summen per periode teller da beløp flere ganger.")
    exog_cols, scenario = [], None
    if with_exog:
        a, b = st.columns(2)
        others = [n for n in num_cols if n != target]
        exog_cols = a.multiselect("Eksogene faktorer (X)", others, default=others[:1], key="ts_m_exog_select",
            help=tip("Eksogen faktor"))
        scenario = b.radio("Fremtidige verdier for X", list(SCENARIOS),
                           key="ts_m_exog_scenario", help=tip("ts_m_exog_scenario"))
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

    horizon = st.slider("Antall perioder fram", 1, 60, min(12, max(1, n // 4)), key=f"ts_{k}_horizon", help=tip("ts_horizon"))
    window = size = len(with_data(y))
    if size > 48:
        window = st.slider("Tren på de siste periodene", 24, size, size, key=f"ts_{k}_window_{target}_{freq}",
                           help="Færre perioder går raskere og passer når eldre data ikke lenger ligner på dagens. "
                                "Backtesting bruker like mange perioder før hver testdato.")
    v = with_data(y).iloc[-window:]
    picked = st.pills("Modeller", MODELS if pm.available() else MODELS[:2], selection_mode="multi", default=[SARIMAX],
                      key=f"ts_{k}_model",
                      help="SARIMAX bruker sammenhengen mellom periodene. Regresjon legger en rett trend og et fast utslag for "
                           "hver time, ukedag eller måned. Prophet lar trenden snu og kan ta med helligdager. "
                           "Velg flere og kjør backtesting for å se hvilken som treffer best.")
    models = [m for m in MODELS if m in picked]
    if not pm.available():
        st.caption("Prophet er ikke installert. Installer med: uv pip install prophet")
    if not models:
        st.info("Velg minst én modell.")
        return
    order, seasonal, prophet, regression = (1, 1, 1), (0, 0, 0, 0), {}, {}
    if SARIMAX in models:
        order, seasonal = _sarimax_settings(k, v, FREQUENCIES[freq])
    if REGRESSION in models:
        regression = _regression_settings(k, v, target)
    if PROPHET in models:
        prophet = _prophet_settings(k, FREQUENCIES[freq])
    left, mid, right = st.columns([2, 1, 2], vertical_alignment="bottom")
    train = left.button("🚀 Tren modell og lag prognose", key=f"btn_run_{k}_sarimax")
    tests = int(mid.number_input("Antall tester", 2, 20, 5, key=f"ts_{k}_tests",
                                 help="Hver test trener modellen på nytt fra en tidligere dato. Flere tester gir et "
                                      "sikrere svar, men tar lengre tid."))
    test = right.button("🔁 Kjør backtesting", key=f"btn_run_{k}_backtest",
                        help="Lager prognoser fra flere tidligere datoer og sammenligner dem med det som faktisk skjedde.")

    # Results are kept until the data or the settings change, so a download or the other button does not remove them
    exog = data[exog_cols].ffill().bfill() if with_exog else None
    setup = (target, tuple(exog_cols), scenario, freq, how, horizon, tuple(models), order, seasonal, tuple(prophet.values()),
             tuple(regression.values()), window, int(pd.util.hash_pandas_object(data).sum()))
    kept = st.session_state.get(f"sarimax_{k}")
    if not kept or kept["setup"] != setup:
        kept = st.session_state[f"sarimax_{k}"] = {"setup": setup}
    # The naive forecast repeats the last season when the values have one, so no model is measured against a weak rival
    season = seasonal[3] or season_hint(y, FREQUENCIES[freq])
    share = regression.get("mode") == tr.MULTIPLICATIVE
    names = {SARIMAX: "SARIMAX" + str(order).replace(" ", "") + (str(seasonal).replace(" ", "") if seasonal[3] else ""),
             REGRESSION: f"Regresjon, {'multiplikativ' if share else 'additiv'}, trend"
                         + "".join(f" + {tr.SEASONS[s][0].lower()}" for s in regression.get("seasons", ())),
             PROPHET: f"Prophet, {'multiplikativ' if prophet.get('mode') == 'multiplicative' else 'additiv'} sesong"}
    if train:
        kept["forecast"] = {}
        x = None if exog is None else exog.loc[v.index]
        future = future_exog(exog, horizon, scenario) if with_exog else None
        for model in models:
            with st.spinner(f"Trener {model}..."):
                try:
                    if model == SARIMAX:
                        _, table, _, m, effect = fit_sarimax(v, x, future, *order, *seasonal, horizon, naive_season=season)
                        parts = None
                    elif model == REGRESSION:
                        predict = tr.predictor(**regression)
                        table, m = predict(v, x, future, horizon), holdout_metrics(v, x, predict, horizon, season)
                        parts = tr.explain(v, x, **regression)
                        effect = parts["factors"]
                    else:
                        predict = pm.predictor(**prophet)
                        table, effect = predict(v, x, future, horizon), None
                        m = holdout_metrics(v, x, predict, horizon, season)
                        parts = _parts(v, x, future, horizon, prophet)
                    kept["forecast"][model] = table, m, effect, parts
                except Exception as e:
                    st.error(f"{model} kunne ikke trenes: {e}")
    if test:
        kept["backtest"] = {}
        for model in models:
            bar = st.progress(0.0, f"Tester {model} på tidligere datoer...")
            try:
                # The same shortest training period for all models gives the same test dates
                least = max([sarimax_min_train(order, seasonal)] * (SARIMAX in models) + [pm.MIN_TRAIN]
                            + [min(window, tr.min_train(v.index, regression.get("seasons", ())))] * (REGRESSION in models))
                predict = (sarimax_predictor(order, seasonal) if model == SARIMAX else tr.predictor(**regression)
                           if model == REGRESSION else pm.predictor(**prophet))
                kept["backtest"][model] = tests, backtest(y, recent(predict, window), data[exog_cols] if with_exog else None, scenario, horizon,
                                                          tests, least, season, bar.progress)
            except Exception as e:
                st.error(f"Backtesting av {model} kunne ikke kjøres: {e}")
            bar.empty()
    done = kept.get("forecast", {})
    held_out = {model: m["Holdout"] for model, (_, m, *_) in done.items() if m["Holdout periods"]}
    if held_out:
        _holdout(y, target, held_out, done)
    for model, result in done.items():
        _forecast(k, y, target, model, names[model], with_exog, *result)
    tested = kept.get("backtest", {})
    if tested:
        st.divider()
        st.markdown("#### 🔁 Backtesting: hvor godt ville modellen truffet før?", help=tip("Backtesting"))
    if len(tested) > 1:
        _compare({m: r for m, (_, r) in tested.items()})
    for model, result in tested.items():
        _backtest(k, y, target, model, names[model], with_exog, *result)


def _holdout(y, target, tests: dict, done: dict):
    """All models on the last periods, which none of them were trained on."""
    n = len(next(iter(tests.values())))
    error = {model: done[model][1]["MAE"] for model in tests}
    best = min(error, key=error.get)
    st.markdown("#### Test på de siste periodene", help=tip("Trening og test"))
    st.pyplot(vt.holdout_chart(y.loc[:y.last_valid_index()], tests, MODELS,
                               f"{best} bommer med {vt.compact(error[best])} i snitt på de siste {n} periodene",
                               "Modellene er trent på alt før den stiplede linjen", target))
    st.caption("Én test kan være flaks. Kjør backtesting for å prøve modellene fra flere datoer.")


def _compare(results: dict):
    """The models on the dates where both could be trained."""
    common = set.intersection(*(set(r["folds"].trained_to) for r in results.values()))
    if not common:
        st.warning("Modellene har ingen felles testdatoer og kan ikke sammenlignes.")
        return
    rows = {m: r["rows"][r["rows"].trained_to.isin(common)] for m, r in results.items()}
    error = {m: d.abs_error.mean() for m, d in rows.items()}
    per_test = pd.DataFrame({m: d.groupby("trained_to").abs_error.mean() for m, d in rows.items()})
    naive = next(iter(rows.values())).naive_abs_error.mean()
    best = min(error, key=error.get)
    others = [m for m in error if m != best]
    wins = int((per_test[best] < per_test[others].min(axis=1)).sum())
    text = f"**{best}** har lavest snittfeil og er best i {wins} av {len(common)} tester mot {' og '.join(others)}."
    if error[best] >= naive:
        st.warning(f"Ingen av modellene er bedre enn en enkel prognose. {text}")
    elif wins <= len(common) / 2:
        st.info(f"{text} Forskjellen skyldes få av testene, så den er usikker.")
    else:
        st.success(text)
    table = pd.DataFrame([{"Modell": m, "Snittfeil (MAE)": error[m], "Feil i %": 100 * d.abs_error.sum() / d.actual.abs().sum()
                           if d.actual.abs().sum() else None, "MAPE": mape(d.actual, d.forecast), "Innenfor 95 %-feltet": 100 * d.inside.mean()}
                          for m, d in rows.items()] + [{"Modell": "Enkel prognose", "Snittfeil (MAE)": naive}])
    st.dataframe(table.style.format({"Snittfeil (MAE)": "{:,.2f}", "Feil i %": "{:.1f}", "MAPE": "{:.1f}", "Innenfor 95 %-feltet": "{:.0f}"}, na_rep="–"),
                 width="stretch", hide_index=True)


def _percent(v) -> str:
    return f"{v:.1f} %".replace(".", ",") if pd.notna(v) else "–"


def _forecast(k, y, target, model, name, with_exog, table, m, effect, parts):
    st.write(f"#### Prognose med {model}")
    c = st.columns(5)
    c[0].metric("Feil på testperioder (MAE)", vt.compact(m["MAE"]) or "–", help=tip("MAE"))
    c[1].metric("Feil for enkel prognose", vt.compact(m["Naive MAE"]) or "–",
                help="Gjentar siste verdi, eller verdien én sesong tilbake.")
    c[2].metric("Feil i % (MAPE)", _percent(m["MAPE"]),
                help="Snitt av feilen i prosent av hver faktisk verdi. Vises ikke når en faktisk verdi er 0, og blir "
                     "misvisende høy når verdiene ligger nær 0.")
    regression = model == REGRESSION
    share = "multiplikativ" in name
    if "AIC" in m:
        c[3].metric("AIC", f"{m['AIC']:.1f}", help=tip("AIC og BIC"))
        c[4].metric("BIC", f"{m['BIC']:.1f}", help=tip("AIC og BIC"))
    if regression:
        c[3].metric("Trend per periode", f"{100 * parts['trend']:+.2f} %".replace(".", ",") if share else vt.signed(parts["trend"]),
                    help="Hvor mye nivået endrer seg fra én periode til den neste når sesongen er holdt utenfor.")
        c[4].metric("Forklart variasjon (R²)", f"{parts['r2']:.0%}", help="På dataene modellen er trent på, ikke på nye perioder.")
    if m["Holdout periods"]:
        text = f"Målt på de siste {m['Holdout periods']} periodene, som ikke var med i treningen."
        if m["MAE"] >= m["Naive MAE"]:
            st.warning(f"Modellen er ikke bedre enn en enkel prognose. {text}")
        else:
            st.caption(text + (" Faktiske verdier for X er brukt i testen, så feilen kan være noe for lav." if with_exog else ""))
    st.pyplot(vt.dated_forecast(y, table, f"{target}: {vt.compact(table.forecast.iloc[-1])} i {vt.when(table.index[-1], y.index.freqstr)}",
                                f"{name} · felt = 95 % intervall", target))
    if regression:
        if parts["seasons"]:
            st.write("**Utslag mot snittet av sesongen**")
            st.pyplot(vt.season_levels(parts["seasons"], {s: v[0] for s, v in tr.SEASONS.items()}, share))
        st.caption("Regresjonen antar en rett trend og uavhengige feil. I tidsserier følger feilene ofte hverandre, så "
                   "usikkerhetsfeltet kan være for smalt.")
    elif parts is not None:
        st.pyplot(vt.forecast_parts(parts, y.last_valid_index(), pm.PARTS, share, "Hva prognosen består av"))
    if effect is not None and with_exog:
        st.markdown("#### Effekt av eksogene faktorer", help=tip("p-verdi"))
        st.dataframe(effect, width="stretch", hide_index=True)
    st.dataframe(table, width="stretch")
    st.download_button("📥 Last ned prognose (CSV)", table.to_csv(index_label="period").encode("utf-8-sig"),
                       f"{target}_prognose_{model.lower()}.csv", "text/csv", key=f"dl_{k}_forecast_csv_{model}")


def _backtest(k, y, target, model, name, with_exog, wanted, r):
    m, folds = r["summary"], r["folds"]
    st.write(f"##### {model}")
    c = st.columns(6)
    c[0].metric("Snittfeil (MAE)", vt.compact(m["MAE"]), help="Gjennomsnittlig avstand mellom faktisk verdi og prognose.")
    c[1].metric("Enkel prognose", vt.compact(m["Naive MAE"]), help="Gjentar siste verdi, eller verdien én sesong tilbake.")
    c[2].metric("Feil i %", _percent(m["Error %"]),
                help="Samlet feil delt på samlet faktisk verdi.")
    c[3].metric("MAPE", _percent(m["MAPE"]), help="Snitt av feilen i prosent av hver faktisk verdi. Vises ikke når en faktisk "
                                                  "verdi er 0, og blir misvisende høy når verdiene ligger nær 0.")
    c[4].metric("Skjevhet", vt.signed(m["Bias"]),
                help="Faktisk minus prognose i snitt. Positivt tall betyr at modellen har ligget for lavt.")
    c[5].metric("Innenfor 95 %-feltet", f"{m['Coverage']:.0%}",
                help="Andel faktiske verdier inne i usikkerhetsfeltet. Bør ligge nær 95 %. Lavere betyr at feltet er for smalt.")

    better = m["MAE"] < m["Naive MAE"]
    text = f"Modellen er best i {m['Wins']} av {m['Tests']} tester mot en enkel prognose."
    if better and m["Wins"] > m["Tests"] / 2:
        change = 1 - m["MAE"] / m["Naive MAE"]
        st.success(f"Snittfeilen er {change:.0%} lavere enn for en enkel prognose. {text}")
    elif better:
        st.info(f"Modellen har lavere snittfeil, men det skyldes få av testene. {text}")
    else:
        st.warning(f"Modellen er ikke bedre enn en enkel prognose. {text}")
    notes = []
    if m["Tests"] + len(r["failed"]) < wanted:
        notes.append(f"Serien har bare plass til {m['Tests'] + len(r['failed'])} av {wanted} tester")
    if r["failed"]:
        notes.append(f"modellen lot seg ikke trene fra {len(r['failed'])} av datoene, og de er holdt utenfor")
    if r["overlap"]:
        notes.append("testperiodene overlapper, så testene er ikke uavhengige")
    if with_exog:
        notes.append("fremtidig X følger valget over og bruker bare verdier som var kjent på hver testdato")
    if notes:
        st.caption("; ".join(notes)[0].upper() + "; ".join(notes)[1:] + ".")

    st.pyplot(vt.backtest_chart(y, r["rows"], f"{target}: prognoser fra {m['Tests']} tidligere datoer",
                                f"{name} · mørk prikk = siste periode i treningen · felt = 95 % intervall", target))
    if len(r["steps"]) > 1:
        st.pyplot(vt.error_by_step(r["steps"], "Snittfeil etter antall perioder fram", "Lavere er bedre"))
    names = {"trained_to": "Trent til og med", "first": "Fra", "last": "Til", "mae": "Snittfeil", "naive_mae": "Enkel prognose",
             "bias": "Skjevhet"}
    day = "{:%d.%m.%Y %H:%M}" if y.index.freqstr[0] == "H" else "{:%d.%m.%Y}"
    show = folds.rename(columns=names)
    st.dataframe(show.style.format({**{c: day for c in ("Trent til og med", "Fra", "Til")},
                                    **{c: "{:,.2f}" for c in ("Snittfeil", "Enkel prognose", "Skjevhet")}}),
                 width="stretch", hide_index=True)
    st.download_button("📥 Last ned backtesting (CSV)", r["rows"].drop(columns=["abs_error", "naive_abs_error"])
                       .to_csv(index=False).encode("utf-8-sig"), f"{target}_backtesting_{model.lower()}.csv", "text/csv",
                       key=f"dl_{k}_backtest_csv_{model}")
