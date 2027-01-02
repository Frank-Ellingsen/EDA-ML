"""Forecasting tabs: SARIMAX, trend + season regression and Prophet forecasts on a dated, aggregated series."""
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

SARIMAX, REGRESSION, PROPHET = MODELS = ["SARIMAX", "Regression", "Prophet"]
MODES = {"additive": "Fixed amount (additive)", "multiplicative": "Grows with the level (multiplicative)"}


def _sarimax_settings(k, y, freq) -> tuple:
    cols = st.expander("More options: how SARIMAX uses the past").columns(7)
    labels = [("AR (p)", 5, 1), ("Diff (d)", 2, 1), ("MA (q)", 5, 1), ("Season P", 3, 0), ("Season D", 2, 0),
              ("Season Q", 3, 0), ("Season length s", 52, 0)]
    p, d_, q, P, D, Q, s = (int(col.number_input(label, 0, top, start, key=f"ts_{k}_par{i}", help=tip(label)))
                            for i, (col, (label, top, start)) in enumerate(zip(cols, labels)))
    season = season_hint(y, freq)
    if season and s != season:
        st.info(f"The changes repeat at period {season}, but the model does not use it. "
                f"Try Season P = 1, Season D = 1, Season Q = 1 and Season length s = {season}.")
    if (P or D or Q) and s * len(y) > 20_000:
        st.warning("SARIMAX with a season is slow on this many periods and can take several minutes. Train on fewer periods, or use regression or Prophet.")
    return (p, d_, q), (P, D, Q, s)


def _regression_settings(k, v, name) -> dict:
    options = tr.seasons_in(v.index)
    seasons, mode = tr.suggest(v)
    a, b = st.columns([2, 1])
    key = f"{name}_{v.index.freqstr}_{len(v)}"       # another series gets its own suggestion
    seasons = a.multiselect("Seasons", options, default=seasons, format_func=lambda s: tr.SEASONS[s][0], key=f"ts_{k}_seasons_{key}",
                            disabled=not options, placeholder="None",
                            help="The suggestion is based on the numbers. Only seasons the data covers at least twice can be chosen.")
    positive = bool((v.dropna() > 0).all())
    mode = b.radio("Seasonal effect and trend", list(MODES)[:1 + positive], format_func=MODES.get, index=int(mode == tr.MULTIPLICATIVE),
                   key=f"ts_{k}_regmode_{key}", help="Multiplicative gives growth in percent per period and needs all values to be above 0.")
    if not options:
        st.caption("The data covers no season twice, so the model is just a straight trend.")
    return {"seasons": tuple(s for s in options if s in seasons), "mode": mode}


def _prophet_settings(k, freq) -> dict:
    a, b, c = st.columns(3)
    flexibility = a.select_slider("How easily the trend can turn", [0.001, 0.01, 0.05, 0.1, 0.5], 0.05, key=f"ts_{k}_flex",
                                  help="A low value gives a calm trend. A high value follows sudden changes, but can overfit.")
    mode = b.radio("Seasonal effect", list(MODES), format_func=MODES.get, key=f"ts_{k}_mode",
                   help="Choose multiplicative when the swings get larger as the level rises.")
    country = None
    if freq in ("h", "D"):     # a holiday is a single day, so it cannot be placed in longer periods
        codes = [None, *pm.countries()]
        country = c.selectbox("Holidays in", codes, format_func=lambda x: x or "None", key=f"ts_{k}_holidays",
                              help="Country code, for example NO for Norway.")
    return {"flexibility": flexibility, "mode": mode, "country": country}


def _parts(y, exog, future, horizon, prophet):
    try:
        return pm.components(y, exog, future, horizon, **prophet)
    except Exception:       # the forecast is still useful without this chart
        return None


def render(df: pd.DataFrame, num_cols: list, with_exog: bool):
    k = "m" if with_exog else "u"
    if with_exog:
        st.subheader("3. Multivariate forecast (SARIMAX, regression or Prophet with exogenous factors)", help=tip("Exogenous factor"))
    else:
        st.subheader("2. Univariate forecast (ARIMA / SARIMA, regression or Prophet)", help=tip("H: 2. Univariate forecast"))
    st.caption("The rows are gathered per period in date order before the model is trained.")
    dates = infer.date_columns(df)
    if not dates or not num_cols:
        st.info("A forecast needs a date column and at least one numeric column.")
        return

    a, b, c, d = st.columns(4)
    date_col = a.selectbox("Date column", dates, key=f"ts_{k}_date", help=tip("ts_date"))
    num_cols = [n for n in num_cols if n != date_col]       # a date stored as the number 20260131 is no value to forecast
    if not num_cols:
        st.info("Found no numeric column besides the date, so there is nothing to forecast.")
        return
    target = b.selectbox("Target (y)", num_cols, key=f"ts_{k}_target_select", help=tip("ts_target_select_2"))
    freqs, best = frequency_choices(facts.parsed(df[date_col]))
    if st.session_state.get(f"ts_{k}_freq_best") != (date_col, best):       # new dates: start from the suggestion
        st.session_state[f"ts_{k}_freq_best"], st.session_state[f"ts_{k}_freq"] = (date_col, best), best
    freq = c.selectbox("Frequency", freqs, key=f"ts_{k}_freq", help="The suggestion is based on the distance between the dates.")
    kind = facts.measure_kind(df, date_col, target)
    how = d.radio("Combine with", ["Sum", "Mean"], index=int(kind.how == "mean"), horizontal=True, key=f"ts_{k}_how_{target}",
                  help="Sum for amounts and quantities. Mean for prices, rates and balances. The suggestion is based on the numbers.")
    if kind.how == "last":
        st.warning(f"'{target}' seems to be accumulated through the year. The sum per period then counts amounts several times.")
    exog_cols, scenario = [], None
    if with_exog:
        a, b = st.columns(2)
        others = [n for n in num_cols if n != target]
        exog_cols = a.multiselect("Exogenous factors (X)", others, default=others[:1], key="ts_m_exog_select",
            help=tip("Exogenous factor"))
        scenario = b.radio("Future values of X", list(SCENARIOS),
                           key="ts_m_exog_scenario", help=tip("ts_m_exog_scenario"))
        if not exog_cols:
            st.warning("Choose at least one exogenous factor.")
            return
    try:
        data = build_dated_series(df, date_col, [target, *exog_cols], FREQUENCIES[freq], "sum" if how == "Sum" else "mean")
    except ValueError as e:
        st.warning(str(e))
        return
    y = data[target]
    n = int(y.notna().sum())
    st.caption(f"{n} periods with data from {data.index[0]:%d %b %Y} to {data.index[-1]:%d %b %Y}.")
    if len(y) > 2 and (y.iloc[-2:] == 0).all():
        st.warning("The last periods are 0. If they are not posted yet, the forecast will be wrong. Use the budget and year-end forecast tab for year-to-date actuals.")
    if n < 8:
        st.info("At least 8 periods are needed. Choose a higher frequency, such as weekly.")
        return

    horizon = st.slider("Number of periods ahead", 1, 60, min(12, max(1, n // 4)), key=f"ts_{k}_horizon", help=tip("ts_horizon"))
    window = size = len(with_data(y))
    if size > 48:
        window = st.slider("Train on the latest periods", 24, size, size, key=f"ts_{k}_window_{target}_{freq}",
                           help="Fewer periods are faster and suit data where the old no longer resembles the new. Backtesting uses the same number of periods before each test date.")
    v = with_data(y).iloc[-window:]
    picked = st.pills("Models", MODELS if pm.available() else MODELS[:2], selection_mode="multi", default=[SARIMAX],
                      key=f"ts_{k}_model",
                      help="SARIMAX uses the relation between the periods. Regression adds a straight trend and a fixed effect for each hour, weekday or month. Prophet lets the trend turn and can include holidays. Choose several and run backtesting to see which does best.")
    models = [m for m in MODELS if m in picked]
    if not pm.available():
        st.caption("Prophet is not installed. Install it with: uv pip install prophet")
    if not models:
        st.info("Choose at least one model.")
        return
    order, seasonal, prophet, regression = (1, 1, 1), (0, 0, 0, 0), {}, {}
    if SARIMAX in models:
        order, seasonal = _sarimax_settings(k, v, FREQUENCIES[freq])
    if REGRESSION in models:
        with st.expander("More options: regression"):
            regression = _regression_settings(k, v, target)
    if PROPHET in models:
        with st.expander("More options: Prophet"):
            prophet = _prophet_settings(k, FREQUENCIES[freq])
    left, mid, right = st.columns([2, 1, 2], vertical_alignment="bottom")
    train = left.button("🚀 Train model and make forecast", key=f"btn_run_{k}_sarimax", type="primary", help=tip("btn_run_forecast"))
    tests = int(mid.number_input("Number of tests", 2, 20, 5, key=f"ts_{k}_tests",
                                 help="Each test trains the model again from an earlier date. More tests give a surer answer, but take longer."))
    test = right.button("🔁 Run backtesting", key=f"btn_run_{k}_backtest",
                        help="Makes forecasts from several earlier dates and compares them with what actually happened.")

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
             REGRESSION: f"Regression, {'multiplicative' if share else 'additive'}, trend"
                         + "".join(f" + {tr.SEASONS[s][0].lower()}" for s in regression.get("seasons", ())),
             PROPHET: f"Prophet, {'multiplicative' if prophet.get('mode') == 'multiplicative' else 'additive'} season"}
    if train:
        kept["forecast"] = {}
        x = None if exog is None else exog.loc[v.index]
        future = future_exog(exog, horizon, scenario) if with_exog else None
        for model in models:
            with st.spinner(f"Training {model}..."):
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
                    st.error(f"{model} could not be trained: {e}")
    if test:
        kept["backtest"] = {}
        for model in models:
            bar = st.progress(0.0, f"Testing {model} on earlier dates...")
            try:
                # The same shortest training period for all models gives the same test dates
                least = max([sarimax_min_train(order, seasonal)] * (SARIMAX in models) + [pm.MIN_TRAIN]
                            + [min(window, tr.min_train(v.index, regression.get("seasons", ())))] * (REGRESSION in models))
                predict = (sarimax_predictor(order, seasonal) if model == SARIMAX else tr.predictor(**regression)
                           if model == REGRESSION else pm.predictor(**prophet))
                kept["backtest"][model] = tests, backtest(y, recent(predict, window), data[exog_cols] if with_exog else None, scenario, horizon,
                                                          tests, least, season, bar.progress)
            except Exception as e:
                st.error(f"Backtesting of {model} could not be run: {e}")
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
        st.markdown("#### 🔁 Backtesting: how well would the model have done before?", help=tip("Backtesting"))
    if len(tested) > 1:
        _compare({m: r for m, (_, r) in tested.items()})
    for model, result in tested.items():
        _backtest(k, y, target, model, names[model], with_exog, *result)


def _holdout(y, target, tests: dict, done: dict):
    """All models on the last periods, which none of them were trained on."""
    n = len(next(iter(tests.values())))
    error = {model: done[model][1]["MAE"] for model in tests}
    best = min(error, key=error.get)
    st.markdown("#### Test on the latest periods", help=tip("Train and test"))
    st.pyplot(vt.holdout_chart(y.loc[:y.last_valid_index()], tests, MODELS,
                               f"{best} misses by {vt.compact(error[best])} on average over the last {n} periods",
                               "The models are trained on everything before the dashed line", target))
    st.caption("One test can be luck. Run backtesting to try the models from several dates.")


def _compare(results: dict):
    """The models on the dates where both could be trained."""
    common = set.intersection(*(set(r["folds"].trained_to) for r in results.values()))
    if not common:
        st.warning("The models have no test dates in common and cannot be compared.")
        return
    rows = {m: r["rows"][r["rows"].trained_to.isin(common)] for m, r in results.items()}
    error = {m: d.abs_error.mean() for m, d in rows.items()}
    per_test = pd.DataFrame({m: d.groupby("trained_to", observed=True).abs_error.mean() for m, d in rows.items()})
    naive = next(iter(rows.values())).naive_abs_error.mean()
    best = min(error, key=error.get)
    others = [m for m in error if m != best]
    wins = int((per_test[best] < per_test[others].min(axis=1)).sum())
    text = f"**{best}** has the lowest mean error and is best in {wins} of {len(common)} tests against {' and '.join(others)}."
    if error[best] >= naive:
        st.warning(f"None of the models is better than a naive forecast. {text}")
    elif wins <= len(common) / 2:
        st.info(f"{text} The difference comes from a few of the tests, so it is uncertain.")
    else:
        st.success(text)
    table = pd.DataFrame([{"Model": m, "Mean error (MAE)": error[m], "Error in %": 100 * d.abs_error.sum() / d.actual.abs().sum()
                           if d.actual.abs().sum() else None, "MAPE": mape(d.actual, d.forecast), "Within the 95% band": 100 * d.inside.mean()}
                          for m, d in rows.items()] + [{"Model": "Naive forecast", "Mean error (MAE)": naive}])
    st.dataframe(table.style.format({"Mean error (MAE)": "{:,.2f}", "Error in %": "{:.1f}", "MAPE": "{:.1f}", "Within the 95% band": "{:.0f}"}, na_rep="–"),
                 width="stretch", hide_index=True)


def _percent(v) -> str:
    return f"{v:.1f}%" if pd.notna(v) else "–"


def _forecast(k, y, target, model, name, with_exog, table, m, effect, parts):
    st.write(f"#### Forecast with {model}")
    c = st.columns(5)
    c[0].metric("Error on test periods (MAE)", vt.compact(m["MAE"]) or "–", help=tip("MAE"))
    c[1].metric("Error of the naive forecast", vt.compact(m["Naive MAE"]) or "–",
                help="Repeats the last value, or the value one season back.")
    c[2].metric("Error in % (MAPE)", _percent(m["MAPE"]),
                help="Average error in percent of each actual value. Not shown when an actual value is 0, and misleadingly high when the values are close to 0.")
    regression = model == REGRESSION
    share = "multiplicative" in name
    if "AIC" in m:
        c[3].metric("AIC", f"{m['AIC']:.1f}", help=tip("AIC and BIC"))
        c[4].metric("BIC", f"{m['BIC']:.1f}", help=tip("AIC and BIC"))
    if regression:
        c[3].metric("Trend per period", f"{100 * parts['trend']:+.2f}%" if share else vt.signed(parts["trend"]),
                    help="How much the level changes from one period to the next with the season set aside.")
        c[4].metric("Explained variation (R²)", f"{parts['r2']:.0%}", help="On the data the model was trained on, not on new periods.")
    if m["Holdout periods"]:
        text = f"Measured on the last {m['Holdout periods']} periods, which were not part of the training."
        if m["MAE"] >= m["Naive MAE"]:
            st.warning(f"The model is not better than a naive forecast. {text}")
        else:
            st.caption(text + (" Actual values of X were used in the test, so the error may be somewhat too low." if with_exog else ""))
    st.pyplot(vt.dated_forecast(y, table, f"{target}: {vt.compact(table.forecast.iloc[-1])} in {vt.when(table.index[-1], y.index.freqstr)}",
                                f"{name} · band = 95% interval", target))
    if regression:
        if parts["seasons"]:
            st.write("**Effect against the mean of the season**")
            st.pyplot(vt.season_levels(parts["seasons"], {s: v[0] for s, v in tr.SEASONS.items()}, share))
        st.caption("The regression assumes a straight trend and independent errors. In time series, errors often follow each other, so the uncertainty band may be too narrow.")
    elif parts is not None:
        st.pyplot(vt.forecast_parts(parts, y.last_valid_index(), pm.PARTS, share, "What the forecast is made of"))
    if effect is not None and with_exog:
        st.markdown("#### Effect of the exogenous factors", help=tip("p-value"))
        st.dataframe(effect, width="stretch", hide_index=True)
    st.dataframe(table, width="stretch")
    st.download_button("📥 Download forecast (CSV)", table.to_csv(index_label="period").encode("utf-8-sig"),
                       f"{target}_forecast_{model.lower()}.csv", "text/csv", key=f"dl_{k}_forecast_csv_{model}", help=tip("dl_forecast"))


def _backtest(k, y, target, model, name, with_exog, wanted, r):
    m, folds = r["summary"], r["folds"]
    st.write(f"##### {model}")
    c = st.columns(6)
    c[0].metric("Mean error (MAE)", vt.compact(m["MAE"]), help="Average distance between actual value and forecast.")
    c[1].metric("Naive forecast", vt.compact(m["Naive MAE"]), help="Repeats the last value, or the value one season back.")
    c[2].metric("Error in %", _percent(m["Error %"]),
                help="Total error divided by the total actual value.")
    c[3].metric("MAPE", _percent(m["MAPE"]), help="Average error in percent of each actual value. Not shown when an actual value is 0, and misleadingly high when the values are close to 0.")
    c[4].metric("Bias", vt.signed(m["Bias"]),
                help="Actual minus forecast on average. A positive number means the model has been too low.")
    c[5].metric("Within the 95% band", f"{m['Coverage']:.0%}",
                help="Share of actual values inside the uncertainty band. Should be close to 95%. Lower means the band is too narrow.")

    better = m["MAE"] < m["Naive MAE"]
    text = f"The model is best in {m['Wins']} of {m['Tests']} tests against a naive forecast."
    if better and m["Wins"] > m["Tests"] / 2:
        change = 1 - m["MAE"] / m["Naive MAE"]
        st.success(f"The mean error is {change:.0%} lower than for a naive forecast. {text}")
    elif better:
        st.info(f"The model has a lower mean error, but that comes from a few of the tests. {text}")
    else:
        st.warning(f"The model is not better than a naive forecast. {text}")
    notes = []
    if m["Tests"] + len(r["failed"]) < wanted:
        notes.append(f"The series only has room for {m['Tests'] + len(r['failed'])} of {wanted} tests")
    if r["failed"]:
        notes.append(f"the model could not be trained from {len(r['failed'])} of the dates, and they are left out")
    if r["overlap"]:
        notes.append("the test periods overlap, so the tests are not independent")
    if with_exog:
        notes.append("future X follows the choice above and only uses values known at each test date")
    if notes:
        st.caption("; ".join(notes)[0].upper() + "; ".join(notes)[1:] + ".")

    st.pyplot(vt.backtest_chart(y, r["rows"], f"{target}: forecasts from {m['Tests']} earlier dates",
                                f"{name} · dark dot = last period in the training · band = 95% interval", target))
    if len(r["steps"]) > 1:
        st.pyplot(vt.error_by_step(r["steps"], "Mean error by number of periods ahead", "Lower is better"))
    names = {"trained_to": "Trained through", "first": "From", "last": "To", "mae": "Mean error", "naive_mae": "Naive forecast",
             "bias": "Bias"}
    day = "{:%d %b %Y %H:%M}" if infer.time_unit(y.index.freqstr) == "H" else "{:%d %b %Y}"
    show = folds.rename(columns=names)
    st.dataframe(show.style.format({**{c: day for c in ("Trained through", "From", "To")},
                                    **{c: "{:,.2f}" for c in ("Mean error", "Naive forecast", "Bias")}}),
                 width="stretch", hide_index=True)
    st.download_button("📥 Download backtesting (CSV)", r["rows"].drop(columns=["abs_error", "naive_abs_error"])
                       .to_csv(index=False).encode("utf-8-sig"), f"{target}_backtesting_{model.lower()}.csv", "text/csv",
                       key=f"dl_{k}_backtest_csv_{model}", help=tip("dl_backtest"))
