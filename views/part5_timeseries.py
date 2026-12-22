"""PART V: Time Series & Forecasting."""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.time_series import (
    compute_acf_pacf,
    fit_multivariate_sarimax,
    fit_univariate_sarimax,
    get_seasonal_decomposition,
    run_adf_test,
)
from views.context import AppContext


def render(ctx: AppContext) -> None:
    df_clean = ctx.df_clean
    num_cols = ctx.num_cols
    date_cols = ctx.date_cols

    tab_ts_prof, tab_ts_uni, tab_ts_multi = st.tabs([
        "1️⃣ Time Series Profiling & Decomposition",
        "2️⃣ Univariate Forecasting (Uten Eksoogene Faktorer)",
        "3️⃣ Multivariate Forecasting (Med Eksoogene Faktorer)"
    ])

    # ---------------------------------------------------------------------
    # 1. Time Series Profiling & Decomposition
    # ---------------------------------------------------------------------
    with tab_ts_prof:
        st.subheader("1. Time Series Profiling & Decomposition")

        col_ts1, col_ts2, col_ts3 = st.columns(3)
        
        date_col_choice = col_ts1.selectbox(
            "Velg Dato / Tidskolonne",
            [None] + date_cols + [c for c in df_clean.columns if c not in date_cols],
            index=1 if date_cols else 0,
            key="ts_date_col_select"
        )

        ts_target = col_ts2.selectbox(
            "Velg Målkolonne (Time Series Target y)",
            num_cols,
            index=0 if num_cols else None,
            key="ts_target_select"
        )

        resample_freq = col_ts3.selectbox(
            "Aggregeringsfrekvens (Resample)",
            ["Ingen (Rådata)", "Daglig (D)", "Ukentlig (W)", "Månedlig (MS)", "Kvartalsvis (QS)", "Årlig (YS)"],
            index=0,
            key="ts_resample_freq"
        )

        if ts_target:
            df_ts = df_clean.copy()

            if date_col_choice:
                df_ts[date_col_choice] = pd.to_datetime(df_ts[date_col_choice], errors='coerce')
                df_ts = df_ts.dropna(subset=[date_col_choice]).sort_values(by=date_col_choice).set_index(date_col_choice)

            series_y = df_ts[ts_target].dropna()

            freq_map = {
                "Daglig (D)": "D",
                "Ukentlig (W)": "W",
                "Månedlig (MS)": "MS",
                "Kvartalsvis (QS)": "QS",
                "Årlig (YS)": "YS"
            }
            if resample_freq != "Ingen (Rådata)" and isinstance(series_y.index, pd.DatetimeIndex):
                series_y = series_y.resample(freq_map[resample_freq]).mean().dropna()

            st.write(f"### 📈 Tidsserie: `{ts_target}` ({len(series_y)} observasjoner)")

            # Rolling statistics & Line Plot
            st.write("#### 📊 Tidsserie med Rullende Statistikk (Rolling Mean & Std)")
            roll_window = st.slider(
                "Rullende vindustørrelse (Rolling Window)",
                min_value=2,
                max_value=min(60, max(3, len(series_y) // 2)),
                value=min(7, max(2, len(series_y) // 5)),
                key="ts_roll_window"
            )

            fig_ts, ax_ts = plt.subplots(figsize=(10, 4))
            sns.set_theme(style="whitegrid")

            ax_ts.plot(series_y.index, series_y.values, label="Faktiske Verdier", color="#1f77b4", alpha=0.75, linewidth=1.2)
            ax_ts.plot(series_y.index, series_y.rolling(roll_window).mean(), label=f"Rullende Snitt ({roll_window})", color="#ff7f0e", linewidth=2)
            ax_ts.plot(series_y.index, series_y.rolling(roll_window).std(), label=f"Rullende Std Dev ({roll_window})", color="#2ca02c", linestyle="--", linewidth=1.5)
            ax_ts.set_title(f"Tidsserie for {ts_target} med Rullende Statistikk", fontsize=11, fontweight="bold")
            ax_ts.legend(loc="upper left")
            plt.tight_layout()
            st.pyplot(fig_ts)

            # Stationarity Test (ADF)
            st.divider()
            st.write("#### 🧪 Stasjonæritetstest (Augmented Dickey-Fuller Test)")
            adf_res = run_adf_test(series_y)

            if "error" in adf_res:
                st.warning(adf_res["error"])
            else:
                col_adf1, col_adf2, col_adf3, col_adf4 = st.columns(4)
                col_adf1.metric("ADF Statistikk", f"{adf_res['adf_statistic']:.4f}")
                col_adf2.metric("p-verdi", f"{adf_res['p_value']:.4f}")
                col_adf3.metric("Lags Brukt", adf_res['lags_used'])
                col_adf4.metric("Konklusjon", "✅ Stasjonær" if adf_res['is_stationary'] else "⚠️ Ikke-stasjonær")

                if adf_res['is_stationary']:
                    st.success(f"💡 **Tolkning:** {adf_res['interpretation']}")
                else:
                    st.info(f"💡 **Tolkning:** {adf_res['interpretation']} (Sett `d=1` eller `d=2` i ARIMA-modellen).")

            # Time Series Decomposition
            st.divider()
            st.write("#### 🧩 Dekomponering (Trend, Sesong & Residualer)")
            col_dec1, col_dec2 = st.columns(2)
            dec_model = col_dec1.radio("Dekomponeringsmodell", ["additive", "multiplicative"], horizontal=True, key="ts_dec_model")
            dec_period = col_dec2.slider(
                "Sesongperiode (Period)",
                min_value=2,
                max_value=min(52, max(3, len(series_y) // 2)),
                value=min(12, max(2, len(series_y) // 4)),
                key="ts_dec_period"
            )

            try:
                decomp, used_p = get_seasonal_decomposition(series_y, model_type=dec_model, period=dec_period)
                fig_dec, (ax_t, ax_s, ax_r) = plt.subplots(3, 1, figsize=(10, 6))

                ax_t.plot(decomp.trend, color="#1f77b4", linewidth=1.5)
                ax_t.set_title("Trend Component", fontsize=10, fontweight="bold")

                ax_s.plot(decomp.seasonal, color="#2ca02c", linewidth=1.2)
                ax_s.set_title("Seasonal Component", fontsize=10, fontweight="bold")

                ax_r.plot(decomp.resid, color="#d9534f", linewidth=1.0)
                ax_r.set_title("Residual / Noise Component", fontsize=10, fontweight="bold")

                plt.tight_layout()
                st.pyplot(fig_dec)
            except Exception as e:
                st.error(f"Kunne ikke dekomponere tidsserien: {e}")

            # ACF & PACF Plots
            st.divider()
            st.write("#### 📉 Autokorrelasjon (ACF & PACF Plots)")
            acf_lags = st.slider(
                "Antall Lags i ACF/PACF",
                min_value=5,
                max_value=min(50, max(6, (len(series_y) // 2) - 1)),
                value=min(20, max(5, (len(series_y) // 3))),
                key="ts_acf_lags"
            )
            try:
                fig_acf, _, _ = compute_acf_pacf(series_y, nlags=acf_lags)
                st.pyplot(fig_acf)
            except Exception as e:
                st.error(f"Kunne ikke beregne ACF/PACF: {e}")

    # ---------------------------------------------------------------------
    # 2. Univariate Forecasting (Uten Eksoogene Faktorer)
    # ---------------------------------------------------------------------
    with tab_ts_uni:
        st.subheader("2. Univariate Forecasting (ARIMA / SARIMA)")
        st.markdown("Prediker fremtidige verdier for en enkelt tidsserie basert kun på sine egne historiske mønstre, trender og sesongvariasjoner.")

        col_u1, col_u2 = st.columns(2)
        ts_u_target = col_u1.selectbox("Velg Tidsserie Target (y)", num_cols, key="ts_u_target_select")
        forecast_horizon = col_u2.slider("Prognosehorisont (Antall fremtidige steg)", min_value=1, max_value=60, value=12, key="ts_u_horizon")

        st.write("#### ⚙️ Modellparametre (SARIMA)")
        col_p1, col_p2, col_p3 = st.columns(3)
        p_val = col_p1.number_input("AR Order (p)", min_value=0, max_value=5, value=1, key="ts_u_p")
        d_val = col_p2.number_input("Differencing (d)", min_value=0, max_value=2, value=1, key="ts_u_d")
        q_val = col_p3.number_input("MA Order (q)", min_value=0, max_value=5, value=1, key="ts_u_q")

        col_sp1, col_sp2, col_sp3, col_sp4 = st.columns(4)
        P_val = col_sp1.number_input("Seasonal AR (P)", min_value=0, max_value=3, value=0, key="ts_u_P")
        D_val = col_sp2.number_input("Seasonal Diff (D)", min_value=0, max_value=2, value=0, key="ts_u_D")
        Q_val = col_sp3.number_input("Seasonal MA (Q)", min_value=0, max_value=3, value=0, key="ts_u_Q")
        s_val = col_sp4.number_input("Sesongperiode (s)", min_value=0, max_value=52, value=0, key="ts_u_s")

        if st.button("🚀 Trene Univariat SARIMA & Generer Prognose", key="btn_run_u_sarima"):
            with st.spinner("Trener SARIMA-modell og beregner konfidensintervall..."):
                try:
                    series_u = df_clean[ts_u_target].dropna()
                    fitted_u, forecast_df_u, in_pred_u, metrics_u = fit_univariate_sarimax(
                        series_u,
                        p=p_val, d=d_val, q=q_val,
                        P=P_val, D=D_val, Q=Q_val, s=s_val,
                        forecast_steps=forecast_horizon
                    )

                    st.success("✅ Modellen ble trent!")

                    # Metrics
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("MAE (In-Sample)", f"{metrics_u['MAE']:.4f}")
                    col_m2.metric("RMSE (In-Sample)", f"{metrics_u['RMSE']:.4f}")
                    col_m3.metric("AIC", f"{metrics_u['AIC']:.2f}")
                    col_m4.metric("BIC", f"{metrics_u['BIC']:.2f}")

                    # Forecast Plot
                    st.write("#### 📊 Prognosediagram (Inkl. 95% Konfidensintervall)")
                    fig_f_u, ax_f_u = plt.subplots(figsize=(10, 4.5))
                    sns.set_theme(style="whitegrid")

                    hist_x = np.arange(len(series_u))
                    future_x = np.arange(len(series_u), len(series_u) + forecast_horizon)

                    ax_f_u.plot(hist_x, series_u.values, label="Historisk Data", color="#1f77b4", linewidth=1.5)
                    ax_f_u.plot(hist_x, in_pred_u.values, label="In-Sample Fit", color="#ff7f0e", linestyle="--", alpha=0.8)
                    ax_f_u.plot(future_x, forecast_df_u['forecast'].values, label=f"Prognose ({forecast_horizon} steg)", color="#d9534f", linewidth=2, marker='o', markersize=4)

                    ax_f_u.fill_between(
                        future_x,
                        forecast_df_u['lower_ci'].values,
                        forecast_df_u['upper_ci'].values,
                        color='#d9534f',
                        alpha=0.2,
                        label="95% Konfidensintervall"
                    )

                    ax_f_u.axvline(len(series_u) - 1, color='gray', linestyle=':', linewidth=1.2)
                    ax_f_u.set_title(f"Univariat SARIMA ({p_val},{d_val},{q_val}) Prognose for {ts_u_target}", fontsize=11, fontweight="bold")
                    ax_f_u.legend(loc="upper left")
                    plt.tight_layout()
                    st.pyplot(fig_f_u)

                    # Forecast Table & Download
                    st.write("#### 📋 Prognoseresultater (Tabell)")
                    st.dataframe(forecast_df_u, width="stretch")

                    b_fc = io.BytesIO()
                    forecast_df_u.to_csv(b_fc, index=True)
                    b_fc.seek(0)
                    st.download_button(
                        label="📥 Last ned Prognose som CSV (.csv)",
                        data=b_fc,
                        file_name=f"{ts_u_target}_univariate_forecast.csv",
                        mime="text/csv",
                        key="dl_u_forecast_csv"
                    )

                except Exception as e:
                    st.error(f"Feil under SARIMA-trening: {e}")

    # ---------------------------------------------------------------------
    # 3. Multivariate Forecasting (Med Eksoogene Faktorer)
    # ---------------------------------------------------------------------
    with tab_ts_multi:
        st.subheader("3. Multivariate Forecasting (ARIMAX / SARIMAX med Eksoogene Faktorer)")
        st.markdown("Modeller og prediker målvariabelen ($y$) ved å inkludere **eksterne/eksoogene variabler ($X$)** som markedsføring, budsjett, renter eller økonomiske indikatorer.")

        col_m1, col_m2 = st.columns(2)
        ts_m_target = col_m1.selectbox("Velg Target (y)", num_cols, index=0 if num_cols else None, key="ts_m_target_select")
        avail_exog = [c for c in num_cols if c != ts_m_target]
        selected_exog = col_m2.multiselect("Velg Eksoogene Faktorer (X_exog)", avail_exog, default=avail_exog[:min(3, len(avail_exog))], key="ts_m_exog_select")

        if not selected_exog:
            st.warning("Velg minst 1 eksoogen faktor for å kjøre multivariat analyse.")
        else:
            col_sc1, col_sc2 = st.columns(2)
            forecast_horizon_m = col_sc1.slider("Prognosehorisont (Fremtidige steg)", min_value=1, max_value=60, value=12, key="ts_m_horizon")
            exog_scenario = col_sc2.radio(
                "Fremtidig Eksoogen Scenario (Future X)",
                ["Ekstrapoler Siste Kjente Verdi", "Vekstfaktor (+2% per steg)", "Historisk Gjennomsnitt"],
                key="ts_m_exog_scenario"
            )

            st.write("#### ⚙️ SARIMAX Modellparametre")
            col_pm1, col_pm2, col_pm3 = st.columns(3)
            p_m = col_pm1.number_input("AR (p)", min_value=0, max_value=5, value=1, key="ts_m_p")
            d_m = col_pm2.number_input("Diff (d)", min_value=0, max_value=2, value=1, key="ts_m_d")
            q_m = col_pm3.number_input("MA (q)", min_value=0, max_value=5, value=1, key="ts_m_q")

            if st.button("🚀 Trene Multivariat SARIMAX & Generer Prognose", key="btn_run_m_sarimax"):
                with st.spinner("Trener SARIMAX med eksoogene variabler og bygger scenario..."):
                    try:
                        series_m = df_clean[ts_m_target].dropna()
                        df_exog = df_clean[selected_exog].loc[series_m.index].dropna()
                        series_m = series_m.loc[df_exog.index]

                        # Generate future exogenous values based on scenario
                        future_exog_rows = []
                        last_row = df_exog.iloc[-1].values

                        for step in range(1, forecast_horizon_m + 1):
                            if exog_scenario == "Ekstrapoler Siste Kjente Verdi":
                                future_exog_rows.append(last_row)
                            elif exog_scenario == "Vekstfaktor (+2% per steg)":
                                future_exog_rows.append(last_row * ((1.02) ** step))
                            else:  # Historisk Gjennomsnitt
                                future_exog_rows.append(df_exog.mean().values)

                        future_exog_df = pd.DataFrame(future_exog_rows, columns=selected_exog)

                        fitted_m, forecast_df_m, in_pred_m, metrics_m, exog_summary = fit_multivariate_sarimax(
                            series_m, df_exog, future_exog=future_exog_df,
                            p=p_m, d=d_m, q=q_m,
                            forecast_steps=forecast_horizon_m
                        )

                        st.success("✅ Multivariat SARIMAX-modell fullført!")

                        # Metrics
                        col_mm1, col_mm2, col_mm3, col_mm4 = st.columns(4)
                        col_mm1.metric("MAE (In-Sample)", f"{metrics_m['MAE']:.4f}")
                        col_mm2.metric("RMSE (In-Sample)", f"{metrics_m['RMSE']:.4f}")
                        col_mm3.metric("AIC", f"{metrics_m['AIC']:.2f}")
                        col_mm4.metric("BIC", f"{metrics_m['BIC']:.2f}")

                        # Exogenous Impact Table
                        st.write("#### 🎯 Effekt og Signifikans for Eksoogene Variabler")
                        st.dataframe(exog_summary, width="stretch")

                        # Forecast Plot
                        st.write("#### 📊 Multivariat Prognosediagram")
                        fig_f_m, ax_f_m = plt.subplots(figsize=(10, 4.5))
                        sns.set_theme(style="whitegrid")

                        hist_x_m = np.arange(len(series_m))
                        future_x_m = np.arange(len(series_m), len(series_m) + forecast_horizon_m)

                        ax_f_m.plot(hist_x_m, series_m.values, label="Historisk Data (y)", color="#1f77b4", linewidth=1.5)
                        ax_f_m.plot(hist_x_m, in_pred_m.values, label="In-Sample Fit", color="#ff7f0e", linestyle="--", alpha=0.8)
                        ax_f_m.plot(future_x_m, forecast_df_m['forecast'].values, label=f"Multivariat Prognose ({forecast_horizon_m} steg)", color="#2ca02c", linewidth=2, marker='s', markersize=4)

                        ax_f_m.fill_between(
                            future_x_m,
                            forecast_df_m['lower_ci'].values,
                            forecast_df_m['upper_ci'].values,
                            color='#2ca02c',
                            alpha=0.2,
                            label="95% Konfidensintervall"
                        )

                        ax_f_m.axvline(len(series_m) - 1, color='gray', linestyle=':', linewidth=1.2)
                        ax_f_m.set_title(f"Multivariat SARIMAX ({p_m},{d_m},{q_m}) Prognose med Eksoogene Faktorer", fontsize=11, fontweight="bold")
                        ax_f_m.legend(loc="upper left")
                        plt.tight_layout()
                        st.pyplot(fig_f_m)

                        # Download
                        st.write("#### 📋 Prognoseresultater (Tabell)")
                        st.dataframe(forecast_df_m, width="stretch")

                        b_fcm = io.BytesIO()
                        forecast_df_m.to_csv(b_fcm, index=True)
                        b_fcm.seek(0)
                        st.download_button(
                            label="📥 Last ned Multivariat Prognose som CSV (.csv)",
                            data=b_fcm,
                            file_name=f"{ts_m_target}_multivariate_forecast.csv",
                            mime="text/csv",
                            key="dl_m_forecast_csv"
                        )

                    except Exception as e:
                        st.error(f"Feil under multivariat SARIMAX-trening: {e}")
