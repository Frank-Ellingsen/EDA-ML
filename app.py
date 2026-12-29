import os
import shutil
import io
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

try:
    from pygwalker.api.streamlit import StreamlitRenderer
    import pygwalker as pyg
    HAS_PYGWALKER = True
except ImportError:
    HAS_PYGWALKER = False

from sklearn.model_selection import train_test_split

from src.glossary import tip
from src.data_pipeline import run_cleaning_pipeline, run_sql
from src.automated_eda import generate_ydata_report, generate_sweetviz_report
from src.analytics import (
    calculate_variances,
    run_isolation_forest,
    benford_first_digit_test,
    generate_data_quality_report,
    generate_executive_pdf_report_bytes,
    generate_ft_model_audit_pdf_bytes
)
from src import viz_style as ft
from src.machine_learning import (
    train_and_eval_classifier,
    train_and_eval_regressor,
    run_kmeans_clustering,
    run_dbscan_clustering,
    run_pca_decomposition,
    run_hierarchical_clustering,
    run_tsne,
    run_automl_experiment
)
from src.nlp_engine import (
    build_dtm_matrix,
    analyze_lexicon_sentiment,
    run_nmf_topic_modeling
)
from src.feature_engineering import (
    apply_math_calculation,
    apply_curve_transformation,
    apply_datetime_features,
    apply_group_aggregation_features,
    apply_category_mapping,
    scale_frames
)
from src.time_series import (
    run_adf_test,
    get_seasonal_decomposition,
    compute_acf_pacf,
    frequency_choices,
    season_length,
    season_type,
    FREQUENCY_LABELS
)
from src.model_pipeline import suggest_features
from src import infer
from src import time_profile as tp
from src.ui import (assistant_page, budget_page, business_page, chart_finder_page, facts, kaggle_page, model_page, monitoring_page, quality_page, report_page, sarimax_page, stats_page, text_page,
                    time_charts)
from src.ui.lazy_tabs import lazy_tabs

# -----------------------------------------------------------------------------
# App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Enterprise Data Profiling & EDA Suite", layout="wide")
ft.apply_ft_theme()
ft.close_all()  # free figures rendered on the previous rerun
st.title("⚡ Enterprise Data Profiling & Exploratory Analysis Suite")

DATA_DIR = "data"
files = [f for f in os.listdir(DATA_DIR) if f.endswith(('.csv', '.xlsx', '.parquet'))] if os.path.exists(DATA_DIR) else []

# -----------------------------------------------------------------------------
# Sidebar: Data Management & Cache Control
# -----------------------------------------------------------------------------
st.sidebar.header("📁 Data Management")
selected_file = st.sidebar.selectbox("Select Dataset from /data", files, key="select_dataset_sidebar",
    help=tip("select_dataset_sidebar")) if files else None
uploaded_file = st.sidebar.file_uploader("Or Upload New Dataset", type=["csv", "xlsx", "parquet"], key="uploader_sidebar",
    help=tip("uploader_sidebar"))

st.sidebar.divider()

if st.sidebar.button("🧹 Clear Parquet Cache", key="btn_clear_cache"):
    for cache_dir in (os.path.join("data", "cache"), os.path.join("data", "uploads", "cache")):
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
    st.rerun()

st.sidebar.caption("📐 Which chart fits? Open **Chart Finder** in PART II.")

active_file_path = None
if uploaded_file:
    active_file_path = monitoring_page.save_upload(uploaded_file)
elif selected_file:
    active_file_path = os.path.join("data", selected_file)

# -----------------------------------------------------------------------------
# Main Application Execution
# -----------------------------------------------------------------------------
if active_file_path:
    # Load and process data
    df_clean, df_exceptions, dup_count = run_cleaning_pipeline(active_file_path)
    if dup_count and st.sidebar.checkbox(
            f"Remove {dup_count:,} repeated rows", value=False, key="chk_drop_duplicates",
            help="These rows are equal to an earlier row in every column. That can be an error in the file, but also "
                 "two real sales or two people, so they are kept unless you remove them."):
        df_clean = df_clean.drop_duplicates()
    st.sidebar.success(f"Loaded {len(df_clean):,} rows" + (f" ({dup_count:,} are repeats)" if dup_count else ""))

    # Identifiers and years come last, so the first choice in each list is something that can be measured
    num_cols = facts.measures(df_clean)
    cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns.tolist()

    # Automatiskt detekter binære målkolonner (f.eks. 0/1 verdier) og lav-kardinalitets variabler
    binary_target_cols = [col for col in num_cols if set(df_clean[col].dropna().unique()).issubset({0, 1, 0.0, 1.0})]
    low_card_num_cols = [col for col in num_cols if df_clean[col].nunique() <= 5 and col not in binary_target_cols]

    # Kombinert kategoriliste som inkluderer 0/1 målvariabler i Hue / Gruppering
    hue_options = list(dict.fromkeys(cat_cols + binary_target_cols + low_card_num_cols))
    group_options = list(dict.fromkeys(hue_options + df_clean.columns.tolist()))

    class_cols = facts.class_targets(df_clean)      # columns that can be predicted as classes

    # Major Sections Navigation
    main_section = st.radio(
        "📌 Select Workflow Phase",
        [
            "PART I: Data QA & Profiling",
            "PART II: Exploratory Data Analysis (EDA)",
            "PART III: Machine Learning Suite",
            "PART IV: Natural Language Processing (NLP)",
            "PART V: Time Series & Forecasting",
            "PART VI: Monitoring & Audit",
            "PART VII: Kaggle Competitions",
            "PART VIII: AI Assistant",
            "PART IX: Statistics",
            "PART X: Data Model",
            "PART XI: Business Analysis",
            "PART XII: Report"
        ],
        horizontal=True,
        key="main_workflow_phase", help=tip("main_workflow_phase")
    )
    st.caption("Vanlig rekkefølge: X koble filene → I sjekk kvaliteten → II bli kjent med dataene → XI finn hva som flyttet tallene → "
               "III, V eller IX modell, prognose eller test → XII rapport.")

    st.divider()

    # =========================================================================
    # PART I: DATA QA & PROFILING
    # (Based on MachineLearningPart1QAProfiling.pdf)
    # =========================================================================
    if main_section == "PART I: Data QA & Profiling":
        tab_qa, tab_uni, tab_multi, tab_time = lazy_tabs("part1_tab", {
            "1️⃣ Preliminary Data QA": ("radio_qa_",),
            "2️⃣ Univariate Profiling": ("radio_uni_", "select_uni_"),
            "3️⃣ Multivariate Profiling": ("select_multi_", "radio_multi_", "select_scatter_", "mselect_pair_",
                                          "select_pair_", "chk_format_binary_"),
            "4️⃣ Time Profile": ("tp_",)
        }, active_file_path)

        if tab_time.open:
            with tab_time:
                time_charts.render_profile(df_clean, num_cols)

        # ---------------------------------------------------------------------
        # 1. Preliminary Data QA
        # -------------------------------------------------------------------- summit
        if tab_qa.open:
            with tab_qa:
                st.subheader("1. Preliminary Data QA (Quality Assurance)", help=tip("H: 1. Preliminary Data QA"))
            
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Rows", len(df_clean), help=tip("Rader"))
                col2.metric("Total Columns", len(df_clean.columns), help=tip("Kolonner"))
                col3.metric("Numeric Fields", len(num_cols), help=tip("Numerisk"))
                col4.metric("Categorical/Text Fields", len(cat_cols), help=tip("Kategorisk"))

                st.markdown("### Data Quality & Schema Health", help=tip("Manglende verdier"))
                qa_summary = []
                for col in df_clean.columns:
                    qa_summary.append({
                        "Column": col,
                        "Data Type": str(df_clean[col].dtype),
                        "Null Count": int(df_clean[col].isna().sum()),
                        "Null %": f"{(df_clean[col].isna().mean() * 100):.1f}%",
                        "Unique Values": int(df_clean[col].nunique()),
                        "Sample Value": str(df_clean[col].dropna().iloc[0]) if not df_clean[col].dropna().empty else "N/A"
                    })
                st.dataframe(pd.DataFrame(qa_summary), use_container_width=True)

                quality_page.render(df_clean)

                # 📊 Pandas describe() Summary Statistics, Skewness & Kurtosis
                st.divider()
                st.markdown("### 📈 Deskriptiv Statistikk, Skjevhet (Skewness) & Kurtose (Kurtosis)", help=tip("Skjevhet"))
                desc_mode = st.radio(
                    "Velg datasettomfang for df.describe()",
                    ["Numeriske variabler (Standard + Skew & Kurtosis)", "Alle variabler (include='all')"],
                    horizontal=True,
                    key="radio_qa_describe_mode", help=tip("radio_qa_describe_mode")
                )
                if desc_mode == "Numeriske variabler (Standard + Skew & Kurtosis)":
                    if num_cols:
                        desc_df = df_clean[num_cols].describe()
                        skew_s = df_clean[num_cols].skew()
                        kurt_s = df_clean[num_cols].kurtosis()
                        skew_df = pd.Series(skew_s, name='skewness').to_frame().T
                        kurt_df = pd.Series(kurt_s, name='kurtosis').to_frame().T
                        desc_extended = pd.concat([desc_df, skew_df, kurt_df])
                        st.dataframe(desc_extended, use_container_width=True)
                        st.caption("""💡 **Forklaring på formmål:**
- **Skjevhet (Skewness):** > 0 indikerer høyre-skjevhet (lang høyre hale), < 0 indikerer venstre-skjevhet.
- **Kurtose (Kurtosis):** Høy verdi indikerer tung-halede distribusjoner med flere uteliggere (outliers) enn en normalfordeling.""")

                        # Visualisering av Skjevhet og Kurtose med fargekoding
                        st.markdown("#### 📊 Visualisering av Skjevhet (Skewness) og Kurtose (Kurtosis)", help=tip("Kurtose"))
                        n_skewed = int((skew_s.abs() > 1).sum())
                        fig_sk = ft.severity_barh_pair(
                            skew_s, kurt_s,
                            "Skewness (red: |x| > 1, orange: > 0.5)",
                            "Excess kurtosis (red: |x| > 3, orange: > 1)",
                            left_thr=(0.5, 1), right_thr=(1, 3),
                            suptitle=f"{n_skewed} of {len(num_cols)} numeric columns are highly skewed",
                            subtitle="Deviation from a symmetric, normal-tailed distribution (0 = normal)"
                        )
                        st.pyplot(fig_sk)
                    else:
                        st.warning("Ingen numeriske kolonner funnet i dette datasettet.")
                else:
                    st.dataframe(df_clean.describe(include='all').astype(str), use_container_width=True)

                # Markdown & PDF Quality Report Generators
                st.divider()
                st.write("### 📜 Data Quality Report & Audit Checklist Generator")
                markdown_report = generate_data_quality_report(df_clean, os.path.basename(active_file_path), dup_count)

                with st.expander("👁️ Forhåndsvis Datakvalitetsrapport"):
                    st.markdown(markdown_report)

                col_dl1, col_dl2 = st.columns(2)
                report_filename_md = f"{os.path.splitext(os.path.basename(active_file_path))[0]}_data_quality_report.md"
                col_dl1.download_button(
                    label="📥 Last ned Datakvalitetsrapport (.md)",
                    data=markdown_report,
                    file_name=report_filename_md,
                    mime="text/markdown",
                    use_container_width=True,
                    key="btn_download_qa_md"
                )

                try:
                    pdf_buffer = generate_executive_pdf_report_bytes(df_clean, os.path.basename(active_file_path), dup_count)
                    report_filename_pdf = f"{os.path.splitext(os.path.basename(active_file_path))[0]}_executive_audit_report.pdf"
                    col_dl2.download_button(
                        label="📄 Last ned Executive Audit PDF (.pdf)",
                        data=pdf_buffer,
                        file_name=report_filename_pdf,
                        mime="application/pdf",
                        use_container_width=True,
                        key="btn_download_qa_pdf"
                    )
                except Exception as e:
                    col_dl2.error(f"Kunne ikke generere PDF: {e}")

                st.divider()
                st.write("### Raw Data Preview")
                st.dataframe(df_clean.head(25), use_container_width=True)

        # ---------------------------------------------------------------------
        # 2. Univariate Profiling
        # ---------------------------------------------------------------------
        if tab_uni.open:
            with tab_uni:
                st.subheader("2. Univariate Profiling (Single Variable Distributions)", help=tip("H: 2. Univariate"))
            
                sub_type = st.radio("Select Column Type to Profile", ["Numeric Variables", "Categorical Variables"], horizontal=True, key="radio_uni_type",
                    help=tip("radio_uni_type"))
                if sub_type == "Numeric Variables":
                    if not num_cols:
                        st.warning("No numeric columns available for univariate profiling.")
                    else:
                        selected_num = st.selectbox("Select Numeric Variable", num_cols, key="select_uni_num",
                            help=tip("select_uni_num"))
                        valid_data = df_clean[selected_num].dropna()
                    
                        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
                        col_m1.metric("Mean", f"{valid_data.mean():.2f}", help=tip("Snitt"))
                        col_m2.metric("Std Dev", f"{valid_data.std():.2f}", help=tip("Standardavvik"))
                        col_m3.metric("Min", f"{valid_data.min():.2f}", help=tip("Minimum"))
                        col_m4.metric("Median (Q2)", f"{valid_data.median():.2f}", help=tip("Median"))
                        col_m5.metric("Max", f"{valid_data.max():.2f}", help=tip("Maksimum"))

                        chart_choice = st.radio(
                            "Distribution Plot Type",
                            ["Histogram", "Box Plot", "Violin Plot", "Cumulative (ECDF)"],
                            horizontal=True, key="radio_uni_plot",
                            help="FT Visual Vocabulary · Distribution: histogram for shape, box plot for outliers, "
                                 "violin for shape + quartiles, ECDF for percentile thresholds."
                        )
                        skew_v = valid_data.skew() if len(valid_data) > 2 else 0.0
                        shape = "right-skewed" if skew_v > 0.5 else "left-skewed" if skew_v < -0.5 else "roughly symmetric"
                        fig = ft.distribution_plot(
                            valid_data, kind=chart_choice,
                            title=f"{selected_num} is {shape}" if chart_choice == "Histogram" else None,
                            subtitle=f"n = {len(valid_data):,} non-missing values · skewness {skew_v:+.2f}",
                            xlabel=selected_num
                        )
                        st.pyplot(fig)

                else:
                    if not cat_cols:
                        st.warning("No categorical columns available.")
                    else:
                        selected_cat = st.selectbox("Select Categorical Variable", cat_cols, key="select_uni_cat",
                            help=tip("select_uni_cat"))
                        st.markdown("### Frequency Counts", help=tip("H: Frequency Counts"))
                        vc = df_clean[selected_cat].value_counts()
                        st.dataframe(vc.reset_index())

                        top_share = vc.iloc[0] / vc.sum() if len(vc) else 0
                        fig = ft.ranked_barh(
                            vc, title=f"“{vc.index[0]}” accounts for {top_share:.0%} of records" if len(vc) else selected_cat,
                            subtitle=f"Record count per category, top 15 of {len(vc):,} · {selected_cat}",
                            xlabel="Records", fmt="{:,.0f}", top_n=15
                        )
                        st.pyplot(fig)

        # ---------------------------------------------------------------------
        # 3. Multivariate Profiling & Seaborn Pair Plots
        # ---------------------------------------------------------------------
        if tab_multi.open:
            with tab_multi:
                st.subheader("3. Multivariate Profiling (Multi-Variable Relationships)", help=tip("Korrelasjon"))
            
                multi_mode = st.selectbox(
                    "Analysis Type",
                    ["Correlation Matrix", "Grouped Box / Violin Plot", "Scatter Plot", "Seaborn Pair Plot"],
                    key="select_multi_mode", help=tip("select_multi_mode")
                )

                if multi_mode == "Correlation Matrix":
                    if len(num_cols) < 2:
                        st.warning("Requires at least 2 numeric columns.")
                    else:
                        corr = df_clean[num_cols].corr()
                        st.pyplot(ft.correlation_heatmap(corr))

                elif multi_mode == "Grouped Box / Violin Plot":
                    if not num_cols or not cat_cols:
                        st.warning("Requires at least 1 numeric and 1 categorical column.")
                    else:
                        num_v = st.selectbox("Numeric Value Column", num_cols, key="select_multi_box_num",
                            help=tip("select_multi_box_num"))
                        cat_v = st.selectbox("Category Column (X-Axis)", hue_options if hue_options else cat_cols, key="select_multi_box_cat",
                            help=tip("select_multi_box_cat"))
                        plot_kind = st.radio("Type", ["Boxplot", "Violin Plot"], horizontal=True, key="radio_multi_box_kind",
                            help=tip("radio_multi_box_kind"))
                    
                        st.pyplot(ft.grouped_distribution(df_clean, cat_v, num_v, kind=plot_kind))

                elif multi_mode == "Scatter Plot":
                    if len(num_cols) < 2:
                        st.warning("Requires at least 2 numeric columns.")
                    else:
                        x_v = st.selectbox("X-Axis Variable", num_cols, index=0, key="select_scatter_x", help=tip("select_scatter_x"))
                        y_v = st.selectbox("Y-Axis Variable", num_cols, index=min(1, len(num_cols)-1), key="select_scatter_y",
                            help=tip("select_scatter_y"))
                        hue_v = st.selectbox("Hue (Color Grouping)", [None] + hue_options, key="select_scatter_hue",
                            help=tip("select_scatter_hue"))
                        st.caption("FT Visual Vocabulary · Correlation. Hue is capped at 4 colours (3 largest groups + 'Other'); "
                                   "without hue, > 5,000 points switch to a density hexbin.")
                        st.pyplot(ft.scatter_relationship(df_clean, x_v, y_v, hue=hue_v))

                elif multi_mode == "Seaborn Pair Plot":
                    if len(num_cols) < 2:
                        st.warning("Seaborn Pair Plot krever minst 2 numeriske kolonner.")
                    else:
                        st.markdown("**Seaborn Pair Plot** viser parvise relasjoner og distribusjoner for valgte numeriske variabler (Ref: *FT Visual Guide / Multivariate Profiling*).")
                        col_pp1, col_pp2 = st.columns(2)
                        selected_pair_cols = col_pp1.multiselect(
                            "Velg variabler som skal inkluderes (2-6 anbefales)",
                            num_cols,
                            default=num_cols[:min(4, len(num_cols))],
                            key="mselect_pair_vars", help=tip("mselect_pair_vars")
                        )
                        pair_hue = col_pp2.selectbox(
                            "Kategorisk gruppering (Hue) [Inkl. 0/1 Målkolonner]",
                            [None] + hue_options,
                            key="select_pair_hue", help=tip("select_pair_hue")
                        )

                        format_binary_hue = st.checkbox(
                            "🏷️ Formater 0/1 som diskrete kategoriske klasser",
                            value=True,
                            help="Konverterer numeriske 0/1 verdier til diskrete streng-kategorier slik at Seaborn fargekoder dem som adskilte klasser.",
                            key="chk_format_binary_hue"
                        )

                        if len(selected_pair_cols) < 2:
                            st.warning("Velg minst 2 variabler for å generere Pair Plot.")
                        else:
                            with st.spinner("Genererer Seaborn Pair Plot..."):
                                try:
                                    df_pair_plot = df_clean.copy()
                                    if pair_hue and format_binary_hue:
                                        df_pair_plot[pair_hue] = df_pair_plot[pair_hue].astype(str)

                                    pair_kws = {}
                                    if pair_hue:
                                        pair_kws["palette"] = ft.categorical_palette(df_pair_plot[pair_hue].nunique())
                                    else:
                                        pair_kws["plot_kws"] = {"color": ft.TEAL, "alpha": 0.5, "s": 14}
                                        pair_kws["diag_kws"] = {"color": ft.TEAL}
                                    pair_grid = sns.pairplot(df_pair_plot, vars=selected_pair_cols, hue=pair_hue,
                                                             corner=True, **pair_kws)
                                    pair_grid.figure.suptitle("Pairwise relationships", x=0.01, ha="left",
                                                              fontweight="bold", fontsize=14, y=1.01)
                                    st.pyplot(pair_grid.figure)
                                except Exception as e:
                                    st.error(f"Kunne ikke generere Pair Plot: {e}")

    # =========================================================================
    # PART II: EXPLORATORY DATA ANALYSIS (EDA)
    # (Based on DataScienceinPythonDataPrepEDA-230717-120846.pdf)
    # =========================================================================
    elif main_section == "PART II: Exploratory Data Analysis (EDA)":
        tab_slice, tab_auto, tab_prep, tab_duck, tab_finder = lazy_tabs("part2_tab", {
            "📊 Data Grouping & Aggregations": (),
            "🧩 Interactive & Automated Reports": (),
            "🛠️ Modeling Preparation & Feature Engineering": (),
            "🦆 DuckDB SQL Workspace": (),
            "📐 Chart Finder": ("cf_",)
        }, active_file_path)

        if tab_finder.open:
            with tab_finder:
                chart_finder_page.render(df_clean)

        # ---------------------------------------------------------------------
        # 1. Grouping & Aggregations
        # ---------------------------------------------------------------------
        with tab_slice:
            st.subheader("1. Data Slicing, Grouping & Multi-Aggregations", help=tip("H: 1. Data Slicing"))
            
            group_cols = st.multiselect("Select GroupBy Columns", group_options, key="mselect_group_cols",
                help=tip("mselect_group_cols"))
            target_num_col = st.selectbox("Select Target Numeric Column", num_cols, key="select_group_target",
                help=tip("select_group_target")) if num_cols else None

            if group_cols and target_num_col:
                st.write("### Aggregation Summary Table")
                
                col_agg1, col_agg2 = st.columns([3, 1])
                agg_funcs = col_agg1.multiselect("Select Aggregation Functions", ["mean", "sum", "min", "max", "count", "nunique"], default=["mean", "count", "sum"], key="mselect_agg_funcs",
                    help=tip("mselect_agg_funcs"))
                style_mode = col_agg2.radio("Table Visual Highlight", ["Bar Highlight", "Color Gradient", "Plain Text"], key="radio_agg_style",
                    help=tip("radio_agg_style"))

                if agg_funcs:
                    grouped_df = df_clean.groupby(group_cols)[target_num_col].agg(agg_funcs).reset_index()
                    
                    if style_mode == "Bar Highlight":
                        st.dataframe(grouped_df.style.bar(subset=agg_funcs, color='#6baed6', vmin=0), use_container_width=True)
                    elif style_mode == "Color Gradient":
                        st.dataframe(grouped_df.style.background_gradient(cmap='Blues', subset=agg_funcs), use_container_width=True)
                    else:
                        st.dataframe(grouped_df, use_container_width=True)

                    st.divider()
                    st.write("### 📊 Visual Aggregation Chart")
                    
                    col_ch1, col_ch2 = st.columns([2, 1])
                    chart_type = col_ch2.radio("Graf-type", ["Bar Chart", "Line Trend Chart"], horizontal=True, key="radio_chart_type",
                        help=tip("radio"))

                    if chart_type == "Bar Chart":
                        selected_chart_metric = col_ch1.selectbox("Velg metrikk som skal plottes", agg_funcs, key="select_chart_metric",
                            help=tip("select"))
                        plot_data = grouped_df.copy()
                        if len(group_cols) > 1:
                            plot_data['Group_Label'] = plot_data[group_cols].astype(str).agg(' | '.join, axis=1)
                            x_group_col = 'Group_Label'
                        else:
                            x_group_col = group_cols[0]

                        # FT Ranking: ordered horizontal bars, zero baseline, direct labels
                        metric_label = f"{selected_chart_metric} of {target_num_col}"
                        vals = plot_data.set_index(x_group_col)[selected_chart_metric]
                        top_grp = vals.idxmax() if len(vals) else ""
                        st.pyplot(ft.ranked_barh(
                            vals,
                            title=f"{top_grp} has the highest {metric_label}",
                            subtitle=f"{metric_label.capitalize()} per {', '.join(group_cols)} · top 25 groups, ordered",
                            xlabel=metric_label, fmt="{:,.2f}", top_n=25
                        ))
                    else:
                        # FT Change over time: real time axis, one line per group
                        time_charts.render_trend(df_clean, group_cols, target_num_col)

        # ---------------------------------------------------------------------
        # 2. Interactive & Automated Reports
        # ---------------------------------------------------------------------
        with tab_auto:
            st.subheader("2. Interactive PyGWalker & Automated HTML Profiling")
            
            report_choice = st.radio("Select Tool", ["PyGWalker Drag-and-Drop", "YData Profiling Report", "Sweetviz Report"], horizontal=True, key="radio_auto_report_choice",
                help=tip("radio_auto_report_choice"))

            if report_choice == "PyGWalker Drag-and-Drop":
                if HAS_PYGWALKER:
                    try:
                        renderer = StreamlitRenderer(df_clean, spec_io_mode="r")
                        renderer.explorer()
                    except Exception as e:
                        st.warning(f"PyGWalker Web API Direct mode failed: {e}")
                        st.info("💡 Falling back to PyGWalker Standalone HTML mode...")
                        try:
                            html_code = pyg.to_html(df_clean)
                            st.components.v1.html(html_code, height=850, scrolling=True)
                        except Exception as e2:
                            st.error(f"PyGWalker Standalone mode failed: {e2}")
                else:
                    st.info("PyGWalker er ikke installert i dette miljøet. Installer med `pip install pygwalker`.")

            elif report_choice == "YData Profiling Report":
                os.makedirs("outputs", exist_ok=True)
                ydata_path = "outputs/ydata_report.html"
                
                col_y1, col_y2 = st.columns([1, 4])
                if col_y1.button("🚀 Generate / Refresh Report", key="btn_gen_ydata"):
                    with st.spinner("Genererer YData Profiling HTML-rapport..."):
                        try:
                            generate_ydata_report(df_clean, ydata_path)
                            st.success("YData rapport generert!")
                        except Exception as e:
                            st.error(f"Feil ved generering av YData-rapport: {e}")

                if os.path.exists(ydata_path):
                    with open(ydata_path, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    
                    st.download_button(
                        label="📥 Download YData Report (.html)",
                        data=html_content,
                        file_name=f"{os.path.splitext(os.path.basename(active_file_path))[0]}_ydata_report.html",
                        mime="text/html",
                        key="dl_ydata_html"
                    )
                    st.components.v1.html(html_content, height=850, scrolling=True)

            elif report_choice == "Sweetviz Report":
                os.makedirs("outputs", exist_ok=True)
                sweetviz_path = "outputs/sweetviz_report.html"
                
                col_s1, col_s2 = st.columns([1, 4])
                if col_s1.button("🚀 Generate / Refresh Report", key="btn_gen_sweetviz"):
                    with st.spinner("Genererer Sweetviz HTML-rapport..."):
                        try:
                            generate_sweetviz_report(df_clean, sweetviz_path)
                            st.success("Sweetviz rapport generert!")
                        except Exception as e:
                            st.error(f"Feil ved generering av Sweetviz-rapport: {e}")

                if os.path.exists(sweetviz_path):
                    with open(sweetviz_path, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    
                    st.download_button(
                        label="📥 Download Sweetviz Report (.html)",
                        data=html_content,
                        file_name=f"{os.path.splitext(os.path.basename(active_file_path))[0]}_sweetviz_report.html",
                        mime="text/html",
                        key="dl_sweetviz_html"
                    )
                    st.components.v1.html(html_content, height=850, scrolling=True)

        # ---------------------------------------------------------------------
        # 3. Modeling Preparation & Feature Engineering
        # ---------------------------------------------------------------------
        with tab_prep:
            st.subheader("3. Preparing Data for Machine Learning Models")
            
            st.markdown("""
            **Key Modeling Requirements (Ref: Data Prep & EDA Guide):**
            - **Target & Feature Isolation**: Define Target ($y$) and Feature variables ($X$).
            - **Non-null values**: Identify and resolve missing entries.
            - **Numeric encoding**: Convert text/categories into numeric inputs (One-Hot Encoding).
            - **Feature Scaling**: Standardize or normalize continuous variables.
            - **Train / Validation / Test Split**: Divide data into training, validation, and test sets.
            """)

            prep_mode = st.radio(
                "Prep & Audit Tool",
                ["Variance Analysis", "Isolation Forest Outliers", "Benford's Law Test"],
                horizontal=True,
                key="radio_prep_audit_mode", help=tip("radio_prep_audit_mode")
            )

            if prep_mode == "Variance Analysis":
                if len(num_cols) >= 2:
                    col1, col2 = st.columns(2)
                    pair = facts.budget_columns(df_clean) or {"budget": num_cols[0], "actual": num_cols[1]}
                    b_col = col1.selectbox("Budget Column", num_cols, index=num_cols.index(pair["budget"]), key="select_audit_budget",
                        help=tip("select_audit_budget"))
                    a_col = col2.selectbox("Actual Column", num_cols, index=num_cols.index(pair["actual"]), key="select_audit_actual",
                        help=tip("select_audit_actual"))
                    res_df = calculate_variances(df_clean, b_col, a_col)
                    st.dataframe(res_df[['variance', 'variance_pct', 'status', 'exception_flag']].head(20))

                    # FT Deviation: diverging bars around the zero baseline
                    col_v1, col_v2 = st.columns(2)
                    label_opts = ["(row index)"] + [c for c in df_clean.columns if c not in (b_col, a_col)]
                    var_label = col_v1.selectbox("Label / group column", label_opts, key="select_var_label",
                        help=tip("select_var_label"))
                    var_view = col_v2.radio("Chart", ["Diverging bars (top 20 rows/groups)", "Waterfall (net variance by group)"],
                                            horizontal=False, key="radio_var_view", help=tip("radio_var_view"))
                    if var_label == "(row index)":
                        var_series = res_df['variance']
                    elif res_df[var_label].nunique() < len(res_df):
                        var_series = res_df.groupby(res_df[var_label].astype(str))['variance'].sum()
                    else:
                        var_series = res_df.set_index(res_df[var_label].astype(str))['variance']
                    n_exc = int(res_df['exception_flag'].sum())
                    net = float(res_df['variance'].sum())
                    net_word = "over" if net > 0 else "under"
                    if var_view.startswith("Diverging"):
                        st.pyplot(ft.diverging_barh(
                            var_series,
                            title=f"Net {abs(net):,.0f} {net_word} budget; {n_exc:,} rows beyond ±15%",
                            subtitle=f"Variance = {a_col} − {b_col} · red = over budget (unfavourable), green = under · largest 20 by |variance|",
                            xlabel="Variance", fmt="{:+,.0f}", positive_is_good=False
                        ))
                    else:
                        wf = var_series.reindex(var_series.abs().sort_values(ascending=False).index)
                        if len(wf) > 12:
                            wf = pd.concat([wf.iloc[:11], pd.Series({"All other": wf.iloc[11:].sum()})])
                        st.pyplot(ft.waterfall_chart(
                            wf,
                            title=f"Net variance: {net:+,.0f} ({net_word} budget)",
                            subtitle=f"Contribution per {var_label}, largest first · red = over budget, green = under",
                            positive_is_good=False
                        ))
                else:
                    st.warning("Requires at least 2 numeric columns.")

            elif prep_mode == "Isolation Forest Outliers":
                if num_cols:
                    scored_df = run_isolation_forest(df_clean, num_cols)
                    n_anom = int(scored_df['is_anomaly'].sum())
                    st.write("Top Anomaly Candidates (Ranked by Isolation Forest):")
                    st.dataframe(scored_df.head(10))
                    if len(num_cols) >= 2:
                        col_if1, col_if2 = st.columns(2)
                        if_x = col_if1.selectbox("X-axis", num_cols, index=0, key="select_if_x", help=tip("select_if_x"))
                        if_y = col_if2.selectbox("Y-axis", num_cols, index=1, key="select_if_y", help=tip("select_if_y"))
                        plot_if = scored_df.copy()
                        plot_if['Flag'] = np.where(plot_if['is_anomaly'], 'Anomaly', 'Normal')
                        fig_if = ft.scatter_relationship(
                            plot_if, if_x, if_y, hue='Flag', trend=False,
                            title=f"{n_anom:,} records flagged as anomalies ({n_anom / max(len(plot_if), 1):.1%})",
                            subtitle=f"Isolation Forest on {len(num_cols)} numeric columns, contamination 5%",
                            palette={'Normal': ft.REFERENCE, 'Anomaly': ft.NEGATIVE}
                        )
                        st.pyplot(fig_if)

            elif prep_mode == "Benford's Law Test":
                if num_cols:
                    target = st.selectbox("Select Amount Column", num_cols, key="select_benford_target",
                        help=tip("select_benford_target"))
                    mad, counts, expected = benford_first_digit_test(df_clean[target])
                    # Nigrini (2012) first-digit MAD conformity bands
                    if mad < 0.006:
                        conformity = "Close conformity"
                    elif mad < 0.012:
                        conformity = "Acceptable conformity"
                    elif mad < 0.015:
                        conformity = "Marginal conformity"
                    else:
                        conformity = "Nonconformity"
                    col_bf1, col_bf2 = st.columns(2)
                    col_bf1.metric("Mean Absolute Deviation (MAD)", f"{mad:.4f}", help=tip("MAD (Benford)"))
                    col_bf2.metric("Conformity (Nigrini)", conformity, help=tip("Benfords lov"))
                    # FT Magnitude: observed columns vs expected reference markers
                    dev = (counts - expected)
                    worst = int(dev.abs().idxmax())
                    st.pyplot(ft.column_chart(
                        counts * 100,
                        title=f"{conformity}: digit {worst} deviates most ({dev[worst] * 100:+.1f} pp)",
                        subtitle=f"First-digit frequency of {target} (%) · bars = observed, black ticks = Benford expected",
                        ylabel="Share of values (%)", reference=expected * 100,
                        reference_label="Benford expected",
                        colors=[ft.NEGATIVE if abs(d) > 0.02 else ft.TEAL for d in dev.values]
                    ))

            # -----------------------------------------------------------------
            # Interactive Feature Engineering & Train/Test Split
            # -----------------------------------------------------------------
            st.divider()
            st.markdown("### ⚙️ Interactive Feature Engineering & Data Splitting", help=tip("H: ⚙️ Interactive Feature"))

            # 0. Target (y) and Feature (X) Selection
            st.write("#### 🎯 0. Target (y) & Feature (X) Selection")
            col_target, col_feats = st.columns([1, 2])

            all_cols_list = df_clean.columns.tolist()
            default_y_idx = 0
            if class_cols:
                default_y_idx = all_cols_list.index(class_cols[0])

            target_col = col_target.selectbox(
                "Select Target Variable (y)",
                [None] + all_cols_list,
                index=default_y_idx + 1 if all_cols_list else 0,
                key="select_target_y", help=tip("Målkolonne")
            )

            available_x_cols = [c for c in all_cols_list if c != target_col]
            feature_cols = col_feats.multiselect(
                "Select Feature Columns (X)",
                available_x_cols,
                default=available_x_cols,
                key="mselect_feature_cols_x", help=tip("Forklaringsvariabel")
            )

            if not feature_cols:
                st.warning("Velg minst 1 feature-kolonne (X) for å bygge ML-matrisen.")
                df_x = pd.DataFrame()
            else:
                df_x = df_clean[feature_cols].copy()

            df_y = df_clean[target_col].copy() if target_col else None

            # Initialize session state for custom feature engineering
            if 'custom_features' not in st.session_state:
                st.session_state.custom_features = []

            # Advanced Feature Engineering Toolbox Expander
            with st.expander("🧪 Advanced Feature Engineering Toolbox (Math, Curves, Dates, Group Aggregations, Mappings)", expanded=True):
                st.write("Create custom mathematical, non-linear, group-aggregated, date-time, and mapped features before modeling.")
                
                tab_fe_math, tab_fe_curve, tab_fe_date, tab_fe_group, tab_fe_map = st.tabs([
                    "📐 Math Calculations",
                    "📈 Non-Linear & Curves",
                    "📅 Date / Time Calculations",
                    "📊 Group Aggregations",
                    "🔠 Category Mappings"
                ])

                num_cols_fe = df_x.select_dtypes(include=['number']).columns.tolist()
                cat_cols_fe = df_x.select_dtypes(include=['object', 'category']).columns.tolist() + [c for c in all_cols_list if c in cat_cols or c in binary_target_cols or c in low_card_num_cols]
                cat_cols_fe = list(dict.fromkeys(cat_cols_fe))
                date_cols_fe = infer.date_columns(df_clean)

                with tab_fe_math:
                    st.write("##### 📐 Mathematical Calculations Between Features")
                    if len(num_cols_fe) >= 2:
                        cm1, cm2, cm3 = st.columns(3)
                        m_col1 = cm1.selectbox("Column A", num_cols_fe, index=0, key="fe_m_col1", help=tip("e_m_col1"))
                        m_col2 = cm2.selectbox("Column B", num_cols_fe, index=min(1, len(num_cols_fe)-1), key="fe_m_col2",
                            help=tip("e_m_col2"))
                        m_op = cm3.selectbox("Operation", ["Add (+)", "Subtract (-)", "Multiply (*)", "Ratio / Division (/)"], key="fe_m_op",
                            help=tip("e_m_op"))
                        
                        custom_m_name = st.text_input("Custom New Column Name (Optional)", key="fe_m_custom_name",
                            help=tip("e_m_custom_name"))
                        if st.button("➕ Generate Math Feature", key="btn_add_math_feat"):
                            st.session_state.custom_features.append({
                                'type': 'math',
                                'col1': m_col1,
                                'col2': m_col2,
                                'op': m_op,
                                'new_name': custom_m_name.strip() if custom_m_name.strip() else None
                            })
                            st.success(f"Added Math Feature calculation: {m_col1} {m_op} {m_col2}")
                            st.rerun()
                    else:
                        st.info("Requires at least 2 numeric feature columns.")

                with tab_fe_curve:
                    st.write("##### 📈 Non-Linear & Curve Transformations")
                    if num_cols_fe:
                        cc1, cc2 = st.columns(2)
                        c_col = cc1.selectbox("Select Numeric Column", num_cols_fe, key="fe_c_col", help=tip("e_c_col"))
                        c_type = cc2.selectbox("Curve / Transform Type", ["Log (log1p)", "Square Root (sqrt)", "Square (x^2)", "Cube (x^3)", "Sigmoid (S-Curve)"], key="fe_c_type",
                            help=tip("e_c_type"))
                        
                        custom_c_name = st.text_input("Custom Column Name (Optional)", key="fe_c_custom_name",
                            help=tip("e_c_custom_name"))
                        if st.button("⚡ Apply Curve Transformation", key="btn_add_curve_feat"):
                            st.session_state.custom_features.append({
                                'type': 'curve',
                                'col': c_col,
                                'transform': c_type,
                                'new_name': custom_c_name.strip() if custom_c_name.strip() else None
                            })
                            st.success(f"Added Curve transformation: {c_type} on {c_col}")
                            st.rerun()
                    else:
                        st.info("Requires at least 1 numeric feature column.")

                with tab_fe_date:
                    st.write("##### 📅 Date / Time Feature Extraction")
                    if date_cols_fe:
                        d_col_sel = st.selectbox("Select Date/Time Column", date_cols_fe, key="fe_d_col_sel", help=tip("e_d_col_sel"))
                        if st.button("🗓️ Extract Date/Time Features", key="btn_add_date_feat"):
                            st.session_state.custom_features.append({
                                'type': 'date',
                                'col': d_col_sel
                            })
                            st.success(f"Extracted Date/Time features from {d_col_sel}")
                            st.rerun()
                    else:
                        st.info("No explicit date/time columns detected in dataset.")

                with tab_fe_group:
                    st.write("##### 📊 Group Aggregation Features (e.g. Mean per Category)")
                    if cat_cols_fe and num_cols_fe:
                        gc1, gc2, gc3 = st.columns(3)
                        g_group_col = gc1.selectbox("Group By Column (Category)", cat_cols_fe, key="fe_g_group_col",
                            help=tip("e_g_group_col"))
                        g_num_col = gc2.selectbox("Value Column (Numeric)", num_cols_fe, key="fe_g_num_col", help=tip("e_g_num_col"))
                        g_agg_func = gc3.selectbox("Aggregation Function", ["mean", "sum", "std", "min", "max"], key="fe_g_agg_func",
                            help=tip("e_g_agg_func"))
                        g_include_diff = st.checkbox("Include Difference from Group Aggregation (val - group_agg)", value=True, key="fe_g_inc_diff",
                            help=tip("e_g_inc_diff"))

                        if st.button("🧩 Generate Group Feature", key="btn_add_group_feat"):
                            st.session_state.custom_features.append({
                                'type': 'group',
                                'group_col': g_group_col,
                                'num_col': g_num_col,
                                'agg_func': g_agg_func,
                                'include_diff': g_include_diff
                            })
                            st.success(f"Added Group feature: {g_agg_func} of {g_num_col} by {g_group_col}")
                            st.rerun()
                    else:
                        st.info("Requires at least 1 categorical and 1 numeric column.")

                with tab_fe_map:
                    st.write("##### 🔠 Category Mapping & Encoding")
                    if cat_cols_fe:
                        mc1, mc2 = st.columns(2)
                        m_cat_col = mc1.selectbox("Select Categorical Column", cat_cols_fe, key="fe_m_cat_col",
                            help=tip("e_m_cat_col"))
                        m_strategy = mc2.selectbox("Mapping Strategy", ["Frequency Encoding", "Ordinal Frequency Rank", "Target / Mean Encoding"], key="fe_m_strategy",
                            help=tip("e_m_strategy"))

                        if st.button("🏷️ Apply Category Mapping", key="btn_add_map_feat"):
                            st.session_state.custom_features.append({
                                'type': 'map',
                                'cat_col': m_cat_col,
                                'strategy': m_strategy,
                                'target_col': target_col
                            })
                            st.success(f"Applied Category Mapping: {m_strategy} on {m_cat_col}")
                            st.rerun()
                    else:
                        st.info("No categorical columns available.")

                # Display active engineered features and reset button
                if st.session_state.custom_features:
                    st.divider()
                    st.write(f"**Active Custom Engineered Features ({len(st.session_state.custom_features)}):**")
                    for idx, feat_spec in enumerate(st.session_state.custom_features):
                        st.caption(f"🔹 **Feature {idx+1}:** {feat_spec}")
                    
                    if st.button("🧹 Clear All Custom Features", key="btn_clear_custom_feats"):
                        st.session_state.custom_features = []
                        st.rerun()

            # Apply stored custom features to df_x
            if st.session_state.custom_features and not df_x.empty:
                temp_df = df_clean.copy()
                for feat_spec in st.session_state.custom_features:
                    try:
                        ftype = feat_spec.get('type')
                        if ftype == 'math':
                            temp_df, new_col = apply_math_calculation(temp_df, feat_spec['col1'], feat_spec['col2'], feat_spec['op'], feat_spec['new_name'])
                            df_x[new_col] = temp_df[new_col]
                        elif ftype == 'curve':
                            temp_df, new_col = apply_curve_transformation(temp_df, feat_spec['col'], feat_spec['transform'], feat_spec['new_name'])
                            df_x[new_col] = temp_df[new_col]
                        elif ftype == 'date':
                            temp_df, new_cols = apply_datetime_features(temp_df, feat_spec['col'])
                            for nc in new_cols:
                                df_x[nc] = temp_df[nc]
                        elif ftype == 'group':
                            temp_df, new_cols = apply_group_aggregation_features(temp_df, feat_spec['group_col'], feat_spec['num_col'], feat_spec['agg_func'], feat_spec['include_diff'])
                            for nc in new_cols:
                                df_x[nc] = temp_df[nc]
                        elif ftype == 'map':
                            temp_df, new_col = apply_category_mapping(temp_df, feat_spec['cat_col'], feat_spec['strategy'], feat_spec.get('target_col'))
                            df_x[new_col] = temp_df[new_col]
                    except Exception as e_fe:
                        st.warning(f"Error applying feature transformation {feat_spec}: {e_fe}")

            st.divider()
            col_fe1, col_fe2 = st.columns(2)

            with col_fe1:
                st.markdown("#### 1. Categorical Encoding (X matrix)", help=tip("One-hot"))
                apply_ohe = st.checkbox("Apply One-Hot Encoding (pd.get_dummies)", value=False, key="chk_ohe", help=tip("One-hot"))
                cat_cols_in_x = df_x.select_dtypes(include=['object', 'category']).columns.tolist()
                if apply_ohe and cat_cols_in_x:
                    cols_to_encode = st.multiselect("Select Categorical Columns to Encode", cat_cols_in_x, default=cat_cols_in_x, key="mselect_ohe_cols",
                        help=tip("mselect_ohe_cols"))
                    
                    enable_top_n = st.checkbox("🧹 Begrens til Topp-N kategorier (Rare Category Grouping)", value=False, help="Slår sammen sjeldne kategorier utenom Topp-N til 'Other' for å unngå eksplosjon i antall kolonner og redusere støy.", key="chk_top_n")
                    if enable_top_n:
                        top_n_val = st.slider("Maks antall kategorier per felt (Topp N)", min_value=2, max_value=30, value=10, step=1, key="slider_top_n",
                            help=tip("slider_top_n"))
                        for c in cols_to_encode:
                            top_cats = df_x[c].value_counts().nlargest(top_n_val).index
                            df_x[c] = np.where(df_x[c].isin(top_cats), df_x[c].astype(str), 'Other')
                        st.caption(f"ℹ️ Sjeldne verdier utenom Topp-{top_n_val} ble slått sammen til 'Other'.")
                    
                    if cols_to_encode:
                        df_x = pd.get_dummies(df_x, columns=cols_to_encode, drop_first=True)
                        st.caption(f"✅ Enkodet {len(cols_to_encode)} kategoriske felt i X (Totalt {df_x.shape[1]} kolonner i X).")

            with col_fe2:
                st.markdown("#### 2. Feature Scaling (X matrix)", help=tip("Skalering"))
                cols_to_scale = []
                scaling_choice = st.selectbox("Select Scaling Method", ["None", "StandardScaler (Z-score)", "MinMaxScaler (0-1)"], key="select_scaling_method",
                    help=tip("select_scaling_method"))

                num_cols_in_x = df_x.select_dtypes(include=['number']).columns.tolist()
                if scaling_choice != "None" and num_cols_in_x:
                    cols_to_scale = st.multiselect("Select Numeric Columns to Scale", num_cols_in_x, default=num_cols_in_x, key="mselect_scale_cols",
                        help=tip("Skalering"))
                    if cols_to_scale:
                        st.caption(f"✅ {scaling_choice} brukes på {len(cols_to_scale)} numeriske felt i X, etter splitten og tilpasset kun på treningsdata.")

            # Combine X and y for ML preview
            if df_y is not None and not df_x.empty:
                df_ml = df_x.copy()
                df_ml[target_col] = df_y.values
            else:
                df_ml = df_x.copy()

            # -----------------------------------------------------------------
            # Step 3: Train / Validation / Test Split
            # -----------------------------------------------------------------
            st.divider()
            st.markdown("#### ✂️ 3. Data Splitting Strategy (2-Way vs 3-Way Split)", help=tip("Trening og test"))
            enable_split = st.checkbox("Aktiver Data Splitting", value=True, key="chk_enable_split", help=tip("Trening og test"))

            split_mode = "2-Way Split (Train / Test)"
            if enable_split:
                split_mode = st.radio(
                    "Velg oppdelingsstruktur",
                    ["2-Way Split (Train / Test)", "3-Way Split (Train / Validation / Test)"],
                    horizontal=True,
                    key="radio_split_mode", help=tip("radio_split_mode")
                )

            X_train, X_val, X_test = None, None, None
            y_train, y_val, y_test = None, None, None
            train_df, val_df, test_df = None, None, None

            if enable_split and not df_x.empty:
                random_seed = st.number_input("Random State (Seed)", min_value=0, max_value=9999, value=42, key="num_random_seed",
                    help=tip("Tilfeldig frø"))

                if split_mode == "2-Way Split (Train / Test)":
                    col_sp1, _ = st.columns(2)
                    test_ratio = col_sp1.slider("Test Størrelse (%)", min_value=10, max_value=50, value=20, step=5, key="slider_test_ratio_2w",
                        help=tip("slider_test_ratio_2w"))

                    if df_y is not None:
                        X_train, X_test, y_train, y_test = train_test_split(
                            df_x, df_y, test_size=(test_ratio / 100.0), random_state=int(random_seed)
                        )
                        train_df = pd.concat([X_train, y_train], axis=1)
                        test_df = pd.concat([X_test, y_test], axis=1)
                        st.info(f"📊 **2-Way Split Summary:** Totalt {len(df_clean)} rader | **X_train:** {X_train.shape} | **X_test:** {X_test.shape} | **y_train:** {len(y_train)} | **y_test:** {len(y_test)}")
                    else:
                        train_df, test_df = train_test_split(df_x, test_size=(test_ratio / 100.0), random_state=int(random_seed))
                        X_train, X_test = train_df, test_df
                        st.info(f"📊 **2-Way Split Summary (kun X):** Totalt {len(df_clean)} rader | **Train:** {len(train_df)} rader ({100-test_ratio}%) | **Test:** {len(test_df)} rader ({test_ratio}%)")

                else:  # 3-Way Split (Train / Validation / Test)
                    col_3w1, col_3w2 = st.columns(2)
                    val_ratio = col_3w1.slider("Valideringsstørrelse (%)", min_value=10, max_value=30, value=15, step=5, key="slider_val_ratio_3w",
                        help=tip("Validering"))
                    test_ratio = col_3w2.slider("Teststørrelse (%)", min_value=10, max_value=30, value=15, step=5, key="slider_test_ratio_3w",
                        help=tip("slider_test_ratio_3w"))
                    train_ratio = 100 - val_ratio - test_ratio

                    if train_ratio <= 0:
                        st.error("Ugyldig oppdeling! Summen av Validering og Test må være mindre enn 100%.")
                    else:
                        rel_test_val_pct = (val_ratio + test_ratio) / 100.0
                        rel_test_in_temp = test_ratio / (val_ratio + test_ratio)

                        if df_y is not None:
                            X_train, X_temp, y_train, y_temp = train_test_split(
                                df_x, df_y, test_size=rel_test_val_pct, random_state=int(random_seed)
                            )
                            X_val, X_test, y_val, y_test = train_test_split(
                                X_temp, y_temp, test_size=rel_test_in_temp, random_state=int(random_seed)
                            )
                            train_df = pd.concat([X_train, y_train], axis=1)
                            val_df = pd.concat([X_val, y_val], axis=1)
                            test_df = pd.concat([X_test, y_test], axis=1)
                            st.info(f"📊 **3-Way Split Summary:** Totalt {len(df_clean)} rader | **Train ({train_ratio}%):** {X_train.shape} | **Val ({val_ratio}%):** {X_val.shape} | **Test ({test_ratio}%):** {X_test.shape}")
                        else:
                            train_df, temp_df = train_test_split(df_x, test_size=rel_test_val_pct, random_state=int(random_seed))
                            val_df, test_df = train_test_split(temp_df, test_size=rel_test_in_temp, random_state=int(random_seed))
                            X_train, X_val, X_test = train_df, val_df, test_df
                            st.info(f"📊 **3-Way Split Summary (kun X):** Totalt {len(df_clean)} rader | **Train:** {len(train_df)} ({train_ratio}%) | **Val:** {len(val_df)} ({val_ratio}%) | **Test:** {len(test_df)} ({test_ratio}%)")

            else:
                train_df = df_ml

            # Skaleres etter splitten: skaleringen lærer bare av treningsdata, så test og validering ikke lekker inn
            if cols_to_scale:
                X_train, X_val, X_test, train_df, val_df, test_df, df_ml = scale_frames(
                    X_train if X_train is not None else df_x, cols_to_scale, scaling_choice,
                    [X_train, X_val, X_test, train_df, val_df, test_df, df_ml]
                )

            st.write("#### 📊 Preview of Final ML Matrix (X & y)")
            st.dataframe(df_ml.head(10), use_container_width=True)

            # -----------------------------------------------------------------
            # Step 4: Download Parquet Files
            # -----------------------------------------------------------------
            st.divider()
            st.write("### 📥 Download Parquet Files for Machine Learning")

            base_file_name = os.path.splitext(os.path.basename(active_file_path))[0]

            if enable_split and test_df is not None:
                if split_mode == "2-Way Split (Train / Test)":
                    if df_y is not None and X_train is not None:
                        st.write("##### 📦 Separated Matrices (X_train, X_test, y_train, y_test)")
                        dl_x1, dl_x2, dl_y1, dl_y2 = st.columns(4)

                        b_xtrain = io.BytesIO()
                        X_train.to_parquet(b_xtrain, index=False)
                        b_xtrain.seek(0)
                        dl_x1.download_button("📥 X_train.parquet", b_xtrain, f"{base_file_name}_X_train.parquet", "application/octet-stream", use_container_width=True, key="dl_xtrain_2w")

                        b_xtest = io.BytesIO()
                        X_test.to_parquet(b_xtest, index=False)
                        b_xtest.seek(0)
                        dl_x2.download_button("📥 X_test.parquet", b_xtest, f"{base_file_name}_X_test.parquet", "application/octet-stream", use_container_width=True, key="dl_xtest_2w")

                        b_ytrain = io.BytesIO()
                        pd.DataFrame({target_col: y_train}).to_parquet(b_ytrain, index=False)
                        b_ytrain.seek(0)
                        dl_y1.download_button("📥 y_train.parquet", b_ytrain, f"{base_file_name}_y_train.parquet", "application/octet-stream", use_container_width=True, key="dl_ytrain_2w")

                        b_ytest = io.BytesIO()
                        pd.DataFrame({target_col: y_test}).to_parquet(b_ytest, index=False)
                        b_ytest.seek(0)
                        dl_y2.download_button("📥 y_test.parquet", b_ytest, f"{base_file_name}_y_test.parquet", "application/octet-stream", use_container_width=True, key="dl_ytest_2w")

                    st.write("##### 📊 Combined Datasets (Train / Test / Full ML)")
                    dl_col1, dl_col2, dl_col3 = st.columns(3)

                    b_train = io.BytesIO()
                    train_df.to_parquet(b_train, index=False)
                    b_train.seek(0)
                    dl_col1.download_button("📥 Combined Train Set (.parquet)", b_train, f"{base_file_name}_train.parquet", "application/octet-stream", use_container_width=True, key="dl_train_parquet_2w")

                    b_test = io.BytesIO()
                    test_df.to_parquet(b_test, index=False)
                    b_test.seek(0)
                    dl_col2.download_button("📥 Combined Test Set (.parquet)", b_test, f"{base_file_name}_test.parquet", "application/octet-stream", use_container_width=True, key="dl_test_parquet_2w")

                    b_full = io.BytesIO()
                    df_ml.to_parquet(b_full, index=False)
                    b_full.seek(0)
                    dl_col3.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", use_container_width=True, key="dl_full_parquet_2w")

                else:  # 3-Way Split Download
                    if df_y is not None and X_train is not None and X_val is not None:
                        st.write("##### 📦 Separated Matrices (6 Parquet Files)")
                        dl3_x1, dl3_x2, dl3_x3 = st.columns(3)
                        dl3_y1, dl3_y2, dl3_y3 = st.columns(3)

                        b_xtrain = io.BytesIO()
                        X_train.to_parquet(b_xtrain, index=False)
                        b_xtrain.seek(0)
                        dl3_x1.download_button("📥 X_train.parquet", b_xtrain, f"{base_file_name}_X_train.parquet", "application/octet-stream", use_container_width=True, key="dl_xtrain_3w")

                        b_xval = io.BytesIO()
                        X_val.to_parquet(b_xval, index=False)
                        b_xval.seek(0)
                        dl3_x2.download_button("📥 X_val.parquet", b_xval, f"{base_file_name}_X_val.parquet", "application/octet-stream", use_container_width=True, key="dl_xval_3w")

                        b_xtest = io.BytesIO()
                        X_test.to_parquet(b_xtest, index=False)
                        b_xtest.seek(0)
                        dl3_x3.download_button("📥 X_test.parquet", b_xtest, f"{base_file_name}_X_test.parquet", "application/octet-stream", use_container_width=True, key="dl_xtest_3w")

                        b_ytrain = io.BytesIO()
                        pd.DataFrame({target_col: y_train}).to_parquet(b_ytrain, index=False)
                        b_ytrain.seek(0)
                        dl3_y1.download_button("📥 y_train.parquet", b_ytrain, f"{base_file_name}_y_train.parquet", "application/octet-stream", use_container_width=True, key="dl_ytrain_3w")

                        b_yval = io.BytesIO()
                        pd.DataFrame({target_col: y_val}).to_parquet(b_yval, index=False)
                        b_yval.seek(0)
                        dl3_y2.download_button("📥 y_val.parquet", b_yval, f"{base_file_name}_y_val.parquet", "application/octet-stream", use_container_width=True, key="dl_yval_3w")

                        b_ytest = io.BytesIO()
                        pd.DataFrame({target_col: y_test}).to_parquet(b_ytest, index=False)
                        b_ytest.seek(0)
                        dl3_y3.download_button("📥 y_test.parquet", b_ytest, f"{base_file_name}_y_test.parquet", "application/octet-stream", use_container_width=True, key="dl_ytest_3w")

                    st.write("##### 📊 Combined Datasets (Train / Val / Test / Full ML)")
                    dl3_c1, dl3_c2, dl3_c3, dl3_c4 = st.columns(4)

                    b_train = io.BytesIO()
                    train_df.to_parquet(b_train, index=False)
                    b_train.seek(0)
                    dl3_c1.download_button("📥 Combined Train (.parquet)", b_train, f"{base_file_name}_train.parquet", "application/octet-stream", use_container_width=True, key="dl_train_p_3w")

                    b_val = io.BytesIO()
                    val_df.to_parquet(b_val, index=False)
                    b_val.seek(0)
                    dl3_c2.download_button("📥 Combined Val (.parquet)", b_val, f"{base_file_name}_val.parquet", "application/octet-stream", use_container_width=True, key="dl_val_p_3w")

                    b_test = io.BytesIO()
                    test_df.to_parquet(b_test, index=False)
                    b_test.seek(0)
                    dl3_c3.download_button("📥 Combined Test (.parquet)", b_test, f"{base_file_name}_test.parquet", "application/octet-stream", use_container_width=True, key="dl_test_p_3w")

                    b_full = io.BytesIO()
                    df_ml.to_parquet(b_full, index=False)
                    b_full.seek(0)
                    dl3_c4.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", use_container_width=True, key="dl_full_p_3w")

            else:
                b_full = io.BytesIO()
                df_ml.to_parquet(b_full, index=False)
                b_full.seek(0)
                st.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", use_container_width=True, key="dl_full_parquet_nosplit")

        # ---------------------------------------------------------------------
        # 4. DuckDB SQL Workspace
        # ---------------------------------------------------------------------
        with tab_duck:
            st.subheader("4. DuckDB On-Demand SQL Query Engine")
            st.dataframe(pd.DataFrame({"Column": df_clean.columns, "Parsed Datatype": df_clean.dtypes.astype(str)}), use_container_width=True)
            
            user_query = st.text_area("SQL Query (Table name: 'df_clean')", value="SELECT * FROM df_clean LIMIT 10", key="txt_duckdb_query",
                help=tip("txt_duckdb_query"))
            if st.button("Run SQL Query", key="btn_run_duckdb"):
                try:
                    res = run_sql(df_clean, user_query)
                    st.dataframe(res)
                except Exception as e:
                    st.error(f"SQL Error: {e}")

    # =========================================================================
    # PART III: MACHINE LEARNING SUITE
    # (Based on Classification, Regression & Unsupervised Learning PDFs)
    # =========================================================================
    elif main_section == "PART III: Machine Learning Suite":
        tab_ml_cls, tab_ml_reg, tab_ml_uns, tab_ml_pred, tab_ml_pycaret = st.tabs([
            "🎯 Supervised Classification",
            "📈 Supervised Regression",
            "🔍 Unsupervised Learning & PCA",
            "🔮 Batch Prediction on Unseen Data",
            "🤖 AutoML"
        ])

        # ---------------------------------------------------------------------
        # 1. Supervised Classification
        # ---------------------------------------------------------------------
        with tab_ml_cls:
            st.subheader("1. Supervised Classification Modeling", help=tip("H: 1. Supervised Classification"))
            st.markdown("Forutsig diskrete kategorier eller binære utfall (Ref: *Data Science in Python - Classification*).")

            col_c1, col_c2 = st.columns(2)
            cls_target = col_c1.selectbox("Velg Målkolonne (Target y)", list(dict.fromkeys(class_cols + cat_cols + num_cols)), index=0, key="ml_cls_target",
                                            help="Kolonner med få ulike verdier står først, siden de kan forutsies som klasser.")
            cls_algo = col_c2.selectbox(
                "Velg Klassifiseringsalgoritme",
                ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes", "Gradient Boosting", "Voting Classifier (Soft Ensemble)"],
                key="ml_cls_algo", help=tip("ml_cls_algo")
            )

            available_feats = [c for c in df_clean.columns if c != cls_target]
            cls_features = st.multiselect("Velg Forklaringsvariabler (Features X)", available_feats, default=suggest_features(df_clean, cls_target, 5), key="ml_cls_features",
                help=tip("Forklaringsvariabel"))
            cls_group = st.selectbox("Hold rader samlet etter (valgfritt)", [None] + available_feats, key="ml_cls_group",
                                     help="Velg f.eks. kunde-ID når samme kunde har flere rader. Da havner kunden bare i trening eller bare i test.")

            st.divider()
            col_m_mode, col_m_thresh = st.columns(2)
            
            with col_m_mode:
                st.markdown("#### 🎛️ Klassifiseringsmodus & Beslutningsterskel", help=tip("Terskel"))
                cls_mode = st.radio(
                    "Velg prediksjonsmodus",
                    ["Hard Classification (Standard argmax / 0.50 Terskel)", "Soft Classification (Justerbar Sannsynlighetsterskel)"],
                    key="radio_cls_mode", help=tip("radio_cls_mode")
                )

            with col_m_thresh:
                threshold_val = 0.50
                if "Soft Classification" in cls_mode:
                    threshold_val = st.slider(
                        "Beslutningsterskel (Decision Threshold)",
                        min_value=0.05, max_value=0.95, value=0.50, step=0.02,
                        key="slider_cls_threshold", help=tip("Terskel")
                    )
                    st.caption("💡 **Forklaring på terskeljustering:** Senk terskelen (f.eks. til 0.20) dersom du ønsker å fange opp flere positive tilfeller og redusere Falske Negativer (FN / Type II feil i avviks- og svindelrevisjon).")

            st.divider()
            selected_ensemble_models = ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"]
            if "Voting" in cls_algo or "Ensemble" in cls_algo:
                st.markdown("#### 🤝 Ensemble Base Model Selection (Voting='soft')", help=tip("Ensemble"))
                selected_ensemble_models = st.multiselect(
                    "Velg 3 Basemodeller til Soft Voting Ensemble",
                    ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes"],
                    default=["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"],
                    key="mselect_ensemble_base_models", help=tip("Ensemble")
                )
                st.caption("💡 **Soft Voting Ensemble (voting='soft'):** Kombinerer predikerte sannsynligheter P(Y=1) på tvers av de 3 valgte modellene (*Ref: Data Science in Python - Classification.pdf*).")

            col_hp1, col_hp2 = st.columns(2)

            with col_hp1:
                st.markdown("#### ⚡ Hyperparameter Search & Tuning", help=tip("Hyperparameter"))
                use_grid_search = st.checkbox("Kjør Automatisk Hyperparametersøk (GridSearchCV)", value=False, key="chk_grid_search",
                    help=tip("chk_grid_search"))

                balance = cls_algo in ("Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting") and st.checkbox(
                    "Gi sjeldne klasser større vekt", value=False, key="chk_balance", help=tip("chk_balance"))
                shares = df_clean[cls_target].value_counts(normalize=True)
                if len(shares) > 1 and shares.iloc[-1] < 0.2 / len(shares) * 2 and len(shares) <= 50:
                    st.caption(f"Ubalansert mål: «{shares.index[0]}» er {shares.iloc[0]:.0%} av radene og «{shares.index[-1]}» bare "
                               f"{shares.iloc[-1]:.1%}. Se på recall og F1, ikke bare accuracy.")

            with col_hp2:
                cv_folds_val = 5
                C_val = 1.0
                max_depth_val = 5
                n_est_val = 100
                n_neighbors_val = 5

                if use_grid_search and "Voting" not in cls_algo:
                    cv_folds_val = st.slider("Cross-Validation Folds (k-fold)", 3, 10, 5, key="slider_cv", help=tip("Kryssvalidering"))
                else:
                    if cls_algo in ["Logistic Regression"]:
                        C_val = st.slider("Regulariseringsstyrke (C)", 0.01, 10.0, 1.0, 0.05, key="hp_C", help=tip("hp_C"))
                    elif cls_algo in ["Decision Tree", "Random Forest"]:
                        max_depth_val = st.slider("Maks Trædybde (max_depth)", 1, 20, 5, key="hp_max_depth", help=tip("hp_max_depth"))
                        if cls_algo == "Random Forest":
                            n_est_val = st.slider("Antall Trær (n_estimators)", 10, 300, 100, 10, key="hp_n_est", help=tip("hp_n_est"))
                    elif cls_algo in ["K-Nearest Neighbors (KNN)"]:
                        n_neighbors_val = st.slider("Antall Naboer (k)", 1, 15, 5, key="hp_knn_k", help=tip("hp_knn_k"))

            if st.button("🚀 Trene Modell & Evaluer", key="btn_run_cls"):
                if not cls_features:
                    st.error("Velg minst 1 feature-kolonne.")
                else:
                    with st.spinner("Trener klassifiseringsmodell..."):
                        try:
                            df_ml_input = df_clean.dropna(subset=[cls_target])
                            feats_in = [c for c in cls_features if c != cls_group]
                            X_in, y_in = df_ml_input[feats_in], df_ml_input[cls_target]

                            res = train_and_eval_classifier(
                                X_in, y_in,
                                model_name=cls_algo,
                                groups=df_ml_input[cls_group] if cls_group else None,
                                grid_search=use_grid_search,
                                cv_folds=cv_folds_val,
                                threshold=threshold_val,
                                classification_mode="Soft Classification" if "Soft" in cls_mode else "Hard Classification",
                                ensemble_models=selected_ensemble_models,
                                voting="soft",
                                C=C_val,
                                max_depth=max_depth_val,
                                n_estimators=n_est_val,
                                n_neighbors=n_neighbors_val,
                                balanced=balance
                            )

                            st.success(f"✅ {cls_algo} ble trent med suksess!")

                            st.session_state['trained_cls'] = {
                                'result': {k: res[k] for k in ('model', 'schema', 'profile', 'prediction_profile', 'metrics', 'best_params')},
                                'algorithm': cls_algo, 'target': cls_target, 'is_classification': True,
                                'threshold': threshold_val, 'data_path': active_file_path, 'rows': len(df_ml_input)
                            }

                            if use_grid_search and res.get('best_params'):
                                st.info(f"🎯 **Beste Hyperparametre (GridSearch CV):** `{res['best_params']}` | **CV F1-Score:** `{res['best_cv_score']:.4f}`")
                            elif res.get('best_params'):
                                st.info(f"🎯 **Valgte Hyperparametre:** `{res['best_params']}`")

                            # Metrics Cards
                            m = res['metrics']
                            col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
                            col_m1.metric("Accuracy", f"{m['Accuracy']:.3f}", help=tip("Accuracy"))
                            col_m2.metric("Precision", f"{m['Precision']:.3f}", help=tip("Precision"))
                            col_m3.metric("Recall (Sens.)", f"{m['Recall']:.3f}", help=tip("Recall"))
                            col_m4.metric("Specificity", f"{m['Specificity']:.3f}", help=tip("Specificity"))
                            col_m5.metric("F1-Score", f"{m['F1-Score']:.3f}", help=tip("F1"))
                            col_m6.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}" if m['ROC-AUC'] is not None else "N/A", help=tip("ROC-AUC"))

                            gain, gap = m['Accuracy'] - res['baseline_accuracy'], res['train_accuracy'] - m['Accuracy']
                            (st.caption if gain > 0.02 else st.warning)(
                                f"Å alltid gjette den vanligste klassen gir accuracy {res['baseline_accuracy']:.3f}. "
                                + ("Modellen er bedre enn det." if gain > 0.02 else "Modellen er knapt bedre enn det på dette målet. Se på recall og F1."))
                            if gap > 0.1:
                                st.warning(f"Accuracy er {res['train_accuracy']:.3f} i trening og {m['Accuracy']:.3f} i test. Modellen er trolig "
                                           "overtilpasset. Prøv lavere trædybde, sterkere regularisering eller færre variabler.")

                            # Audit Error Matrix (FN vs FP)
                            st.markdown("#### 🛡️ Revisor Audit & Feilmatrise (FN vs FP)", help=tip("H: 🛡️ Revisor"))
                            col_fn1, col_fn2, col_fn3, col_fn4 = st.columns(4)
                            col_fn1.metric("True Positives (TP)", f"{m['True Positives (TP)']}", help=tip("Sann positiv"))
                            col_fn2.metric("False Negatives (FN - Type II)", f"{m['False Negatives (FN)']}", delta="⚠️ Risiko (Mislikt avvik)" if m['False Negatives (FN)'] > 0 else "Ingen FN", delta_color="inverse",
                                help=tip("Falsk negativ"))
                            col_fn3.metric("False Positives (FP - Type I)", f"{m['False Positives (FP)']}", delta="Falsk alarm" if m['False Positives (FP)'] > 0 else "Ingen FP", delta_color="off",
                                help=tip("Falsk positiv"))
                            col_fn4.metric("True Negatives (TN)", f"{m['True Negatives (TN)']}", help=tip("Sann negativ"))

                            # Visualizations Tabs
                            st.write("#### 📊 Modellgrafikk & Diagnostikk")
                            t_cm, t_roc, t_pr, t_thresh, t_calib, t_elbow, t_feat = st.tabs([
                                "🧱 Confusion Matrix",
                                "📈 ROC-Kurve",
                                "🎯 Precision-Recall Kurve",
                                "⚖️ Threshold Tradeoff (FP vs FN)",
                                "🌡️ Kalibrering",
                                "📉 KNN Elbow Plot",
                                "📊 Feature Importance / Koeffisienter"
                            ])

                            with t_cm:
                                st.pyplot(res['fig_cm'])

                            with t_roc:
                                if res['fig_roc'] is not None:
                                    st.pyplot(res['fig_roc'])
                                else:
                                    st.info("ROC-kurve krever binært mål (0/1) og sannsynligheter.")

                            with t_pr:
                                if res.get('fig_pr') is not None:
                                    st.pyplot(res.get('fig_pr'))
                                else:
                                    st.info("Precision-Recall kurve krever binært mål (0/1).")

                            with t_thresh:
                                if res.get('fig_thresh') is not None:
                                    col_th1, col_th2 = st.columns(2)
                                    col_th1.pyplot(res.get('fig_thresh'))
                                    if res.get('fig_proba') is not None:
                                        col_th2.pyplot(res.get('fig_proba'))
                                else:
                                    st.info("Threshold tradeoff diagram krever binært mål og sannsynlighetsmodell.")

                            with t_calib:
                                if res['fig_calibration'] is not None:
                                    st.pyplot(res['fig_calibration'])
                                    st.caption("Viktig når du bruker selve sannsynligheten, for eksempel til forventet tap. "
                                               "Vekting av sjeldne klasser gjør sannsynlighetene for høye.")
                                else:
                                    st.info("Kalibrering krever et mål med to klasser og minst 60 testrader.")

                            with t_elbow:
                                if res.get('fig_knn_elbow') is not None:
                                    st.pyplot(res['fig_knn_elbow'])
                                    st.caption("💡 **KNN Elbow Plot (Feilrate vs. k):** Viser hvordan test- og treningsfeilraten endrer seg når antall naboer (k) varierer. 'Albuen' (k-verdien der feilraten når sitt laveste punkt eller flater ut) markerer den ideelle k-verdien som balanserer overtilpasning (lav k) og undertilpasning (høy k).")
                                else:
                                    st.info("📉 KNN Elbow Plot genereres automatisk når K-Nearest Neighbors (KNN) er valgt som klassifiseringsalgoritme.")

                            with t_feat:
                                if res['fig_feat'] is not None:
                                    st.pyplot(res['fig_feat'])
                                elif res.get('feature_importance') is not None:
                                    st.dataframe(res['feature_importance'], use_container_width=True)
                                else:
                                    st.info("Ingen eksplisitte featurer eller koeffisienter tilgjengelig for denne modellen.")

                            # Executive model audit PDF (FT-styled charts embedded)
                            try:
                                audit_metrics = {k: v for k, v in res['metrics'].items()
                                                 if k in ("Accuracy", "Precision", "Recall", "Specificity", "F1-Score",
                                                          "ROC-AUC", "Average Precision", "Threshold",
                                                          "TP", "TN", "FP", "FN")}
                                audit_pdf = generate_ft_model_audit_pdf_bytes(
                                    cls_algo, audit_metrics,
                                    fig_roc=res.get('fig_roc') or res.get('fig_cm'),
                                    fig_feat=res.get('fig_feat')
                                )
                                st.download_button(
                                    "📄 Last ned Model Audit PDF", data=audit_pdf,
                                    file_name=f"model_audit_{cls_algo.replace(' ', '_')}.pdf",
                                    mime="application/pdf", key="btn_download_cls_audit"
                                )
                            except Exception as pdf_err:
                                st.warning(f"Kunne ikke generere audit-PDF: {pdf_err}")

                        except Exception as e:
                            st.session_state.pop('trained_cls', None)
                            st.error(f"Feil under modelltrening: {e}")
            monitoring_page.save_model("cls")


        # -------------------------------------------------------------------- Anders
        # 2. Supervised Regression
        # --------------------------------------------------------------------
        with tab_ml_reg:
            st.subheader("2. Supervised Regression Modeling", help=tip("H: 2. Supervised Regression"))
            st.markdown("Prediker kontinuerlige numeriske verdier (Ref: *Data Science in Python - Regression*).")

            col_r1, col_r2 = st.columns(2)
            reg_target = col_r1.selectbox("Velg Målkolonne (Target y)", num_cols, index=0 if num_cols else None, key="ml_reg_target",
                help=tip("Målkolonne"))
            reg_algo = col_r2.selectbox(
                "Velg Regresjonsmodell",
                ["Linear Regression (OLS)", "Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression",
                 "Random Forest", "Gradient Boosting"],
                key="ml_reg_algo", help=tip("ml_reg_algo")
            )

            available_r_feats = [c for c in df_clean.columns if c != reg_target]
            reg_features = st.multiselect("Velg Forklaringsvariabler (Features X)", available_r_feats, default=suggest_features(df_clean, reg_target, 5) if reg_target else [], key="ml_reg_features",
                help=tip("Forklaringsvariabel"))

            col_rhp1, col_rhp2 = st.columns(2)
            alpha_val = 1.0
            l1_ratio_val = 0.5
            if reg_algo in ["Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression"]:
                alpha_val = col_rhp1.slider("Regulariseringsfaktor (alpha)", 0.01, 20.0, 1.0, 0.1, key="reg_alpha",
                    help=tip("Regularisering"))
                if reg_algo == "ElasticNet Regression":
                    l1_ratio_val = col_rhp2.slider("L1 Ratio (Lasso/Ridge mix)", 0.0, 1.0, 0.5, 0.05, key="reg_l1_ratio",
                        help=tip("reg_l1_ratio"))

            if st.button("🚀 Trene Regresjonsmodell", key="btn_run_reg"):
                if not reg_features:
                    st.error("Velg minst 1 feature-kolonne.")
                else:
                    with st.spinner("Trener regresjonsmodell..."):
                        try:
                            df_reg_input = df_clean.dropna(subset=[reg_target])
                            X_rin = df_reg_input[reg_features]
                            y_rin = df_reg_input[reg_target]

                            res_r = train_and_eval_regressor(
                                X_rin, y_rin,
                                model_name=reg_algo,
                                alpha=alpha_val,
                                l1_ratio=l1_ratio_val
                            )

                            st.success(f"✅ {reg_algo} ble trent med suksess!")

                            st.session_state['trained_reg'] = {
                                'result': {**{k: res_r[k] for k in ('model', 'schema', 'profile', 'prediction_profile', 'metrics')},
                                           'best_params': {'alpha': alpha_val, 'l1_ratio': l1_ratio_val}},
                                'algorithm': reg_algo, 'target': reg_target, 'is_classification': False,
                                'data_path': active_file_path, 'rows': len(df_reg_input)
                            }

                            # Metrics
                            rm = res_r['metrics']
                            col_rm1, col_rm2, col_rm3, col_rm4, col_rm5 = st.columns(5)
                            col_rm1.metric("R² Score", f"{rm['R-squared (R2)']:.4f}", help=tip("R²"))
                            col_rm2.metric("Adjusted R²", f"{rm['Adjusted R2']:.4f}", help=tip("Justert R²"))
                            col_rm3.metric("MAE", f"{rm['MAE']:.4f}", help=tip("MAE"))
                            col_rm4.metric("MSE", f"{rm['MSE']:.4f}", help=tip("MSE"))
                            col_rm5.metric("RMSE", f"{rm['RMSE']:.4f}", help=tip("RMSE"))

                            # Actual vs Predicted & Residual Plots (FT Correlation / Deviation)
                            col_rp1, col_rp2 = st.columns(2)
                            col_rp1.pyplot(res_r['fig_pred'])
                            col_rp2.pyplot(res_r['fig_res'])
                            st.pyplot(res_r['fig_coef'])
                            if res_r['checks']:
                                st.markdown("#### 🔎 Kan koeffisientene stoles på?", help=tip("H: 🔎 Kan koeff"))
                                left, right = st.columns([5, 3])
                                left.dataframe(res_r['checks']['table'], hide_index=True, width="stretch",
                                               column_config={"Betyr": st.column_config.TextColumn(width="large")})
                                if res_r['checks']['fig'] is not None:
                                    right.pyplot(res_r['checks']['fig'])
                                st.caption("Vurdert på størrelse, ikke p-verdi: i store filer blir selv ubetydelige avvik signifikante. "
                                           "En koeffisient viser sammenheng, ikke årsak.")

                            try:
                                audit_pdf_r = generate_ft_model_audit_pdf_bytes(
                                    reg_algo, res_r['metrics'],
                                    fig_roc=res_r['fig_pred'], fig_feat=res_r['fig_coef']
                                )
                                st.download_button(
                                    "📄 Last ned Model Audit PDF", data=audit_pdf_r,
                                    file_name=f"model_audit_{reg_algo.replace(' ', '_')}.pdf",
                                    mime="application/pdf", key="btn_download_reg_audit"
                                )
                            except Exception as pdf_err:
                                st.warning(f"Kunne ikke generere audit-PDF: {pdf_err}")

                        except Exception as e:
                            st.session_state.pop('trained_reg', None)
                            st.error(f"Feil under regresjonstrening: {e}")
            monitoring_page.save_model("reg")

        # --------------------------------------------------------------------
        # 3. Unsupervised Learning & PCA
        # --------------------------------------------------------------------
        with tab_ml_uns:
            st.subheader("3. Unsupervised Learning, Clustering & Dimensionality Reduction", help=tip("H: 3. Unsupervised"))
            st.markdown("Applikasjoner for klyngeanalyse og dimensjonsreduksjon uten fasit (Ref: *Data Science in Python - Unsupervised Learning*).")

            uns_algo = st.selectbox("Velg Metodikk", ["K-Means Clustering", "Hierarchical Clustering", "DBSCAN Density Clustering", "PCA Dimensionality Reduction", "t-SNE Map"], key="select_uns_algo",
                help=tip("select_uns_algo"))
            uns_features = st.multiselect("Velg Numeriske Variabler til Analysen", num_cols, default=num_cols[:min(4, len(num_cols))], key="mselect_uns_feats",
                help=tip("mselect_uns_feats"))

            if uns_algo == "K-Means Clustering":
                k_val = st.slider("Antall Klynger (k)", 2, 10, 3, key="kmeans_k", help=tip("Antall klynger"))
                if st.button("🚀 Kjøre K-Means", key="btn_run_kmeans"):
                    if len(uns_features) < 2:
                        st.error("Velg minst 2 variabler.")
                    else:
                        df_k = df_clean[uns_features].dropna()
                        res_k = run_kmeans_clustering(df_k, uns_features, k=k_val)
                        st.success(f"K-Means fullført! Silhouette Score: {res_k['silhouette_score']:.4f}")
                        
                        col_kp1, col_kp2 = st.columns(2)
                        with col_kp1:
                            st.markdown("#### 📍 K-Means 2D PCA Clusters", help=tip("K-means"))
                            st.pyplot(res_k['fig'])
                        with col_kp2:
                            st.markdown("#### 📉 K-Means Elbow Plot (Inertia vs. k)", help=tip("Inertia"))
                            st.pyplot(res_k['fig_elbow'])
                        if res_k['fig_silhouette'] is not None:
                            col_si1, col_si2 = st.columns(2)
                            col_si1.pyplot(res_k['fig_silhouette'])
                            if res_k['best_k'] != k_val:
                                col_si2.info(f"Tallene støtter {res_k['best_k']} klynger bedre enn {k_val}. Velg likevel det antallet som gir "
                                             "grupper du kan bruke til noe.")

                        col_ks1, col_ks2 = st.columns(2)
                        with col_ks1:
                            st.write("#### 📊 Klynge-størrelser")
                            st.dataframe(pd.Series(res_k['labels']).value_counts().reset_index())
                        with col_ks2:
                            st.markdown("#### 🎯 Klynge-sentroider (Gjennomsnitt per klynge)", help=tip("H: 🎯 Klynge-sentroider"))
                            st.dataframe(res_k['centroids'])

            elif uns_algo == "Hierarchical Clustering":
                k_val = st.slider("Antall Klynger (k)", 2, 10, 3, key="hier_k", help=tip("Antall klynger"))
                if st.button("🚀 Kjøre hierarkisk klynging", key="btn_run_hier"):
                    if len(uns_features) < 2:
                        st.error("Velg minst 2 variabler.")
                    elif len(df_clean[uns_features].dropna()) <= k_val:
                        st.error("For få rader uten manglende verdier.")
                    else:
                        res_h = run_hierarchical_clustering(df_clean, uns_features, k=k_val)
                        if res_h['sampled'] < len(df_clean[uns_features].dropna()):
                            st.caption(f"Bygger på {res_h['sampled']:,} tilfeldige rader, siden metoden trenger avstanden mellom alle par.")
                        st.pyplot(res_h['fig_tree'])
                        col_h1, col_h2 = st.columns([3, 2])
                        col_h1.pyplot(res_h['fig'])
                        col_h2.write("#### 🎯 Snitt per klynge")
                        col_h2.dataframe(res_h['centroids'].assign(Rader=pd.Series(res_h['labels']).value_counts()))

            elif uns_algo == "t-SNE Map":
                col_t1, col_t2 = st.columns(2)
                tsne_color = col_t1.selectbox("Farge etter", [None] + hue_options, key="tsne_color", help=tip("tsne_color"))
                tsne_perp = col_t2.slider("Perplexity", 5, 50, 30, key="tsne_perp", help=tip("tsne_perp"))
                if st.button("🚀 Lag t-SNE-kart", key="btn_run_tsne"):
                    if len(uns_features) < 2:
                        st.error("Velg minst 2 variabler.")
                    else:
                        try:
                            with st.spinner("Tegner kart..."):
                                st.pyplot(run_tsne(df_clean, uns_features, tsne_color, tsne_perp)['fig'])
                        except ValueError as e:
                            st.error(str(e))

            elif uns_algo == "DBSCAN Density Clustering":
                col_db1, col_db2 = st.columns(2)
                eps_val = col_db1.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1, key="dbscan_eps", help=tip("dbscan_eps"))
                min_samples_val = col_db2.slider("Min Samples", 2, 20, 5, key="dbscan_min_samples", help=tip("dbscan_min_samples"))

                if st.button("🚀 Kjøre DBSCAN", key="btn_run_dbscan"):
                    if len(uns_features) < 2:
                        st.error("Velg minst 2 variabler.")
                    else:
                        df_db = df_clean[uns_features].dropna()
                        res_db = run_dbscan_clustering(df_db, uns_features, eps=eps_val, min_samples=min_samples_val)
                        st.success(f"DBSCAN fullført! Antall klynger: {res_db['n_clusters']} | Outliers/Støy: {res_db['n_noise']}")
                        st.pyplot(res_db['fig'])
                        st.markdown("#### 📊 Fordeling av Klynger & Støy (-1)", help=tip("DBSCAN"))
                        st.dataframe(pd.Series(res_db['labels']).value_counts().reset_index())

            elif uns_algo == "PCA Dimensionality Reduction":
                n_comp = st.slider("Antall Hovedkomponenter", 2, min(10, len(num_cols)), 2, key="pca_n_comp", help=tip("PCA"))
                if st.button("🚀 Kjøre PCA", key="btn_run_pca"):
                    if len(uns_features) < 2:
                        st.error("Velg minst 2 variabler.")
                    else:
                        df_pca = df_clean[uns_features].dropna()
                        res_p = run_pca_decomposition(df_pca, uns_features, n_components=n_comp)
                        n_comp = res_p['n_components']
                        st.success(f"PCA fullført! Totalt forklart varians: {res_p['total_explained_variance']*100:.2f}%")
                        st.pyplot(res_p['fig_var'])

                        st.markdown("#### 🧭 Komponentladninger (Loadings)", help=tip("H: 🧭 Komponentladninger"))
                        st.dataframe(res_p['loadings'].style.background_gradient(cmap=ft.DIVERGING_CMAP, vmin=-1, vmax=1),
                                     use_container_width=True)

                        st.markdown("#### 📊 Forklart Variansandel per Komponent", help=tip("PCA"))
                        st.dataframe(pd.DataFrame({
                            "Komponent": [f"PC{i+1}" for i in range(n_comp)],
                            "Explained Variance Ratio": res_p['explained_variance_ratio'],
                            "Forklart %": [f"{v*100:.2f}%" for v in res_p['explained_variance_ratio']]
                        }))

        # ---------------------------------------------------------------------
        # 4. Batch Prediction on Unseen Data
        # ---------------------------------------------------------------------
        with tab_ml_pred:
            monitoring_page.scoring_tab()

        # ---------------------------------------------------------------------
        # 5. PyCaret Automated Machine Learning (AutoML) & Interactive Documentation
        # ---------------------------------------------------------------------
        with tab_ml_pycaret:
            st.subheader("5. Automated Model Comparison (AutoML)", help=tip("H: 5. Automated Model"))
            st.markdown("Compares standard scikit-learn models with cross-validation on the training rows. "
                        "The winner is then tested once on a hold-out set. The second tab is a PyCaret reference; PyCaret itself is not used here.")

            py_sub_tab1, py_sub_tab2 = st.tabs([
                "🚀 AutoML Experiment",
                "📚 PyCaret Documentation & Cheat Sheet"
            ])

            with py_sub_tab1:
                st.write("### ⚡ Automated Machine Learning (AutoML) Experiment Engine")
                
                col_py1, col_py2 = st.columns(2)
                py_task_type = col_py1.selectbox("Select Machine Learning Task", ["Classification", "Regression"], key="select_pycaret_task",
                    help=tip("select_pycaret_task"))
                
                target_options = (list(dict.fromkeys(class_cols + cat_cols + num_cols)) if py_task_type == "Classification"
                                  else num_cols) or df_clean.columns.tolist()
                py_target = col_py2.selectbox("Select Target Variable (y)", target_options, index=0 if target_options else None, key="select_pycaret_target",
                    help=tip("Målkolonne"))

                available_py_feats = [c for c in df_clean.columns if c != py_target]
                py_features = st.multiselect("Select Feature Columns (X) [empty = all]", available_py_feats, default=suggest_features(df_clean, py_target, 10) if py_target else [], key="mselect_pycaret_feats",
                    help=tip("Forklaringsvariabel"))

                col_pys1, col_pys2 = st.columns(2)
                py_folds = col_pys1.slider("Cross-Validation Folds (k-fold)", min_value=3, max_value=10, value=5, key="slider_pycaret_fold",
                    help=tip("Kryssvalidering"))
                py_seed = col_pys2.number_input("Session Random Seed", min_value=0, max_value=9999, value=42, key="num_pycaret_seed",
                    help=tip("Tilfeldig frø"))

                if st.button("🚀 Run AutoML Experiment", key="btn_run_pycaret"):
                    if not py_target:
                        st.error("Please select a target variable (y).")
                    else:
                        with st.spinner("Running AutoML Experiment & Comparing Models..."):
                            try:
                                res_auto = run_automl_experiment(
                                    df=df_clean,
                                    target_col=py_target,
                                    task_type=py_task_type,
                                    selected_features=py_features,
                                    session_id=int(py_seed),
                                    fold=int(py_folds)
                                )

                                st.success("✅ Model comparison completed.")
                                st.markdown("#### 🏆 AutoML Model Comparison Leaderboard", help=tip("Kryssvalidering"))
                                st.dataframe(res_auto['leaderboard'], use_container_width=True)
                                if res_auto.get('fig_leaderboard') is not None:
                                    st.pyplot(res_auto['fig_leaderboard'])

                                if res_auto.get('best_model') is not None:
                                    best_m = res_auto['best_model']
                                    m_name = res_auto.get('best_model_name', getattr(best_m, '__class__', type(best_m)).__name__)
                                    
                                    st.divider()
                                    st.write(f"### 🎉 Winning Model: **{m_name}**")
                                    st.session_state['trained_auto'] = {
                                        'result': {k: res_auto[k] for k in ('model', 'schema', 'profile', 'prediction_profile', 'metrics', 'best_params')},
                                        'algorithm': m_name, 'target': py_target,
                                        'is_classification': py_task_type == "Classification",
                                        'data_path': active_file_path, 'rows': int(df_clean[py_target].notna().sum())
                                    }

                                    # 1. Display Winning Model Parameters / Hyperparameters
                                    st.write("#### ⚙️ Winning Model Hyperparameters (`get_params()`)")
                                    if res_auto.get('best_params'):
                                        with st.expander("🔍 View Detailed Winning Model Hyperparameters", expanded=True):
                                            params_df = pd.DataFrame(
                                                list(res_auto['best_params'].items()),
                                                columns=["Hyperparameter", "Configured Value"]
                                            ).astype(str)
                                            st.dataframe(params_df, use_container_width=True)

                                    # 2. Display Evaluation & Metrics Reporting
                                    st.write("#### 📊 Winning Model Evaluation & Diagnostics")
                                    if res_auto.get('metrics') is None:
                                        st.info("Detaljert evaluering av vinnermodellen er ikke tilgjengelig.")
                                    elif py_task_type == "Classification":
                                        m = res_auto['metrics']
                                        col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
                                        col_m1.metric("Accuracy", f"{m['Accuracy']:.3f}", help=tip("Accuracy"))
                                        col_m2.metric("Precision", f"{m['Precision']:.3f}", help=tip("Precision"))
                                        col_m3.metric("Recall (Sens.)", f"{m['Recall']:.3f}", help=tip("Recall"))
                                        col_m4.metric("Specificity", f"{m['Specificity']:.3f}", help=tip("Specificity"))
                                        col_m5.metric("F1-Score", f"{m['F1-Score']:.3f}", help=tip("F1"))
                                        col_m6.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}" if m['ROC-AUC'] is not None else "N/A",
                                            help=tip("ROC-AUC"))

                                        # Audit Error Matrix (FN vs FP)
                                        st.markdown("#### 🛡️ Revisor Audit & Feilmatrise (FN vs FP)", help=tip("H: 🛡️ Revisor"))
                                        col_fn1, col_fn2, col_fn3, col_fn4 = st.columns(4)
                                        col_fn1.metric("True Positives (TP)", f"{m.get('True Positives (TP)', m.get('TP', 0))}",
                                            help=tip("Sann positiv"))
                                        col_fn2.metric("False Negatives (FN - Type II)", f"{m.get('False Negatives (FN)', m.get('FN', 0))}", delta="⚠️ Risiko (Mislikt avvik)" if m.get('False Negatives (FN)', 0) > 0 else "Ingen FN", delta_color="inverse",
                                            help=tip("Falsk negativ"))
                                        col_fn3.metric("False Positives (FP - Type I)", f"{m.get('False Positives (FP)', m.get('FP', 0))}", delta="Falsk alarm" if m.get('False Positives (FP)', 0) > 0 else "Ingen FP", delta_color="off",
                                            help=tip("Falsk positiv"))
                                        col_fn4.metric("True Negatives (TN)", f"{m.get('True Negatives (TN)', m.get('TN', 0))}",
                                            help=tip("Sann negativ"))

                                        # Visual Diagnostics Tabs
                                        t_cm, t_roc, t_pr, t_feat = st.tabs([
                                            "🧱 Confusion Matrix",
                                            "📈 ROC-Kurve",
                                            "🎯 Precision-Recall Kurve",
                                            "📊 Feature Importance / Koeffisienter"
                                        ])

                                        with t_cm:
                                            if res_auto.get('fig_cm'):
                                                st.pyplot(res_auto['fig_cm'])

                                        with t_roc:
                                            if res_auto.get('fig_roc'):
                                                st.pyplot(res_auto['fig_roc'])
                                            else:
                                                st.info("ROC-kurve krever binært mål (0/1) og sannsynligheter.")

                                        with t_pr:
                                            if res_auto.get('fig_pr'):
                                                st.pyplot(res_auto['fig_pr'])
                                            else:
                                                st.info("Precision-Recall kurve krever binært mål (0/1).")

                                        with t_feat:
                                            if res_auto.get('fig_feat'):
                                                st.pyplot(res_auto['fig_feat'])
                                            else:
                                                st.info("Ingen eksplisitte featurer eller koeffisienter tilgjengelig for denne modellen.")

                                    else:
                                        # Regression Reporting
                                        rm = res_auto['metrics']
                                        col_rm1, col_rm2, col_rm3, col_rm4, col_rm5 = st.columns(5)
                                        col_rm1.metric("R² Score", f"{rm['R-squared (R2)']:.4f}", help=tip("R²"))
                                        col_rm2.metric("Adjusted R²", f"{rm['Adjusted R2']:.4f}", help=tip("Justert R²"))
                                        col_rm3.metric("MAE", f"{rm['MAE']:.4f}", help=tip("MAE"))
                                        col_rm4.metric("MSE", f"{rm['MSE']:.4f}", help=tip("MSE"))
                                        col_rm5.metric("RMSE", f"{rm['RMSE']:.4f}", help=tip("RMSE"))

                                        col_rp1, col_rp2 = st.columns(2)
                                        with col_rp1:
                                            st.markdown("#### 🎯 Actual vs. Predicted", help=tip("H: 🎯 Actual"))
                                            if res_auto.get('fig_pred'):
                                                st.pyplot(res_auto['fig_pred'])
                                        with col_rp2:
                                            st.markdown("#### 📉 Residual Plot", help=tip("Residual"))
                                            if res_auto.get('fig_res'):
                                                st.pyplot(res_auto['fig_res'])

                                        if res_auto.get('fig_feat'):
                                            st.markdown("#### 📊 Regression Coefficients / Feature Importances",
                                                help=tip("Variabelviktighet"))
                                            st.pyplot(res_auto['fig_feat'])

                            except Exception as e:
                                st.session_state.pop('trained_auto', None)
                                st.error(f"Error during AutoML experiment: {e}")
                monitoring_page.save_model("auto")

            with py_sub_tab2:
                st.write("### 📚 PyCaret Documentation, Workflow & Cheat Sheet")
                
                st.markdown("""
                ### 🛠️ Core PyCaret Functions & Workflow

                PyCaret organizes machine learning into 6 modular steps:

                | Function | Description | Example Syntax |
                | :--- | :--- | :--- |
                | **`setup()`** | Initializes the training environment, sets up data processing pipeline, imputes missing values, handles encoding and scaling. | `from pycaret.classification import *; s = setup(data, target='target')` |
                | **`compare_models()`** | Trains and evaluates all available models using cross-validation and displays a ranked leaderboard. | `best = compare_models()` |
                | **`create_model()`** | Trains and evaluates a specific model algorithm. | `dt = create_model('dt')` |
                | **`tune_model()`** | Automatically tunes hyperparameters of a model using RandomizedSearchCV / GridSearchCV. | `tuned_dt = tune_model(dt)` |
                | **`plot_model()`** | Generates visual diagnostics (ROC, Confusion Matrix, Feature Importance, SHAP, Residuals). | `plot_model(best, plot='auc')` |
                | **`predict_model()`** | Scores unseen data or test holdout data using the trained pipeline. | `predictions = predict_model(best, data=new_data)` |
                | **`save_model()`** | Saves the entire pipeline (including preprocessing + model) as a `.pkl` file for production deployment. | `save_model(best, 'my_pycaret_pipeline')` |

                ---

                ### 🏷️ Model Abbreviation Cheat Sheet

                When calling `create_model('code')` or `compare_models(include=['code1', 'code2'])`, PyCaret uses 2-3 letter model identifiers:

                | Code | Model Name | Category |
                | :--- | :--- | :--- |
                | **`lr`** | Logistic Regression / Linear Regression | Linear |
                | **`dt`** | Decision Tree Classifier / Regressor | Tree |
                | **`rf`** | Random Forest Classifier / Regressor | Ensemble |
                | **`knn`** | K-Nearest Neighbors Classifier / Regressor | Distance-based |
                | **`nb`** | Naïve Bayes | Probabilistic |
                | **`lightgbm`** | Light Gradient Boosting Machine | Gradient Boosted |
                | **`xgboost`** | Extreme Gradient Boosting | Gradient Boosted |
                | **`et`** | Extra Trees Classifier / Regressor | Ensemble |
                | **`ada`** | AdaBoost Classifier / Regressor | Ensemble |
                | **`gbc`** | Gradient Boosting Classifier | Ensemble |
                | **`ridge`** | Ridge Classifier / Regressor | Regularized Linear |
                | **`lasso`** | Lasso Regression | Regularized Linear |

                ---

                ### ⚙️ Common `setup()` Parameters Reference

                ```python
                from pycaret.classification import ClassificationExperiment

                exp = ClassificationExperiment()
                exp.setup(
                    data=df,
                    target='target_col',
                    train_size=0.8,               # Train/test split ratio
                    numeric_features=['age', 'income'], # Force specific numeric fields
                    categorical_features=['dept', 'gender'], # Force specific categorical fields
                    ignore_features=['id', 'created_at'], # Exclude non-predictive IDs
                    normalize=True,               # Apply Feature Scaling
                    normalize_method='zscore',    # zscore (StandardScaler) or minmax
                    transformation=True,          # Power Transformation (Yeo-Johnson) for skewness
                    fix_imbalance=True,           # Apply SMOTE for imbalanced targets
                    session_id=42                 # Random seed for reproducibility
                )
                ```

                ---

                ### 💻 Python Code Example: End-to-End PyCaret Script

                ```python
                from pycaret.classification import ClassificationExperiment
                import pandas as pd

                # 1. Load Data
                df = pd.read_csv("financial_data.csv")

                # 2. Setup Experiment
                exp = ClassificationExperiment()
                exp.setup(data=df, target="salstat", session_id=42, fold=5)

                # 3. Compare Models & Get Leaderboard
                best_model = exp.compare_models()

                # 4. Tune Best Model Hyperparameters
                tuned_model = exp.tune_model(best_model)

                # 5. Visual Diagnostics
                exp.plot_model(tuned_model, plot="auc")
                exp.plot_model(tuned_model, plot="confusion_matrix")
                exp.plot_model(tuned_model, plot="feature")

                # 6. Save Pipeline for Deployment
                exp.save_model(tuned_model, "pycaret_financial_model")
                ```
                """)

    # =========================================================================
    # PART IV: NATURAL LANGUAGE PROCESSING (NLP)
    # (Based on Natural Language Processing in Python.pdf)
    # =========================================================================
    elif main_section == "PART IV: Natural Language Processing (NLP)":
        tab_nlp_dtm, tab_nlp_sent, tab_nlp_topic, tab_nlp_cls, tab_nlp_sim = st.tabs([
            "📝 Document-Term Matrix (DTM)",
            "🎭 Sentiment Analysis",
            "🏷️ Topic Modeling (NMF)",
            "🗂️ Tekstklassifisering",
            "🔍 Lignende tekster"
        ])

        # Find text columns
        text_cols = infer.text_columns(df_clean)     # the column with the most words first

        with tab_nlp_cls:
            text_page.render_classify(df_clean, text_cols)
        with tab_nlp_sim:
            text_page.render_similar(df_clean, text_cols)

        with tab_nlp_dtm:
            st.subheader("1. Text Vectorization & Document-Term Matrix (DTM)", help=tip("Dokument-term-matrise"))
            if not text_cols:
                st.warning("Ingen tekstkolonner oppdaget i dette datasettet.")
            else:
                col_t1, col_t2 = st.columns(2)
                selected_text_col = col_t1.selectbox("Velg Tekstkolonne", text_cols, key="nlp_dtm_text_col",
                    help=tip("nlp_dtm_text_col"))
                vec_method = col_t2.radio("Vektoriseringsmetode", ["CountVectorizer (Frekvens)", "TF-IDF Vectorizer"], horizontal=True, key="nlp_vec_method",
                    help=tip("nlp_vec_method"))
                max_features_val = st.slider("Maks antall ord (Max Features)", 10, 100, 20, key="nlp_max_feats",
                    help=tip("nlp_max_feats"))

                if st.button("🚀 Generer Document-Term Matrix", key="btn_run_dtm"):
                    with st.spinner("Vektoriserer tekst..."):
                        try:
                            text_series = df_clean[selected_text_col].dropna().astype(str)
                            dtm_df, _, fig_terms = build_dtm_matrix(text_series, method="tfidf" if "TF-IDF" in vec_method else "word_count", max_features=max_features_val)

                            st.success(f"DTM generert med suksess ({dtm_df.shape[0]} dokumenter, {dtm_df.shape[1]} ord)!")
                            st.markdown("#### 📊 Topp Frekvente Ord / TF-IDF Vekter", help=tip("TF-IDF"))
                            st.pyplot(fig_terms)

                            st.write("#### 📄 Preview av Document-Term Matrix (DTM)")
                            st.dataframe(dtm_df.head(15), use_container_width=True)
                        except Exception as e:
                            st.error(f"Feil under tekstvektorisering: {e}")

        with tab_nlp_sent:
            st.subheader("2. Lexicon & Rule-Based Sentiment Analysis", help=tip("Sentiment"))
            if not text_cols:
                st.warning("Ingen tekstkolonner oppdaget.")
            else:
                selected_sent_col = st.selectbox("Velg Tekstkolonne for Sentimentanalyse", text_cols, key="nlp_sent_text_col",
                    help=tip("Sentiment"))
                if st.button("🚀 Kjøre Sentimentanalyse", key="btn_run_sentiment"):
                    with st.spinner("Analyserer tekstsentiment..."):
                        try:
                            text_series = df_clean[selected_sent_col].dropna().astype(str)
                            sent_df, fig_sent = analyze_lexicon_sentiment(text_series)
                            covered = ((sent_df['Pos_Words'] + sent_df['Neg_Words']) > 0).mean()
                            
                            st.success("Sentimentanalyse fullført!")
                            (st.warning if covered < 0.5 else st.caption)(
                                f"{covered:.0%} av tekstene inneholder ord fra den innebygde engelske ordlisten. "
                                "Resten vises som nøytrale fordi ordene er ukjente, ikke fordi teksten er nøytral.")
                            st.pyplot(fig_sent)
                            
                            st.write("#### 📊 Sentiment-fordeling")
                            st.dataframe(sent_df['Sentiment'].value_counts().reset_index())

                            st.write("#### 📄 Resultattabell med Polaritetsscore")
                            st.dataframe(sent_df.head(20), use_container_width=True)
                        except Exception as e:
                            st.error(f"Feil under sentimentanalyse: {e}")

        with tab_nlp_topic:
            st.subheader("3. Topic Modeling (Non-Negative Matrix Factorization - NMF)", help=tip("Temamodell"))
            if not text_cols:
                st.warning("Ingen tekstkolonner oppdaget.")
            else:
                col_top1, col_top2 = st.columns(2)
                selected_topic_col = col_top1.selectbox("Velg Tekstkolonne for Temaidentifikasjon", text_cols, key="nlp_topic_text_col",
                    help=tip("Temamodell"))
                n_topics_val = col_top2.slider("Antall Temaer (Topics)", 2, 10, 3, key="nlp_n_topics", help=tip("nlp_n_topics"))

                if st.button("🚀 Kjøre Topic Modeling (NMF)", key="btn_run_topic"):
                    with st.spinner("Identifiserer gjennomgående temaer i teksten..."):
                        try:
                            text_series = df_clean[selected_topic_col].dropna().astype(str)
                            topics_summary, doc_topics, _, _ = run_nmf_topic_modeling(text_series, n_topics=n_topics_val)

                            st.success(f"Funnet {n_topics_val} gjennomgående temaer!")
                            st.write("#### 🏷️ Ekstraherte Temaer og Nøkkelord")
                            st.dataframe(topics_summary, use_container_width=True)

                            st.write("#### 📄 Dokumenter med Tildelt Dominerende Tema")
                            st.dataframe(doc_topics.head(20), use_container_width=True)
                        except Exception as e:
                            st.error(f"Feil under Topic Modeling: {e}")

    # =========================================================================
    # PART V: TIME SERIES ANALYSIS & FORECASTING
    # (Based on Financial Variance & Time Series Analytics)
    # =========================================================================
    elif main_section == "PART V: Time Series & Forecasting":
        tab_ts_bud, tab_ts_prof, tab_ts_uni, tab_ts_multi = st.tabs([
            "💰 Budsjett og årsprognose",
            "1️⃣ Time Series Profiling & Decomposition",
            "2️⃣ Univariate Forecasting (Uten Eksoogene Faktorer)",
            "3️⃣ Multivariate Forecasting (Med Eksoogene Faktorer)"
        ])

        with tab_ts_bud:
            budget_page.render(df_clean, active_file_path)

        # ---------------------------------------------------------------------
        # 1. Time Series Profiling & Decomposition
        # ---------------------------------------------------------------------
        with tab_ts_prof:
            st.subheader("1. Time Series Profiling & Decomposition", help=tip("H: 1. Time Series"))

            ts_dates = infer.date_columns(df_clean)
            if not ts_dates:
                st.info("Fant ingen datokolonne i datasettet. Trend, stasjonæritet, sesong og autokorrelasjon er hoppet over, "
                        "siden radrekkefølgen alene ikke er en tidsserie.")
            col_ts1, col_ts2, col_ts3 = st.columns(3)
            
            date_col_choice = col_ts1.selectbox(
                "Velg Dato / Tidskolonne",
                ts_dates,
                key="ts_date_col_select",
                disabled=not ts_dates, help=tip("ts_date_col_select")
            )

            ts_target = col_ts2.selectbox(
                "Velg Målkolonne (Time Series Target y)",
                num_cols,
                index=0 if num_cols else None,
                key="ts_target_select", help=tip("ts_target_select")
            )

            # Several rows per date are not a series until they are combined
            ts_when = facts.parsed(df_clean[date_col_choice]) if date_col_choice else None
            ts_freqs, ts_best = frequency_choices(ts_when) if date_col_choice else ([], None)
            freq_names = ["Ingen (Rådata)", *ts_freqs]
            repeated = ts_when is not None and ts_when.dropna().duplicated().any()
            resample_freq = col_ts3.selectbox(
                "Aggregeringsfrekvens (Resample)",
                freq_names,
                index=freq_names.index(ts_best) if repeated else 0,
                key=f"ts_resample_freq_{date_col_choice}", help=tip("ts_resample_freq")
            )

            if ts_target and date_col_choice:
                df_ts = df_clean.copy()
                df_ts[date_col_choice] = ts_when
                df_ts = df_ts.dropna(subset=[date_col_choice]).sort_values(by=date_col_choice).set_index(date_col_choice)

                series_y = df_ts[ts_target].dropna()

                if resample_freq != "Ingen (Rådata)" and isinstance(series_y.index, pd.DatetimeIndex):
                    ts_kind = facts.measure_kind(df_clean, date_col_choice, ts_target)
                    series_y = tp.aggregate(
                        df_clean, date_col_choice, ts_target, FREQUENCY_LABELS[resample_freq], ts_kind.how,
                        lines=facts.line_columns(df_clean, date_col_choice) if ts_kind.how == "last" else (),
                        average=ts_kind.average).iloc[:, 0].dropna()
                    st.caption(f"Radene er samlet med {({'sum': 'sum', 'mean': 'snitt', 'last': 'siste verdi'})[ts_kind.how]} "
                               f"({ts_kind.reason}).")

                st.write(f"### 📈 Tidsserie: `{ts_target}` ({len(series_y)} observasjoner)")

                ts_season = season_length(series_y)
                ts_key = f"{date_col_choice}_{ts_target}_{resample_freq}"      # another series gets its own suggestions

                # Rolling statistics & Line Plot
                st.markdown("#### 📊 Tidsserie med Rullende Statistikk (Rolling Mean & Std)", help=tip("Glidende snitt"))
                roll_window = st.slider(
                    "Rullende vindustørrelse (Rolling Window)",
                    min_value=2,
                    max_value=min(max(60, ts_season), max(3, len(series_y) // 2)),
                    value=min(ts_season or 7, max(2, len(series_y) // 5)),
                    key=f"ts_roll_window_{ts_key}",
                    help="Et vindu like langt som sesongen jevner den ut, så trenden kommer fram."
                )
                smooth_exp = st.toggle("Vis eksponentiell utjevning", key="ts_smooth_exp",
                                       help="Nye verdier teller mest, så linjen følger endringer raskere og mangler ikke starten.")
                if smooth_exp:
                    smooth_alpha = st.slider("Vekt på nyeste verdi (alpha)", 0.01, 1.0, round(2 / (roll_window + 1), 2), 0.01,
                                             key=f"ts_alpha_{ts_key}_{roll_window}",
                                             help="Høy alpha følger dataene tett. Lav alpha gir en roligere linje.")

                roll_mean = series_y.rolling(roll_window).mean()
                roll_std = series_y.rolling(roll_window).std()
                rm_valid = roll_mean.dropna()
                chg = np.nan
                if len(rm_valid) >= 2 and rm_valid.iloc[0] != 0:
                    chg = rm_valid.iloc[-1] / rm_valid.iloc[0] - 1
                trend_word = ("rose" if chg > 0.02 else "fell" if chg < -0.02 else "was flat") if np.isfinite(chg) else "over time"
                ts_title = f"{ts_target} {trend_word}" + (f" {abs(chg):.0%} over the period" if np.isfinite(chg) and abs(chg) > 0.02 else "")
                fig_ts = ft.time_series_line(
                    series_y.index,
                    {"Actual": series_y.values,
                     f"{roll_window}-pt mean": roll_mean.values,
                     f"{roll_window}-pt std": roll_std.values,
                     **({f"Exponential, alpha {smooth_alpha:g}": series_y.ewm(alpha=smooth_alpha).mean().values} if smooth_exp else {})},
                    title=ts_title,
                    subtitle=f"{ts_target} with rolling mean and rolling standard deviation · {len(series_y):,} observations",
                    ylabel=ts_target, colors=[ft.REFERENCE, ft.NAVY, ft.WARNING, ft.TEAL]
                )
                ax_ts = fig_ts.axes[0]
                ax_ts.get_lines()[0].set_alpha(0.6)
                ax_ts.get_lines()[0].set_linewidth(1.0)
                st.pyplot(fig_ts)

                # Stationarity Test (ADF)
                st.divider()
                st.markdown("#### 🧪 Stasjonæritetstest (Augmented Dickey-Fuller Test)", help=tip("Stasjonær"))
                adf_res = run_adf_test(series_y)

                if "error" in adf_res:
                    st.warning(adf_res["error"])
                else:
                    col_adf1, col_adf2, col_adf3, col_adf4 = st.columns(4)
                    col_adf1.metric("ADF Statistikk", f"{adf_res['adf_statistic']:.4f}", help=tip("ADF Statistikk"))
                    col_adf2.metric("p-verdi", f"{adf_res['p_value']:.4f}", help=tip("p-verdi"))
                    col_adf3.metric("Lags Brukt", adf_res['lags_used'], help=tip("Lags Brukt"))
                    col_adf4.metric("Konklusjon", "✅ Stasjonær" if adf_res['is_stationary'] else "⚠️ Ikke-stasjonær",
                        help=tip("Stasjonær"))

                    if adf_res['is_stationary']:
                        st.success(f"💡 **Tolkning:** {adf_res['interpretation']}")
                    else:
                        st.info(f"💡 **Tolkning:** {adf_res['interpretation']} (Sett `d=1` eller `d=2` i ARIMA-modellen).")

                # Time Series Decomposition
                st.divider()
                st.markdown("#### 🧩 Dekomponering (Trend, Sesong & Residualer)", help=tip("Dekomponering"))
                col_dec1, col_dec2 = st.columns(2)
                dec_period = col_dec2.slider(
                    "Sesongperiode (Period)",
                    min_value=2,
                    max_value=min(max(52, ts_season), max(3, len(series_y) // 2)),
                    value=ts_season or min(12, max(2, len(series_y) // 4)),
                    key=f"ts_dec_period_{ts_key}", help=tip("Sesong")
                )
                ts_type = season_type(series_y, dec_period)
                dec_model = col_dec1.radio("Dekomponeringsmodell", ["additive", "multiplicative"], horizontal=True,
                                           index=int(ts_type == "multiplicative"), key=f"ts_dec_model_{ts_key}_{dec_period}",
                                               help=tip("Additiv eller multiplikativ"))
                st.caption((f"Mønsteret gjentar seg hver {ts_season}. periode, så det er forslaget til sesongperiode. "
                            if ts_season else "Fant ingen tydelig sesong i tallene. Sesongdelen under kan være tilfeldig støy. ")
                           + ("Multiplicative er foreslått fordi svingningene vokser med nivået."
                              if ts_type == "multiplicative" else "Additive er foreslått fordi svingningene ikke følger nivået."))

                try:
                    decomp, used_p = get_seasonal_decomposition(series_y, model_type=dec_model, period=dec_period)
                    seas_amp = float(np.nanmax(decomp.seasonal) - np.nanmin(decomp.seasonal))
                    fig_dec = ft.decomposition_plot(
                        decomp,
                        title=f"{dec_model.capitalize()} decomposition of {ts_target} (period {used_p})",
                        subtitle=f"Seasonal swing {seas_amp:,.2f} · red dots = residuals beyond ±2σ"
                    )
                    st.pyplot(fig_dec)
                except Exception as e:
                    st.error(f"Kunne ikke dekomponere tidsserien: {e}")

                # ACF & PACF Plots
                st.divider()
                st.markdown("#### 📉 Autokorrelasjon (ACF & PACF Plots)", help=tip("ACF"))
                col_acf1, col_acf2 = st.columns([1, 2])
                acf_diff = col_acf1.selectbox(
                    "Fjern trend før plott (differensiering)", [1, 2, 0], key="ts_acf_diff",
                    format_func={1: "Endring fra forrige periode (d = 1)", 2: "Differensier to ganger (d = 2)",
                                 0: "Ingen, bruk verdiene som de er"}.get,
                    help="En trend gjør at nesten alle lags ser viktige ut. Differensen mellom periodene fjerner trenden, "
                         "så sesong og korttidsmønstre kommer fram. Bruk samme d i ARIMA-modellen."
                )
                acf_lags = col_acf2.slider(
                    "Antall Lags i ACF/PACF",
                    min_value=5,
                    max_value=min(max(50, 2 * ts_season + 2), max(6, (len(series_y) // 2) - 1)),
                    value=min(max(20, 2 * ts_season + 1), max(5, (len(series_y) // 3))),
                    key=f"ts_acf_lags_{ts_key}", help=tip("ts_acf_lags")
                )
                try:
                    fig_acf, _, _ = compute_acf_pacf(series_y, nlags=acf_lags, diff=acf_diff)
                    st.pyplot(fig_acf)
                except ValueError as e:
                    st.info(f"ACF/PACF vises ikke: {e}")
                except Exception as e:
                    st.error(f"Kunne ikke beregne ACF/PACF: {e}")

        # ---------------------------------------------------------------------
        # 2. Univariate Forecasting (Uten Eksoogene Faktorer)
        # ---------------------------------------------------------------------
        with tab_ts_uni:
            sarimax_page.render(df_clean, num_cols, with_exog=False)

        with tab_ts_multi:
            sarimax_page.render(df_clean, num_cols, with_exog=True)

    # =========================================================================
    # PART VI: MONITORING & AUDIT
    # =========================================================================
    elif main_section == "PART VI: Monitoring & Audit":
        monitoring_page.render()

    # =========================================================================
    # PART VII: KAGGLE · PART VIII: ASSISTANT · PART IX: STATISTICS
    # =========================================================================
    elif main_section == "PART VII: Kaggle Competitions":
        kaggle_page.render(df_clean, files)

    elif main_section == "PART VIII: AI Assistant":
        assistant_page.render(df_clean, os.path.basename(active_file_path))

    elif main_section == "PART IX: Statistics":
        stats_page.render(df_clean, active_file_path)

    # =========================================================================
    # PART X: DATA MODEL · PART XI: BUSINESS ANALYSIS · PART XII: REPORT
    # =========================================================================
    elif main_section == "PART X: Data Model":
        model_page.render(files)

    elif main_section == "PART XI: Business Analysis":
        business_page.render(df_clean, active_file_path)

    elif main_section == "PART XII: Report":
        report_page.render(df_clean, active_file_path)

else:
    st.info("Please select or upload a dataset in the sidebar to begin analysis.")
