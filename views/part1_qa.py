"""PART I: Data QA & Profiling."""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.analytics import (
    generate_data_quality_report,
    generate_executive_pdf_report_bytes,
)
from views.context import AppContext


def render(ctx: AppContext) -> None:
    df_clean = ctx.df_clean
    dup_count = ctx.dup_count
    num_cols = ctx.num_cols
    cat_cols = ctx.cat_cols
    hue_options = ctx.hue_options
    active_file_path = ctx.active_file_path

    tab_qa, tab_uni, tab_multi = st.tabs([
        "1️⃣ Preliminary Data QA",
        "2️⃣ Univariate Profiling",
        "3️⃣ Multivariate Profiling"
    ])

    # ---------------------------------------------------------------------
    # 1. Preliminary Data QA
    # -------------------------------------------------------------------- summit
    with tab_qa:
        st.subheader("1. Preliminary Data QA (Quality Assurance)")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", len(df_clean))
        col2.metric("Total Columns", len(df_clean.columns))
        col3.metric("Numeric Fields", len(num_cols))
        col4.metric("Categorical/Text Fields", len(cat_cols))

        st.write("### Data Quality & Schema Health")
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
        st.dataframe(pd.DataFrame(qa_summary), width="stretch")

        # 📊 Pandas describe() Summary Statistics, Skewness & Kurtosis
        st.divider()
        st.write("### 📈 Deskriptiv Statistikk, Skjevhet (Skewness) & Kurtose (Kurtosis)")
        desc_mode = st.radio(
            "Velg datasettomfang for df.describe()",
            ["Numeriske variabler (Standard + Skew & Kurtosis)", "Alle variabler (include='all')"],
            horizontal=True,
            key="radio_qa_describe_mode"
        )
        if desc_mode == "Numeriske variabler (Standard + Skew & Kurtosis)":
            if num_cols:
                desc_df = df_clean[num_cols].describe()
                skew_s = df_clean[num_cols].skew()
                kurt_s = df_clean[num_cols].kurtosis()
                skew_df = pd.Series(skew_s, name='skewness').to_frame().T
                kurt_df = pd.Series(kurt_s, name='kurtosis').to_frame().T
                desc_extended = pd.concat([desc_df, skew_df, kurt_df])
                st.dataframe(desc_extended, width="stretch")
                st.caption("""💡 **Forklaring på formmål:**
- **Skjevhet (Skewness):** > 0 indikerer høyre-skjevhet (lang høyre hale), < 0 indikerer venstre-skjevhet.
- **Kurtose (Kurtosis):** Høy verdi indikerer tung-halede distribusjoner med flere uteliggere (outliers) enn en normalfordeling.""")

                # Visualisering av Skjevhet og Kurtose med fargekoding
                st.write("#### 📊 Visualisering av Skjevhet (Skewness) og Kurtose (Kurtosis)")
                fig_sk, (ax_sk, ax_kt) = plt.subplots(1, 2, figsize=(10, max(3.5, len(num_cols) * 0.45)))
                sns.set_theme(style="whitegrid")

                # Color Palette for Skewness
                colors_skew = ['#d9534f' if abs(x) > 1 else '#f0ad4e' if abs(x) > 0.5 else '#5cb85c' for x in skew_s]
                ax_sk.barh(num_cols, skew_s, color=colors_skew)
                ax_sk.axvline(0, color='black', linewidth=0.8, linestyle='--')
                ax_sk.set_title("Skjevhet (Skewness)", fontsize=11, fontweight='bold')
                ax_sk.set_xlabel("Verdi (Rød: |verdi| > 1, Gul: |verdi| > 0.5, Grønn: Symmetrisk)")

                # Color Palette for Kurtosis
                colors_kurt = ['#d9534f' if x > 3 else '#f0ad4e' if x > 1 else '#5cb85c' for x in kurt_s]
                ax_kt.barh(num_cols, kurt_s, color=colors_kurt)
                ax_kt.axvline(0, color='black', linewidth=0.8, linestyle='--')
                ax_kt.set_title("Kurtose (Kurtosis)", fontsize=11, fontweight='bold')
                ax_kt.set_xlabel("Verdi (Rød: > 3 tunge haler, Gul: > 1, Grønn: Normal)")

                plt.tight_layout()
                st.pyplot(fig_sk)
            else:
                st.warning("Ingen numeriske kolonner funnet i dette datasettet.")
        else:
            st.dataframe(df_clean.describe(include='all').astype(str), width="stretch")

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
            width="stretch",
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
                width="stretch",
                key="btn_download_qa_pdf"
            )
        except Exception as e:
            col_dl2.error(f"Kunne ikke generere PDF: {e}")

        st.divider()
        st.write("### Raw Data Preview")
        st.dataframe(df_clean.head(25), width="stretch")

    # ---------------------------------------------------------------------
    # 2. Univariate Profiling
    # ---------------------------------------------------------------------
    with tab_uni:
        st.subheader("2. Univariate Profiling (Single Variable Distributions)")
        
        sub_type = st.radio("Select Column Type to Profile", ["Numeric Variables", "Categorical Variables"], horizontal=True, key="radio_uni_type")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.set_theme(style="whitegrid")

        if sub_type == "Numeric Variables":
            if not num_cols:
                st.warning("No numeric columns available for univariate profiling.")
            else:
                selected_num = st.selectbox("Select Numeric Variable", num_cols, key="select_uni_num")
                valid_data = df_clean[selected_num].dropna()
                
                col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
                col_m1.metric("Mean", f"{valid_data.mean():.2f}")
                col_m2.metric("Std Dev", f"{valid_data.std():.2f}")
                col_m3.metric("Min", f"{valid_data.min():.2f}")
                col_m4.metric("Median (Q2)", f"{valid_data.median():.2f}")
                col_m5.metric("Max", f"{valid_data.max():.2f}")

                chart_choice = st.radio("Distribution Plot Type", ["Histogram + KDE", "Boxplot"], horizontal=True, key="radio_uni_plot")
                if chart_choice == "Histogram + KDE":
                    use_kde = valid_data.nunique() > 1
                    sns.histplot(df_clean, x=selected_num, kde=use_kde, ax=ax, color="#1f77b4")
                else:
                    sns.boxplot(df_clean, x=selected_num, ax=ax, color="#2ca02c")
                st.pyplot(fig)

        else:
            if not cat_cols:
                st.warning("No categorical columns available.")
            else:
                selected_cat = st.selectbox("Select Categorical Variable", cat_cols, key="select_uni_cat")
                st.write("### Frequency Counts")
                st.dataframe(df_clean[selected_cat].value_counts().reset_index())
                
                sns.countplot(df_clean, y=selected_cat, order=df_clean[selected_cat].value_counts().index[:15], ax=ax)
                st.pyplot(fig)

    # ---------------------------------------------------------------------
    # 3. Multivariate Profiling & Seaborn Pair Plots
    # ---------------------------------------------------------------------
    with tab_multi:
        st.subheader("3. Multivariate Profiling (Multi-Variable Relationships)")
        
        multi_mode = st.selectbox(
            "Analysis Type",
            ["Correlation Matrix", "Grouped Box / Violin Plot", "Scatter Plot", "Seaborn Pair Plot"],
            key="select_multi_mode"
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.set_theme(style="whitegrid")

        if multi_mode == "Correlation Matrix":
            if len(num_cols) < 2:
                st.warning("Requires at least 2 numeric columns.")
            else:
                corr = df_clean[num_cols].corr()
                sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
                st.pyplot(fig)

        elif multi_mode == "Grouped Box / Violin Plot":
            if not num_cols or not cat_cols:
                st.warning("Requires at least 1 numeric and 1 categorical column.")
            else:
                num_v = st.selectbox("Numeric Value Column", num_cols, key="select_multi_box_num")
                cat_v = st.selectbox("Category Column (X-Axis)", hue_options if hue_options else cat_cols, key="select_multi_box_cat")
                plot_kind = st.radio("Type", ["Boxplot", "Violin Plot"], horizontal=True, key="radio_multi_box_kind")
                
                if plot_kind == "Boxplot":
                    sns.boxplot(df_clean, x=cat_v, y=num_v, ax=ax)
                else:
                    sns.violinplot(df_clean, x=cat_v, y=num_v, ax=ax)
                plt.xticks(rotation=45)
                st.pyplot(fig)

        elif multi_mode == "Scatter Plot":
            if len(num_cols) < 2:
                st.warning("Requires at least 2 numeric columns.")
            else:
                x_v = st.selectbox("X-Axis Variable", num_cols, index=0, key="select_scatter_x")
                y_v = st.selectbox("Y-Axis Variable", num_cols, index=min(1, len(num_cols)-1), key="select_scatter_y")
                hue_v = st.selectbox("Hue (Color Grouping)", [None] + hue_options, key="select_scatter_hue")
                sns.scatterplot(df_clean, x=x_v, y=y_v, hue=hue_v, ax=ax)
                st.pyplot(fig)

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
                    key="mselect_pair_vars"
                )
                pair_hue = col_pp2.selectbox(
                    "Kategorisk gruppering (Hue) [Inkl. 0/1 Målkolonner]",
                    [None] + hue_options,
                    key="select_pair_hue"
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

                            pair_grid = sns.pairplot(df_pair_plot, vars=selected_pair_cols, hue=pair_hue, corner=True)
                            st.pyplot(pair_grid.fig)
                        except Exception as e:
                            st.error(f"Kunne ikke generere Pair Plot: {e}")
