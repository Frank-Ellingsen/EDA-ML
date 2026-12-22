"""PART II: Exploratory Data Analysis (EDA)."""
import io
import os

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

try:
    import pygwalker as pyg
    from pygwalker.api.streamlit import StreamlitRenderer
    HAS_PYGWALKER = True
except ImportError:
    HAS_PYGWALKER = False

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.analytics import (
    benford_first_digit_test,
    calculate_variances,
    run_isolation_forest,
)
from src.automated_eda import MAX_REPORT_ROWS, generate_sweetviz_report, generate_ydata_report
from src.feature_engineering import (
    apply_category_mapping,
    apply_curve_transformation,
    apply_datetime_features,
    apply_group_aggregation_features,
    apply_math_calculation,
)
from views.context import AppContext


def render(ctx: AppContext) -> None:
    df_clean = ctx.df_clean
    num_cols = ctx.num_cols
    cat_cols = ctx.cat_cols
    binary_target_cols = ctx.binary_target_cols
    low_card_num_cols = ctx.low_card_num_cols
    group_options = ctx.group_options
    active_file_path = ctx.active_file_path

    tab_slice, tab_auto, tab_prep, tab_duck = st.tabs([
        "📊 Data Grouping & Aggregations",
        "🧩 Interactive & Automated Reports",
        "🛠️ Modeling Preparation & Feature Engineering",
        "🦆 DuckDB SQL Workspace"
    ])

    # ---------------------------------------------------------------------
    # 1. Grouping & Aggregations
    # ---------------------------------------------------------------------
    with tab_slice:
        st.subheader("1. Data Slicing, Grouping & Multi-Aggregations")
        
        group_cols = st.multiselect("Select GroupBy Columns", group_options, key="mselect_group_cols")
        target_num_col = st.selectbox("Select Target Numeric Column", num_cols, key="select_group_target") if num_cols else None

        if group_cols and target_num_col:
            st.write("### Aggregation Summary Table")
            
            col_agg1, col_agg2 = st.columns([3, 1])
            agg_funcs = col_agg1.multiselect("Select Aggregation Functions", ["mean", "sum", "min", "max", "count", "nunique"], default=["mean", "count", "sum"], key="mselect_agg_funcs")
            style_mode = col_agg2.radio("Table Visual Highlight", ["Bar Highlight", "Color Gradient", "Plain Text"], key="radio_agg_style")

            if agg_funcs:
                grouped_df = df_clean.groupby(group_cols)[target_num_col].agg(agg_funcs).reset_index()
                
                if style_mode == "Bar Highlight":
                    st.dataframe(grouped_df.style.bar(subset=agg_funcs, color='#6baed6', vmin=0), width="stretch")
                elif style_mode == "Color Gradient":
                    st.dataframe(grouped_df.style.background_gradient(cmap='Blues', subset=agg_funcs), width="stretch")
                else:
                    st.dataframe(grouped_df, width="stretch")

                st.divider()
                st.write("### 📊 Visual Aggregation Chart")
                
                col_ch1, col_ch2 = st.columns([2, 1])
                selected_chart_metric = col_ch1.selectbox("Velg metrikk som skal plottes", agg_funcs, key="select_chart_metric")
                chart_type = col_ch2.radio("Graf-type", ["Bar Chart", "Line Trend Chart"], horizontal=True, key="radio_chart_type")

                plot_data = grouped_df.copy()
                if len(group_cols) > 1:
                    plot_data['Group_Label'] = plot_data[group_cols].astype(str).agg(' | '.join, axis=1)
                    x_group_col = 'Group_Label'
                else:
                    x_group_col = group_cols[0]

                fig_agg, ax_agg = plt.subplots(figsize=(9, max(4, len(plot_data) * 0.35)))
                sns.set_theme(style="whitegrid")

                if chart_type == "Bar Chart":
                    sns.barplot(data=plot_data, y=x_group_col, x=selected_chart_metric, palette="crest", ax=ax_agg)
                    ax_agg.set_title(f"{selected_chart_metric.capitalize()} av {target_num_col} per {', '.join(group_cols)}", fontweight='bold')
                else:
                    sns.lineplot(data=plot_data, x=x_group_col, y=selected_chart_metric, marker='o', color='#008080', lw=2, ax=ax_agg)
                    plt.xticks(rotation=45)
                    ax_agg.set_title(f"Trend: {selected_chart_metric.capitalize()} av {target_num_col}", fontweight='bold')

                plt.tight_layout()
                st.pyplot(fig_agg)

    # ---------------------------------------------------------------------
    # 2. Interactive & Automated Reports
    # ---------------------------------------------------------------------
    with tab_auto:
        st.subheader("2. Interactive PyGWalker & Automated HTML Profiling")
        
        report_choice = st.radio("Select Tool", ["PyGWalker Drag-and-Drop", "YData Profiling Report", "Sweetviz Report"], horizontal=True, key="radio_auto_report_choice")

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
            if len(df_clean) > MAX_REPORT_ROWS:
                st.caption(f"ℹ️ {len(df_clean):,} rader: rapporten bruker et tilfeldig utvalg på {MAX_REPORT_ROWS:,} rader for å holde minnebruken nede.")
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
            if len(df_clean) > MAX_REPORT_ROWS:
                st.caption(f"ℹ️ {len(df_clean):,} rader: rapporten bruker et tilfeldig utvalg på {MAX_REPORT_ROWS:,} rader for å holde minnebruken nede.")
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
            key="radio_prep_audit_mode"
        )

        if prep_mode == "Variance Analysis":
            if len(num_cols) >= 2:
                col1, col2 = st.columns(2)
                b_col = col1.selectbox("Budget Column", num_cols, index=0, key="select_audit_budget")
                a_col = col2.selectbox("Actual Column", num_cols, index=min(1, len(num_cols)-1), key="select_audit_actual")
                res_df = calculate_variances(df_clean, b_col, a_col)
                st.dataframe(res_df[['variance', 'variance_pct', 'status', 'exception_flag']].head(20))
            else:
                st.warning("Requires at least 2 numeric columns.")

        elif prep_mode == "Isolation Forest Outliers":
            if num_cols:
                scored_df = run_isolation_forest(df_clean, num_cols)
                st.write("Top Anomaly Candidates (Ranked by Isolation Forest):")
                st.dataframe(scored_df.head(10))

        elif prep_mode == "Benford's Law Test":
            if num_cols:
                target = st.selectbox("Select Amount Column", num_cols, key="select_benford_target")
                mad, counts, expected = benford_first_digit_test(df_clean[target])
                st.metric("Mean Absolute Deviation (MAD)", f"{mad:.4f}")

        # -----------------------------------------------------------------
        # Interactive Feature Engineering & Train/Test Split
        # -----------------------------------------------------------------
        st.divider()
        st.write("### ⚙️ Interactive Feature Engineering & Data Splitting")

        # 0. Target (y) and Feature (X) Selection
        st.write("#### 🎯 0. Target (y) & Feature (X) Selection")
        col_target, col_feats = st.columns([1, 2])

        all_cols_list = df_clean.columns.tolist()
        default_y_idx = 0
        if binary_target_cols:
            default_y_idx = all_cols_list.index(binary_target_cols[0])

        target_col = col_target.selectbox(
            "Select Target Variable (y)",
            [None] + all_cols_list,
            index=default_y_idx + 1 if all_cols_list else 0,
            key="select_target_y"
        )

        available_x_cols = [c for c in all_cols_list if c != target_col]
        feature_cols = col_feats.multiselect(
            "Select Feature Columns (X)",
            available_x_cols,
            default=available_x_cols,
            key="mselect_feature_cols_x"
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
            date_cols_fe = [c for c in all_cols_list if pd.api.types.is_datetime64_any_dtype(df_clean[c]) or 'date' in c.lower() or 'dato' in c.lower() or 'time' in c.lower()]

            with tab_fe_math:
                st.write("##### 📐 Mathematical Calculations Between Features")
                if len(num_cols_fe) >= 2:
                    cm1, cm2, cm3 = st.columns(3)
                    m_col1 = cm1.selectbox("Column A", num_cols_fe, index=0, key="fe_m_col1")
                    m_col2 = cm2.selectbox("Column B", num_cols_fe, index=min(1, len(num_cols_fe)-1), key="fe_m_col2")
                    m_op = cm3.selectbox("Operation", ["Add (+)", "Subtract (-)", "Multiply (*)", "Ratio / Division (/)"], key="fe_m_op")
                    
                    custom_m_name = st.text_input("Custom New Column Name (Optional)", key="fe_m_custom_name")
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
                    c_col = cc1.selectbox("Select Numeric Column", num_cols_fe, key="fe_c_col")
                    c_type = cc2.selectbox("Curve / Transform Type", ["Log (log1p)", "Square Root (sqrt)", "Square (x^2)", "Cube (x^3)", "Sigmoid (S-Curve)"], key="fe_c_type")
                    
                    custom_c_name = st.text_input("Custom Column Name (Optional)", key="fe_c_custom_name")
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
                    d_col_sel = st.selectbox("Select Date/Time Column", date_cols_fe, key="fe_d_col_sel")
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
                    g_group_col = gc1.selectbox("Group By Column (Category)", cat_cols_fe, key="fe_g_group_col")
                    g_num_col = gc2.selectbox("Value Column (Numeric)", num_cols_fe, key="fe_g_num_col")
                    g_agg_func = gc3.selectbox("Aggregation Function", ["mean", "sum", "std", "min", "max"], key="fe_g_agg_func")
                    g_include_diff = st.checkbox("Include Difference from Group Aggregation (val - group_agg)", value=True, key="fe_g_inc_diff")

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
                    m_cat_col = mc1.selectbox("Select Categorical Column", cat_cols_fe, key="fe_m_cat_col")
                    m_strategy = mc2.selectbox("Mapping Strategy", ["Frequency Encoding", "Ordinal Frequency Rank", "Target / Mean Encoding"], key="fe_m_strategy")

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
            st.write("#### 1. Categorical Encoding (X matrix)")
            apply_ohe = st.checkbox("Apply One-Hot Encoding (pd.get_dummies)", value=False, key="chk_ohe")
            cat_cols_in_x = df_x.select_dtypes(include=['object', 'category']).columns.tolist()
            if apply_ohe and cat_cols_in_x:
                cols_to_encode = st.multiselect("Select Categorical Columns to Encode", cat_cols_in_x, default=cat_cols_in_x, key="mselect_ohe_cols")
                
                enable_top_n = st.checkbox("🧹 Begrens til Topp-N kategorier (Rare Category Grouping)", value=False, help="Slår sammen sjeldne kategorier utenom Topp-N til 'Other' for å unngå eksplosjon i antall kolonner og redusere støy.", key="chk_top_n")
                if enable_top_n:
                    top_n_val = st.slider("Maks antall kategorier per felt (Topp N)", min_value=2, max_value=30, value=10, step=1, key="slider_top_n")
                    for c in cols_to_encode:
                        top_cats = df_x[c].value_counts().nlargest(top_n_val).index
                        df_x[c] = np.where(df_x[c].isin(top_cats), df_x[c].astype(str), 'Other')
                    st.caption(f"ℹ️ Sjeldne verdier utenom Topp-{top_n_val} ble slått sammen til 'Other'.")
                
                if cols_to_encode:
                    df_x = pd.get_dummies(df_x, columns=cols_to_encode, drop_first=True)
                    st.caption(f"✅ Enkodet {len(cols_to_encode)} kategoriske felt i X (Totalt {df_x.shape[1]} kolonner i X).")

        with col_fe2:
            st.write("#### 2. Feature Scaling (X matrix)")
            scaling_choice = st.selectbox("Select Scaling Method", ["None", "StandardScaler (Z-score)", "MinMaxScaler (0-1)"], key="select_scaling_method")

            num_cols_in_x = df_x.select_dtypes(include=['number']).columns.tolist()
            if scaling_choice != "None" and num_cols_in_x:
                cols_to_scale = st.multiselect("Select Numeric Columns to Scale", num_cols_in_x, default=num_cols_in_x, key="mselect_scale_cols")
                if cols_to_scale:
                    scaler = StandardScaler() if scaling_choice == "StandardScaler (Z-score)" else MinMaxScaler()
                    df_x[cols_to_scale] = scaler.fit_transform(df_x[cols_to_scale])
                    st.caption(f"✅ Brukte {scaling_choice} på {len(cols_to_scale)} numeriske felt i X.")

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
        st.write("#### ✂️ 3. Data Splitting Strategy (2-Way vs 3-Way Split)")
        enable_split = st.checkbox("Aktiver Data Splitting", value=True, key="chk_enable_split")

        split_mode = "2-Way Split (Train / Test)"
        if enable_split:
            split_mode = st.radio(
                "Velg oppdelingsstruktur",
                ["2-Way Split (Train / Test)", "3-Way Split (Train / Validation / Test)"],
                horizontal=True,
                key="radio_split_mode"
            )

        X_train, X_val, X_test = None, None, None
        y_train, y_val, y_test = None, None, None
        train_df, val_df, test_df = None, None, None

        if enable_split and not df_x.empty:
            random_seed = st.number_input("Random State (Seed)", min_value=0, max_value=9999, value=42, key="num_random_seed")

            if split_mode == "2-Way Split (Train / Test)":
                col_sp1, _ = st.columns(2)
                test_ratio = col_sp1.slider("Test Størrelse (%)", min_value=10, max_value=50, value=20, step=5, key="slider_test_ratio_2w")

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
                val_ratio = col_3w1.slider("Valideringsstørrelse (%)", min_value=10, max_value=30, value=15, step=5, key="slider_val_ratio_3w")
                test_ratio = col_3w2.slider("Teststørrelse (%)", min_value=10, max_value=30, value=15, step=5, key="slider_test_ratio_3w")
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

        st.write("#### 📊 Preview of Final ML Matrix (X & y)")
        st.dataframe(df_ml.head(10), width="stretch")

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
                    dl_x1.download_button("📥 X_train.parquet", b_xtrain, f"{base_file_name}_X_train.parquet", "application/octet-stream", width="stretch", key="dl_xtrain_2w")

                    b_xtest = io.BytesIO()
                    X_test.to_parquet(b_xtest, index=False)
                    b_xtest.seek(0)
                    dl_x2.download_button("📥 X_test.parquet", b_xtest, f"{base_file_name}_X_test.parquet", "application/octet-stream", width="stretch", key="dl_xtest_2w")

                    b_ytrain = io.BytesIO()
                    pd.DataFrame({target_col: y_train}).to_parquet(b_ytrain, index=False)
                    b_ytrain.seek(0)
                    dl_y1.download_button("📥 y_train.parquet", b_ytrain, f"{base_file_name}_y_train.parquet", "application/octet-stream", width="stretch", key="dl_ytrain_2w")

                    b_ytest = io.BytesIO()
                    pd.DataFrame({target_col: y_test}).to_parquet(b_ytest, index=False)
                    b_ytest.seek(0)
                    dl_y2.download_button("📥 y_test.parquet", b_ytest, f"{base_file_name}_y_test.parquet", "application/octet-stream", width="stretch", key="dl_ytest_2w")

                st.write("##### 📊 Combined Datasets (Train / Test / Full ML)")
                dl_col1, dl_col2, dl_col3 = st.columns(3)

                b_train = io.BytesIO()
                train_df.to_parquet(b_train, index=False)
                b_train.seek(0)
                dl_col1.download_button("📥 Combined Train Set (.parquet)", b_train, f"{base_file_name}_train.parquet", "application/octet-stream", width="stretch", key="dl_train_parquet_2w")

                b_test = io.BytesIO()
                test_df.to_parquet(b_test, index=False)
                b_test.seek(0)
                dl_col2.download_button("📥 Combined Test Set (.parquet)", b_test, f"{base_file_name}_test.parquet", "application/octet-stream", width="stretch", key="dl_test_parquet_2w")

                b_full = io.BytesIO()
                df_ml.to_parquet(b_full, index=False)
                b_full.seek(0)
                dl_col3.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", width="stretch", key="dl_full_parquet_2w")

            else:  # 3-Way Split Download
                if df_y is not None and X_train is not None and X_val is not None:
                    st.write("##### 📦 Separated Matrices (6 Parquet Files)")
                    dl3_x1, dl3_x2, dl3_x3 = st.columns(3)
                    dl3_y1, dl3_y2, dl3_y3 = st.columns(3)

                    b_xtrain = io.BytesIO()
                    X_train.to_parquet(b_xtrain, index=False)
                    b_xtrain.seek(0)
                    dl3_x1.download_button("📥 X_train.parquet", b_xtrain, f"{base_file_name}_X_train.parquet", "application/octet-stream", width="stretch", key="dl_xtrain_3w")

                    b_xval = io.BytesIO()
                    X_val.to_parquet(b_xval, index=False)
                    b_xval.seek(0)
                    dl3_x2.download_button("📥 X_val.parquet", b_xval, f"{base_file_name}_X_val.parquet", "application/octet-stream", width="stretch", key="dl_xval_3w")

                    b_xtest = io.BytesIO()
                    X_test.to_parquet(b_xtest, index=False)
                    b_xtest.seek(0)
                    dl3_x3.download_button("📥 X_test.parquet", b_xtest, f"{base_file_name}_X_test.parquet", "application/octet-stream", width="stretch", key="dl_xtest_3w")

                    b_ytrain = io.BytesIO()
                    pd.DataFrame({target_col: y_train}).to_parquet(b_ytrain, index=False)
                    b_ytrain.seek(0)
                    dl3_y1.download_button("📥 y_train.parquet", b_ytrain, f"{base_file_name}_y_train.parquet", "application/octet-stream", width="stretch", key="dl_ytrain_3w")

                    b_yval = io.BytesIO()
                    pd.DataFrame({target_col: y_val}).to_parquet(b_yval, index=False)
                    b_yval.seek(0)
                    dl3_y2.download_button("📥 y_val.parquet", b_yval, f"{base_file_name}_y_val.parquet", "application/octet-stream", width="stretch", key="dl_yval_3w")

                    b_ytest = io.BytesIO()
                    pd.DataFrame({target_col: y_test}).to_parquet(b_ytest, index=False)
                    b_ytest.seek(0)
                    dl3_y3.download_button("📥 y_test.parquet", b_ytest, f"{base_file_name}_y_test.parquet", "application/octet-stream", width="stretch", key="dl_ytest_3w")

                st.write("##### 📊 Combined Datasets (Train / Val / Test / Full ML)")
                dl3_c1, dl3_c2, dl3_c3, dl3_c4 = st.columns(4)

                b_train = io.BytesIO()
                train_df.to_parquet(b_train, index=False)
                b_train.seek(0)
                dl3_c1.download_button("📥 Combined Train (.parquet)", b_train, f"{base_file_name}_train.parquet", "application/octet-stream", width="stretch", key="dl_train_p_3w")

                b_val = io.BytesIO()
                val_df.to_parquet(b_val, index=False)
                b_val.seek(0)
                dl3_c2.download_button("📥 Combined Val (.parquet)", b_val, f"{base_file_name}_val.parquet", "application/octet-stream", width="stretch", key="dl_val_p_3w")

                b_test = io.BytesIO()
                test_df.to_parquet(b_test, index=False)
                b_test.seek(0)
                dl3_c3.download_button("📥 Combined Test (.parquet)", b_test, f"{base_file_name}_test.parquet", "application/octet-stream", width="stretch", key="dl_test_p_3w")

                b_full = io.BytesIO()
                df_ml.to_parquet(b_full, index=False)
                b_full.seek(0)
                dl3_c4.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", width="stretch", key="dl_full_p_3w")

        else:
            b_full = io.BytesIO()
            df_ml.to_parquet(b_full, index=False)
            b_full.seek(0)
            st.download_button("📥 Full ML Set (.parquet)", b_full, f"{base_file_name}_full_ml.parquet", "application/octet-stream", width="stretch", key="dl_full_parquet_nosplit")

    # ---------------------------------------------------------------------
    # 4. DuckDB SQL Workspace
    # ---------------------------------------------------------------------
    with tab_duck:
        st.subheader("4. DuckDB On-Demand SQL Query Engine")
        st.dataframe(pd.DataFrame({"Column": df_clean.columns, "Parsed Datatype": df_clean.dtypes.astype(str)}), width="stretch")
        
        user_query = st.text_area("SQL Query (Table name: 'df_clean')", value="SELECT * FROM df_clean LIMIT 10", key="txt_duckdb_query")
        if st.button("Run SQL Query", key="btn_run_duckdb"):
            try:
                res = duckdb.query(user_query).df()
                st.dataframe(res)
            except Exception as e:
                st.error(f"SQL Error: {e}")
