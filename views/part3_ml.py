"""PART III: Machine Learning Suite."""
import io
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from src.data_pipeline import run_cleaning_pipeline
from src.machine_learning import (
    predict_on_unseen_data,
    run_dbscan_clustering,
    run_kmeans_clustering,
    run_pca_decomposition,
    run_pycaret_automl_experiment,
    train_and_eval_classifier,
    train_and_eval_regressor,
)
from views.context import AppContext


def render(ctx: AppContext) -> None:
    df_clean = ctx.df_clean
    num_cols = ctx.num_cols
    cat_cols = ctx.cat_cols

    tab_ml_cls, tab_ml_reg, tab_ml_uns, tab_ml_pred, tab_ml_pycaret = st.tabs([
        "🎯 Supervised Classification",
        "📈 Supervised Regression",
        "🔍 Unsupervised Learning & PCA",
        "🔮 Batch Prediction on Unseen Data",
        "🤖 PyCaret AutoML & Documentation"
    ])

    # ---------------------------------------------------------------------
    # 1. Supervised Classification
    # ---------------------------------------------------------------------
    with tab_ml_cls:
        st.subheader("1. Supervised Classification Modeling")
        st.markdown("Forutsig diskrete kategorier eller binære utfall (Ref: *Data Science in Python - Classification*).")

        col_c1, col_c2 = st.columns(2)
        cls_target = col_c1.selectbox("Velg Målkolonne (Target y)", num_cols + cat_cols, index=0, key="ml_cls_target")
        cls_algo = col_c2.selectbox(
            "Velg Klassifiseringsalgoritme",
            ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes", "Voting Classifier (Soft Ensemble)"],
            key="ml_cls_algo"
        )

        available_feats = [c for c in df_clean.columns if c != cls_target]
        cls_features = st.multiselect("Velg Forklaringsvariabler (Features X)", available_feats, default=available_feats[:min(5, len(available_feats))], key="ml_cls_features")

        st.divider()
        col_m_mode, col_m_thresh = st.columns(2)
        
        with col_m_mode:
            st.write("#### 🎛️ Klassifiseringsmodus & Beslutningsterskel")
            cls_mode = st.radio(
                "Velg prediksjonsmodus",
                ["Hard Classification (Standard argmax / 0.50 Terskel)", "Soft Classification (Justerbar Sannsynlighetsterskel)"],
                key="radio_cls_mode"
            )

        with col_m_thresh:
            threshold_val = 0.50
            if "Soft Classification" in cls_mode:
                threshold_val = st.slider(
                    "Beslutningsterskel (Decision Threshold)",
                    min_value=0.05, max_value=0.95, value=0.50, step=0.02,
                    key="slider_cls_threshold"
                )
                st.caption("💡 **Forklaring på terskeljustering:** Senk terskelen (f.eks. til 0.20) dersom du ønsker å fange opp flere positive tilfeller og redusere Falske Negativer (FN / Type II feil i avviks- og svindelrevisjon).")

        st.divider()
        selected_ensemble_models = ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"]
        if "Voting" in cls_algo or "Ensemble" in cls_algo:
            st.write("#### 🤝 Ensemble Base Model Selection (Voting='soft')")
            selected_ensemble_models = st.multiselect(
                "Velg 3 Basemodeller til Soft Voting Ensemble",
                ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes"],
                default=["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"],
                key="mselect_ensemble_base_models"
            )
            st.caption("💡 **Soft Voting Ensemble (voting='soft'):** Kombinerer predikerte sannsynligheter P(Y=1) på tvers av de 3 valgte modellene (*Ref: Data Science in Python - Classification.pdf*).")

        col_hp1, col_hp2 = st.columns(2)

        with col_hp1:
            st.write("#### ⚡ Hyperparameter Search & Tuning")
            use_grid_search = st.checkbox("Kjør Automatisk Hyperparametersøk (GridSearchCV)", value=False, key="chk_grid_search")

        with col_hp2:
            cv_folds_val = 5
            C_val = 1.0
            max_depth_val = 5
            n_est_val = 100
            n_neighbors_val = 5

            if use_grid_search and "Voting" not in cls_algo:
                cv_folds_val = st.slider("Cross-Validation Folds (k-fold)", 3, 10, 5, key="slider_cv")
            else:
                if cls_algo in ["Logistic Regression"]:
                    C_val = st.slider("Regulariseringsstyrke (C)", 0.01, 10.0, 1.0, 0.05, key="hp_C")
                elif cls_algo in ["Decision Tree", "Random Forest"]:
                    max_depth_val = st.slider("Maks Trædybde (max_depth)", 1, 20, 5, key="hp_max_depth")
                    if cls_algo == "Random Forest":
                        n_est_val = st.slider("Antall Trær (n_estimators)", 10, 300, 100, 10, key="hp_n_est")
                elif cls_algo in ["K-Nearest Neighbors (KNN)"]:
                    n_neighbors_val = st.slider("Antall Naboer (k)", 1, 15, 5, key="hp_knn_k")

        if st.button("🚀 Trene Modell & Evaluer", key="btn_run_cls"):
            if not cls_features:
                st.error("Velg minst 1 feature-kolonne.")
            else:
                with st.spinner("Trener klassifiseringsmodell..."):
                    try:
                        df_ml_input = df_clean[cls_features + [cls_target]].dropna()
                        X_in = pd.get_dummies(df_ml_input[cls_features], drop_first=True)
                        y_in = df_ml_input[cls_target]

                        res = train_and_eval_classifier(
                            X_in, y_in,
                            model_name=cls_algo,
                            grid_search=use_grid_search,
                            cv_folds=cv_folds_val,
                            threshold=threshold_val,
                            classification_mode="Soft Classification" if "Soft" in cls_mode else "Hard Classification",
                            ensemble_models=selected_ensemble_models,
                            voting="soft",
                            C=C_val,
                            max_depth=max_depth_val,
                            n_estimators=n_est_val,
                            n_neighbors=n_neighbors_val
                        )

                        st.success(f"✅ {cls_algo} ble trent med suksess!")

                        # Store active model in session state for unseen data scoring
                        st.session_state['active_trained_model'] = {
                            'model': res['model'],
                            'model_name': cls_algo,
                            'target_col': cls_target,
                            'feature_cols': res['feature_cols'],
                            'is_classification': True,
                            'best_params': res.get('best_params'),
                            'best_cv_score': res.get('best_cv_score'),
                            'threshold': threshold_val,
                            'metrics': res['metrics']
                        }

                        if use_grid_search and res.get('best_params'):
                            st.info(f"🎯 **Beste Hyperparametre (GridSearch CV):** `{res['best_params']}` | **CV F1-Score:** `{res['best_cv_score']:.4f}`")
                        elif res.get('best_params'):
                            st.info(f"🎯 **Valgte Hyperparametre:** `{res['best_params']}`")

                        # Metrics Cards
                        m = res['metrics']
                        col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
                        col_m1.metric("Accuracy", f"{m['Accuracy']:.3f}")
                        col_m2.metric("Precision", f"{m['Precision']:.3f}")
                        col_m3.metric("Recall (Sens.)", f"{m['Recall']:.3f}")
                        col_m4.metric("Specificity", f"{m['Specificity']:.3f}")
                        col_m5.metric("F1-Score", f"{m['F1-Score']:.3f}")
                        col_m6.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}" if m['ROC-AUC'] is not None else "N/A")

                        # Audit Error Matrix (FN vs FP)
                        st.markdown("#### 🛡️ Revisor Audit & Feilmatrise (FN vs FP)")
                        col_fn1, col_fn2, col_fn3, col_fn4 = st.columns(4)
                        col_fn1.metric("True Positives (TP)", f"{m['True Positives (TP)']}")
                        col_fn2.metric("False Negatives (FN - Type II)", f"{m['False Negatives (FN)']}", delta="⚠️ Risiko (Mislikt avvik)" if m['False Negatives (FN)'] > 0 else "Ingen FN", delta_color="inverse")
                        col_fn3.metric("False Positives (FP - Type I)", f"{m['False Positives (FP)']}", delta="Falsk alarm" if m['False Positives (FP)'] > 0 else "Ingen FP", delta_color="off")
                        col_fn4.metric("True Negatives (TN)", f"{m['True Negatives (TN)']}")

                        # Visualizations Tabs
                        st.write("#### 📊 Modellgrafikk & Diagnostikk")
                        t_cm, t_roc, t_pr, t_thresh, t_elbow, t_feat = st.tabs([
                            "🧱 Confusion Matrix",
                            "📈 ROC-Kurve",
                            "🎯 Precision-Recall Kurve",
                            "⚖️ Threshold Tradeoff (FP vs FN)",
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
                                st.pyplot(res.get('fig_thresh'))
                            else:
                                st.info("Threshold tradeoff diagram krever binært mål og sannsynlighetsmodell.")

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
                                st.dataframe(res['feature_importance'], width="stretch")
                            else:
                                st.info("Ingen eksplisitte featurer eller koeffisienter tilgjengelig for denne modellen.")

                    except Exception as e:
                        st.error(f"Feil under modelltrening: {e}")



    # -------------------------------------------------------------------- Anders
    # 2. Supervised Regression
    # --------------------------------------------------------------------
    with tab_ml_reg:
        st.subheader("2. Supervised Regression Modeling")
        st.markdown("Prediker kontinuerlige numeriske verdier (Ref: *Data Science in Python - Regression*).")

        col_r1, col_r2 = st.columns(2)
        reg_target = col_r1.selectbox("Velg Målkolonne (Target y)", num_cols, index=0 if num_cols else None, key="ml_reg_target")
        reg_algo = col_r2.selectbox(
            "Velg Regresjonsmodell",
            ["Linear Regression (OLS)", "Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression"],
            key="ml_reg_algo"
        )

        available_r_feats = [c for c in num_cols if c != reg_target]
        reg_features = st.multiselect("Velg Forklaringsvariabler (Features X)", available_r_feats, default=available_r_feats[:min(5, len(available_r_feats))], key="ml_reg_features")

        col_rhp1, col_rhp2 = st.columns(2)
        alpha_val = 1.0
        l1_ratio_val = 0.5
        if reg_algo in ["Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression"]:
            alpha_val = col_rhp1.slider("Regulariseringsfaktor (alpha)", 0.01, 20.0, 1.0, 0.1, key="reg_alpha")
            if reg_algo == "ElasticNet Regression":
                l1_ratio_val = col_rhp2.slider("L1 Ratio (Lasso/Ridge mix)", 0.0, 1.0, 0.5, 0.05, key="reg_l1_ratio")

        if st.button("🚀 Trene Regresjonsmodell", key="btn_run_reg"):
            if not reg_features:
                st.error("Velg minst 1 feature-kolonne.")
            else:
                with st.spinner("Trener regresjonsmodell..."):
                    try:
                        df_reg_input = df_clean[reg_features + [reg_target]].dropna()
                        X_rin = df_reg_input[reg_features]
                        y_rin = df_reg_input[reg_target]

                        X_rtr, X_rte, y_rtr, y_rte = train_test_split(
                            X_rin, y_rin, test_size=0.2, random_state=42
                        )
                        res_r = train_and_eval_regressor(
                            X_rtr, X_rte, y_rtr, y_rte,
                            model_type=reg_algo,
                            params={"alpha": alpha_val, "l1_ratio": l1_ratio_val},
                        )

                        st.success(f"✅ {reg_algo} ble trent med suksess!")

                        # Store active model in session state
                        st.session_state['active_trained_model'] = {
                            'model': res_r['model'],
                            'model_name': reg_algo,
                            'target_col': reg_target,
                            'feature_cols': res_r['feature_cols'],
                            'is_classification': False,
                            'best_params': {'alpha': alpha_val, 'l1_ratio': l1_ratio_val},
                            'metrics': res_r['metrics']
                        }

                        # Metrics
                        rm = res_r['metrics']
                        col_rm1, col_rm2, col_rm3, col_rm4, col_rm5 = st.columns(5)
                        col_rm1.metric("R² Score", f"{rm['R-squared (R2)']:.4f}")
                        col_rm2.metric("Adjusted R²", f"{rm['Adjusted R2']:.4f}")
                        col_rm3.metric("MAE", f"{rm['MAE']:.4f}")
                        col_rm4.metric("MSE", f"{rm['MSE']:.4f}")
                        col_rm5.metric("RMSE", f"{rm['RMSE']:.4f}")

                        # Actual vs Predicted & Residual Plots
                        col_rp1, col_rp2 = st.columns(2)

                        with col_rp1:
                            st.write("#### 🎯 Actual vs. Predicted")
                            fig_act, ax_act = plt.subplots(figsize=(4.5, 3.5))
                            ax_act.scatter(res_r['y_test'], res_r['y_pred'], alpha=0.6, color='#1f77b4')
                            min_val = min(res_r['y_test'].min(), res_r['y_pred'].min())
                            max_val = max(res_r['y_test'].max(), res_r['y_pred'].max())
                            ax_act.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Fit')
                            ax_act.set_xlabel("Actual Values")
                            ax_act.set_ylabel("Predicted Values")
                            ax_act.legend()
                            st.pyplot(fig_act)

                        with col_rp2:
                            st.write("#### 📉 Residual Plot")
                            fig_res, ax_res = plt.subplots(figsize=(4.5, 3.5))
                            residuals = res_r['y_test'] - res_r['y_pred']
                            ax_res.scatter(res_r['y_pred'], residuals, alpha=0.6, color='#2ca02c')
                            ax_res.axhline(0, color='red', linestyle='--')
                            ax_res.set_xlabel("Predicted Values")
                            ax_res.set_ylabel("Residuals")
                            st.pyplot(fig_res)

                    except Exception as e:
                        st.error(f"Feil under regresjonstrening: {e}")

    # --------------------------------------------------------------------
    # 3. Unsupervised Learning & PCA
    # --------------------------------------------------------------------
    with tab_ml_uns:
        st.subheader("3. Unsupervised Learning, Clustering & Dimensionality Reduction")
        st.markdown("Applikasjoner for klyngeanalyse og dimensjonsreduksjon uten fasit (Ref: *Data Science in Python - Unsupervised Learning*).")

        uns_algo = st.selectbox("Velg Metodikk", ["K-Means Clustering", "DBSCAN Density Clustering", "PCA Dimensionality Reduction"], key="select_uns_algo")
        uns_features = st.multiselect("Velg Numeriske Variabler til Analysen", num_cols, default=num_cols[:min(4, len(num_cols))], key="mselect_uns_feats")

        if uns_algo == "K-Means Clustering":
            k_val = st.slider("Antall Klynger (k)", 2, 10, 3, key="kmeans_k")
            if st.button("🚀 Kjøre K-Means", key="btn_run_kmeans"):
                if len(uns_features) < 2:
                    st.error("Velg minst 2 variabler.")
                else:
                    df_k = df_clean[uns_features].dropna()
                    res_k = run_kmeans_clustering(df_k, uns_features, k=k_val)
                    st.success(f"K-Means fullført! Silhouette Score: {res_k['silhouette_score']:.4f}")
                    
                    col_kp1, col_kp2 = st.columns(2)
                    with col_kp1:
                        st.write("#### 📍 K-Means 2D PCA Clusters")
                        st.pyplot(res_k['fig'])
                    with col_kp2:
                        st.write("#### 📉 K-Means Elbow Plot (Inertia vs. k)")
                        st.pyplot(res_k['fig_elbow'])

                    col_ks1, col_ks2 = st.columns(2)
                    with col_ks1:
                        st.write("#### 📊 Klynge-størrelser")
                        st.dataframe(pd.Series(res_k['labels']).value_counts().reset_index())
                    with col_ks2:
                        st.write("#### 🎯 Klynge-sentroider (Gjennomsnitt per klynge)")
                        st.dataframe(res_k['centroids'])

        elif uns_algo == "DBSCAN Density Clustering":
            col_db1, col_db2 = st.columns(2)
            eps_val = col_db1.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1, key="dbscan_eps")
            min_samples_val = col_db2.slider("Min Samples", 2, 20, 5, key="dbscan_min_samples")

            if st.button("🚀 Kjøre DBSCAN", key="btn_run_dbscan"):
                if len(uns_features) < 2:
                    st.error("Velg minst 2 variabler.")
                else:
                    df_db = df_clean[uns_features].dropna()
                    res_db = run_dbscan_clustering(df_db, uns_features, eps=eps_val, min_samples=min_samples_val)
                    st.success(f"DBSCAN fullført! Antall klynger: {res_db['n_clusters']} | Outliers/Støy: {res_db['n_noise']}")
                    st.write("#### 📊 Fordeling av Klynger & Støy (-1)")
                    st.dataframe(pd.Series(res_db['labels']).value_counts().reset_index())

        elif uns_algo == "PCA Dimensionality Reduction":
            n_comp = st.slider("Antall Hovedkomponenter", 2, min(10, len(num_cols)), 2, key="pca_n_comp")
            if st.button("🚀 Kjøre PCA", key="btn_run_pca"):
                if len(uns_features) < 2:
                    st.error("Velg minst 2 variabler.")
                else:
                    df_pca = df_clean[uns_features].dropna()
                    res_p = run_pca_decomposition(df_pca, uns_features, n_components=n_comp)
                    st.success(f"PCA fullført! Totalt forklart varians: {res_p['total_explained_variance']*100:.2f}%")
                    
                    st.write("#### 📊 Forklart Variansandel per Komponent")
                    st.dataframe(pd.DataFrame({
                        "Komponent": [f"PC{i+1}" for i in range(n_comp)],
                        "Explained Variance Ratio": res_p['explained_variance_ratio'],
                        "Forklart %": [f"{v*100:.2f}%" for v in res_p['explained_variance_ratio']]
                    }))

    # ---------------------------------------------------------------------
    # 4. Batch Prediction on Unseen Data
    # ---------------------------------------------------------------------
    with tab_ml_pred:
        st.subheader("4. Batch Prediction & Scoring on Unseen Data")
        st.markdown("""
        **Generer prediksjoner på helt nye usette data:**
        1. Last inn en ny fil (CSV, Excel, Parquet) med samme struktur som treningsdataene.
        2. Appen kjører automatisk datarensing, parsing og One-Hot Encoding på feltene.
        3. Den aktive trained modellen (fra Classification eller Regression) anvendes.
        4. Resultatene (predikert klasse, sannsynlighet, eller predikert verdi) legges til som nye kolonner for nedlasting.
        """)

        if 'active_trained_model' not in st.session_state:
            st.info("ℹ️ Ingen aktiv modell er opprettet ennå. Vennligst tren en klassifiserings- eller regresjonsmodell under fanene 🎯 Classification eller 📈 Regression først.")
        else:
            info = st.session_state['active_trained_model']
            st.success(f"✅ **Aktiv Trenet Modell:** `{info['model_name']}` | Målvariabel: `{info['target_col']}` | Forventede Features: `{len(info['feature_cols'])}`")
            
            if info.get('best_params'):
                st.info(f"🎯 **Aktiv Modell Hyperparametre:** `{info['best_params']}`")

            unseen_file = st.file_uploader("📂 Last inn nytt usett datasett (CSV, XLSX, Parquet)", type=["csv", "xlsx", "parquet"], key="uploader_unseen_file")

            if unseen_file:
                u_path = os.path.join("data", f"unseen_{unseen_file.name}")
                with open(u_path, "wb") as f:
                    f.write(unseen_file.getbuffer())

                unseen_clean_df, _, _ = run_cleaning_pipeline(u_path)

                with st.spinner("Kjører prediksjon på usett datasett..."):
                    try:
                        scored_df = predict_on_unseen_data(
                            model=info['model'],
                            expected_feature_cols=info['feature_cols'],
                            unseen_df=unseen_clean_df,
                            target_col=info['target_col'],
                            is_classification=info['is_classification'],
                            threshold=info.get('threshold', 0.50)
                        )

                        st.success(f"🎉 Scoring fullført! Predikert {len(scored_df)} rader.")

                        p_col = f"Predicted_{info['target_col']}"
                        if p_col in scored_df.columns:
                            st.write("#### 📊 Oppsummering av Prediksjoner")
                            if info['is_classification']:
                                st.dataframe(scored_df[p_col].value_counts().reset_index(), width="stretch")
                            else:
                                st.write(scored_df[p_col].describe().to_frame().T)

                        st.write("#### 📋 Forhåndsvisning av Scoret Datasett")
                        st.dataframe(scored_df.head(20), width="stretch")

                        st.write("#### 📥 Last Ned Scoret Datasett")
                        dl_col1, dl_col2 = st.columns(2)

                        csv_bytes = scored_df.to_csv(index=False).encode("utf-8-sig")
                        dl_col1.download_button(
                            "📥 Last ned som CSV (.csv)",
                            csv_bytes,
                            f"scored_{unseen_file.name}.csv",
                            "text/csv",
                            width="stretch",
                            key="dl_scored_csv"
                        )

                        b_pq = io.BytesIO()
                        scored_df.to_parquet(b_pq, index=False)
                        b_pq.seek(0)
                        dl_col2.download_button(
                            "📥 Last ned som Parquet (.parquet)",
                            b_pq,
                            f"scored_{unseen_file.name}.parquet",
                            "application/octet-stream",
                            width="stretch",
                            key="dl_scored_parquet"
                        )

                    except Exception as e:
                        st.error(f"Feil under prediksjon: {e}")

    # ---------------------------------------------------------------------
    # 5. PyCaret Automated Machine Learning (AutoML) & Interactive Documentation
    # ---------------------------------------------------------------------
    with tab_ml_pycaret:
        st.subheader("5. PyCaret Automated Machine Learning (AutoML) & Interactive Documentation")
        st.markdown("""
        **PyCaret** is an open-source, low-code machine learning library in Python that automates machine learning workflows.
        It provides automated experiment setup (`setup`), multi-model evaluation (`compare_models`), hyperparameter optimization (`tune_model`), 
        automated visual diagnostics (`plot_model`), batch scoring (`predict_model`), and model persistence (`save_model`).
        """)

        py_sub_tab1, py_sub_tab2 = st.tabs([
            "🚀 PyCaret AutoML Experiment Engine",
            "📚 PyCaret Documentation & Cheat Sheet"
        ])

        with py_sub_tab1:
            st.write("### ⚡ Automated Machine Learning (AutoML) Experiment Engine")
            
            col_py1, col_py2 = st.columns(2)
            py_task_type = col_py1.selectbox("Select Machine Learning Task", ["Classification", "Regression"], key="select_pycaret_task")
            
            target_options = num_cols + cat_cols if (num_cols + cat_cols) else df_clean.columns.tolist()
            py_target = col_py2.selectbox("Select Target Variable (y)", target_options, index=0 if target_options else None, key="select_pycaret_target")

            available_py_feats = [c for c in df_clean.columns if c != py_target]
            py_features = st.multiselect("Select Feature Columns (X) [Leave default for ALL features]", available_py_feats, default=available_py_feats[:min(10, len(available_py_feats))], key="mselect_pycaret_feats")

            col_pys1, col_pys2 = st.columns(2)
            py_folds = col_pys1.slider("Cross-Validation Folds (k-fold)", min_value=3, max_value=10, value=5, key="slider_pycaret_fold")
            py_seed = col_pys2.number_input("Session Random Seed", min_value=0, max_value=9999, value=42, key="num_pycaret_seed")

            if st.button("🚀 Run AutoML Experiment", key="btn_run_pycaret"):
                if not py_target:
                    st.error("Please select a target variable (y).")
                else:
                    with st.spinner("Running AutoML Experiment & Comparing Models..."):
                        try:
                            res_auto = run_pycaret_automl_experiment(
                                df=df_clean,
                                target_col=py_target,
                                task_type=py_task_type,
                                selected_features=py_features,
                                session_id=int(py_seed),
                                fold=int(py_folds)
                            )

                            engine_type = res_auto['engine']
                            if engine_type == "PyCaret":
                                st.success("✅ **PyCaret AutoML Experiment Completed Successfully!**")
                            else:
                                st.success("✅ **AutoML Leaderboard Generated Successfully!** *(Using Scikit-Learn AutoML Engine)*")
                                st.caption("💡 *Note: To use native PyCaret features directly in your local terminal, install PyCaret via `pip install pycaret`.*")

                            if res_auto.get('dropped_features'):
                                st.warning(
                                    "Utelatt pga. for mange kategorinivåer (one-hot-eksplosjon): "
                                    + ", ".join(res_auto['dropped_features'])
                                )
                            st.write("#### 🏆 AutoML Model Comparison Leaderboard")
                            st.dataframe(res_auto['leaderboard'], width="stretch")

                            if res_auto.get('best_model') is not None:
                                best_m = res_auto['best_model']
                                m_name = res_auto.get('best_model_name', getattr(best_m, '__class__', type(best_m)).__name__)
                                
                                st.divider()
                                st.write(f"### 🎉 Winning Model: **{m_name}**")
                                st.info(f"✅ `{m_name}` has been saved as your active session model! You can now navigate to the **🔮 Batch Prediction on Unseen Data** tab to score new datasets.")

                                # Save active model into session state
                                st.session_state['active_trained_model'] = {
                                    'model': best_m,
                                    'model_name': f"AutoML Winner: {m_name}",
                                    'target_col': py_target,
                                    'feature_cols': res_auto.get('feature_cols', py_features),
                                    'is_classification': (py_task_type == "Classification"),
                                    'best_params': res_auto.get('best_params'),
                                    'metrics': res_auto.get('metrics')
                                }

                                # 1. Display Winning Model Parameters / Hyperparameters
                                st.write("#### ⚙️ Winning Model Hyperparameters (`get_params()`)")
                                if res_auto.get('best_params'):
                                    with st.expander("🔍 View Detailed Winning Model Hyperparameters", expanded=True):
                                        params_df = pd.DataFrame(
                                            list(res_auto['best_params'].items()),
                                            columns=["Hyperparameter", "Configured Value"]
                                        ).astype(str)
                                        st.dataframe(params_df, width="stretch")

                                # 2. Display Evaluation & Metrics Reporting
                                st.write("#### 📊 Winning Model Evaluation & Diagnostics")
                                if py_task_type == "Classification":
                                    m = res_auto['metrics']
                                    col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
                                    col_m1.metric("Accuracy", f"{m['Accuracy']:.3f}")
                                    col_m2.metric("Precision", f"{m['Precision']:.3f}")
                                    col_m3.metric("Recall (Sens.)", f"{m['Recall']:.3f}")
                                    col_m4.metric("Specificity", f"{m['Specificity']:.3f}")
                                    col_m5.metric("F1-Score", f"{m['F1-Score']:.3f}")
                                    col_m6.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}" if m['ROC-AUC'] is not None else "N/A")

                                    # Audit Error Matrix (FN vs FP)
                                    st.markdown("#### 🛡️ Revisor Audit & Feilmatrise (FN vs FP)")
                                    col_fn1, col_fn2, col_fn3, col_fn4 = st.columns(4)
                                    col_fn1.metric("True Positives (TP)", f"{m.get('True Positives (TP)', m.get('TP', 0))}")
                                    col_fn2.metric("False Negatives (FN - Type II)", f"{m.get('False Negatives (FN)', m.get('FN', 0))}", delta="⚠️ Risiko (Mislikt avvik)" if m.get('False Negatives (FN)', 0) > 0 else "Ingen FN", delta_color="inverse")
                                    col_fn3.metric("False Positives (FP - Type I)", f"{m.get('False Positives (FP)', m.get('FP', 0))}", delta="Falsk alarm" if m.get('False Positives (FP)', 0) > 0 else "Ingen FP", delta_color="off")
                                    col_fn4.metric("True Negatives (TN)", f"{m.get('True Negatives (TN)', m.get('TN', 0))}")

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
                                    col_rm1.metric("R² Score", f"{rm['R-squared (R2)']:.4f}")
                                    col_rm2.metric("Adjusted R²", f"{rm['Adjusted R2']:.4f}")
                                    col_rm3.metric("MAE", f"{rm['MAE']:.4f}")
                                    col_rm4.metric("MSE", f"{rm['MSE']:.4f}")
                                    col_rm5.metric("RMSE", f"{rm['RMSE']:.4f}")

                                    col_rp1, col_rp2 = st.columns(2)
                                    with col_rp1:
                                        st.write("#### 🎯 Actual vs. Predicted")
                                        if res_auto.get('fig_pred'):
                                            st.pyplot(res_auto['fig_pred'])
                                    with col_rp2:
                                        st.write("#### 📉 Residual Plot")
                                        if res_auto.get('fig_res'):
                                            st.pyplot(res_auto['fig_res'])

                                    if res_auto.get('fig_feat'):
                                        st.write("#### 📊 Regression Coefficients / Feature Importances")
                                        st.pyplot(res_auto['fig_feat'])

                        except Exception as e:
                            st.error(f"Error during AutoML experiment: {e}")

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
