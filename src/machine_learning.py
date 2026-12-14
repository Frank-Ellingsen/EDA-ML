import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score, silhouette_score,
    cohen_kappa_score, matthews_corrcoef
)

from src import viz_style as ft


# =============================================================================
# 1. SUPERVISED CLASSIFICATION
# =============================================================================
def train_and_eval_classifier(*args, **kwargs):
    """
    Trener og evaluerer en klassifiseringsmodell (eller Soft Voting Ensemble).
    Støtter hyperparameter-tuning, terskeljustering (soft/hard),
    Confusion Matrix, ROC, Precision-Recall, Threshold Tradeoff og KNN Elbow.
    Ref: Data Science in Python - Classification.pdf
    """
    # Flexible argument parsing
    if len(args) == 2:
        X_in, y_in = args[0], args[1]
        X_train, X_test, y_train, y_test = train_test_split(X_in, y_in, test_size=0.2, random_state=42)
    elif len(args) == 4:
        X_train, X_test, y_train, y_test = args[0], args[1], args[2], args[3]
    else:
        X_in = kwargs.get('X_in', kwargs.get('X'))
        y_in = kwargs.get('y_in', kwargs.get('y'))
        if X_in is not None and y_in is not None:
            X_train, X_test, y_train, y_test = train_test_split(X_in, y_in, test_size=0.2, random_state=42)
        else:
            X_train = kwargs.get('X_train')
            X_test = kwargs.get('X_test')
            y_train = kwargs.get('y_train')
            y_test = kwargs.get('y_test')

    model_name = kwargs.get('model_name', kwargs.get('model_type', 'Logistic Regression'))
    use_grid_search = kwargs.get('grid_search', False)
    cv_folds = kwargs.get('cv_folds', 5)
    threshold = kwargs.get('threshold', 0.50)
    classification_mode = kwargs.get('classification_mode', 'Hard Classification')
    ensemble_models = kwargs.get('ensemble_models', ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors (KNN)'])
    voting_type = kwargs.get('voting', 'soft')

    # Hyperparameter overrides from sliders
    C_val = kwargs.get('C', kwargs.get('params', {}).get('C', 1.0))
    max_depth_val = kwargs.get('max_depth', kwargs.get('params', {}).get('max_depth', 5))
    n_est_val = kwargs.get('n_estimators', kwargs.get('params', {}).get('n_estimators', 100))
    n_neighbors_val = kwargs.get('n_neighbors', kwargs.get('params', {}).get('n_neighbors', 5))

    best_params = {}
    best_cv_score = None
    fig_knn_elbow = None

    # Base model initialization
    def _create_base_model(m_type):
        if m_type in ['Logistic Regression', 'lr']:
            return LogisticRegression(C=C_val, max_iter=1000, random_state=42)
        elif m_type in ['Decision Tree', 'dt']:
            return DecisionTreeClassifier(max_depth=max_depth_val, random_state=42)
        elif m_type in ['Random Forest', 'rf']:
            return RandomForestClassifier(n_estimators=n_est_val, max_depth=max_depth_val, random_state=42)
        elif m_type in ['K-Nearest Neighbors (KNN)', 'knn']:
            return KNeighborsClassifier(n_neighbors=n_neighbors_val)
        elif m_type in ['Naïve Bayes', 'nb']:
            return GaussianNB()
        else:
            return LogisticRegression(C=1.0, max_iter=1000, random_state=42)

    # Instantiate model
    if "Voting Classifier" in model_name or "Ensemble" in model_name:
        mapping = {
            'Logistic Regression': ('lr', LogisticRegression(C=C_val, max_iter=1000, random_state=42)),
            'Decision Tree': ('dt', DecisionTreeClassifier(max_depth=max_depth_val, random_state=42)),
            'Random Forest': ('rf', RandomForestClassifier(n_estimators=n_est_val, max_depth=max_depth_val, random_state=42)),
            'K-Nearest Neighbors (KNN)': ('knn', KNeighborsClassifier(n_neighbors=n_neighbors_val)),
            'Naïve Bayes': ('nb', GaussianNB())
        }
        estimators = [mapping[m] for m in ensemble_models if m in mapping]
        if not estimators:
            estimators = [
                ('lr', LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
                ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
                ('knn', KNeighborsClassifier(n_neighbors=5))
            ]
        model = VotingClassifier(estimators=estimators, voting=voting_type)
        best_params = {"Ensemble Models": [e[0] for e in estimators], "Voting": voting_type}
    
    elif use_grid_search:
        if model_name == "Logistic Regression":
            base_m = LogisticRegression(max_iter=1000, random_state=42)
            param_grid = {'C': [0.01, 0.1, 1.0, 10.0]}
        elif model_name in ["Decision Tree", "Random Forest"]:
            base_m = DecisionTreeClassifier(random_state=42) if model_name == "Decision Tree" else RandomForestClassifier(random_state=42)
            param_grid = {'max_depth': [3, 5, 10, None]}
        elif model_name == "K-Nearest Neighbors (KNN)":
            base_m = KNeighborsClassifier()
            param_grid = {'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15], 'weights': ['uniform', 'distance']}
        else:
            base_m = LogisticRegression(max_iter=1000, random_state=42)
            param_grid = {'C': [0.1, 1.0, 10.0]}

        n_samples = len(X_train)
        folds = min(cv_folds, max(2, n_samples // 3))
        grid = GridSearchCV(base_m, param_grid, cv=folds, scoring='f1_weighted', n_jobs=-1)
        grid.fit(X_train, y_train)
        model = grid.best_estimator_
        best_params = grid.best_params_
        best_cv_score = grid.best_score_
    else:
        model = _create_base_model(model_name)
        if model_name == "Logistic Regression":
            best_params = {"C": C_val}
        elif model_name in ["Decision Tree", "Random Forest"]:
            best_params = {"max_depth": max_depth_val}
            if model_name == "Random Forest":
                best_params["n_estimators"] = n_est_val
        elif model_name == "K-Nearest Neighbors (KNN)":
            best_params = {"n_neighbors": n_neighbors_val}

    # Fit model if not grid search
    if not use_grid_search or "Voting" in model_name or "Ensemble" in model_name:
        model.fit(X_train, y_train)

    # Probabilities
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            pass

    # Threshold scoring
    unique_classes = np.unique(y_train)
    is_binary = len(unique_classes) == 2

    if is_binary and y_proba is not None and y_proba.shape[1] == 2 and classification_mode == "Soft Classification":
        pos_proba = y_proba[:, 1]
        pos_label = unique_classes[1]
        neg_label = unique_classes[0]
        y_pred = np.where(pos_proba >= threshold, pos_label, neg_label)
    else:
        y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    if is_binary:
        pos_lbl = unique_classes[1]
        prec = precision_score(y_test, y_pred, average='binary', pos_label=pos_lbl, zero_division=0)
        rec = recall_score(y_test, y_pred, average='binary', pos_label=pos_lbl, zero_division=0)
        f1 = f1_score(y_test, y_pred, average='binary', pos_label=pos_lbl, zero_division=0)
    else:
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Confusion matrix & specific components
    cm = confusion_matrix(y_test, y_pred)
    if is_binary and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        spec = 0.0

    roc_auc = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        try:
            roc_auc = roc_auc_score(y_test == unique_classes[1], y_proba[:, 1])
        except Exception:
            pass

    avg_prec = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        try:
            avg_prec = average_precision_score(y_test == unique_classes[1], y_proba[:, 1])
        except Exception:
            pass

    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Recall (Sens.)": rec,
        "Specificity": spec,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "Average Precision": avg_prec,
        "Threshold": threshold,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "True Positives (TP)": int(tp),
        "True Negatives (TN)": int(tn),
        "False Positives (FP)": int(fp),
        "False Positives (FP - Type I)": int(fp),
        "False Negatives (FN)": int(fn),
        "False Negatives (FN - Type II)": int(fn)
    }

    # Confusion Matrix Fig
    cm_labels = [str(c) for c in np.unique(np.concatenate([np.asarray(y_test), np.asarray(y_pred)]))]
    fig_cm = ft.confusion_matrix_plot(
        cm, labels=cm_labels if len(cm_labels) == cm.shape[0] else None,
        subtitle=f"{model_name} · rows = actual, columns = predicted · n = {len(y_test):,}"
    )

    # Feature Importance / Ensemble Comparison Fig (Ranking)
    fig_feat = None
    feat_df = None
    if "Voting" in model_name or "Ensemble" in model_name:
        estimator_scores = []
        for (name, _), fitted_est in zip(model.estimators, model.estimators_):
            raw_p = fitted_est.predict(X_test)
            if isinstance(raw_p[0], (int, np.integer)) and hasattr(model, 'classes_'):
                mapped_p = model.classes_[raw_p]
            else:
                mapped_p = raw_p
            score = accuracy_score(y_test, mapped_p)
            estimator_scores.append({'Model': name.upper(), 'Accuracy': score})
        estimator_scores.append({'Model': 'SOFT ENSEMBLE', 'Accuracy': acc})
        feat_df = pd.DataFrame(estimator_scores)

        best_name = feat_df.loc[feat_df['Accuracy'].idxmax(), 'Model']
        fig_feat = ft.ranked_barh(
            feat_df.set_index('Model')['Accuracy'],
            title=f"{best_name} has the highest test accuracy",
            subtitle="Accuracy on hold-out set, ensemble vs. its base models",
            xlabel="Accuracy", fmt="{:.3f}", top_n=None, highlight="SOFT ENSEMBLE"
        )

    elif hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=X_train.columns)
        feat_df = importances.sort_values(ascending=False).reset_index()
        feat_df.columns = ['Feature', 'Importance']
        top_feat = feat_df.iloc[0]
        fig_feat = ft.ranked_barh(
            importances,
            title=f"{top_feat['Feature']} drives {top_feat['Importance']:.0%} of the model's splits",
            subtitle=f"Impurity-based feature importance, top 15 · {model_name}",
            xlabel="Importance", fmt="{:.3f}", top_n=15
        )

    elif hasattr(model, "coef_"):
        coef_vals = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
        coefs = pd.Series(coef_vals, index=X_train.columns)
        feat_df = coefs.reindex(coefs.abs().sort_values(ascending=False).index).reset_index()
        feat_df.columns = ['Feature', 'Coefficient']
        fig_feat = ft.diverging_barh(
            coefs,
            title=f"{feat_df.iloc[0]['Feature']} has the largest effect on the log-odds",
            subtitle="Model coefficients (green raises, red lowers the predicted probability) · top 20 by |coef|",
            xlabel="Coefficient", fmt="{:+.3f}"
        )

    # ROC Curve
    fig_roc = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        fpr, tpr, _ = roc_curve(y_test == unique_classes[1], y_proba[:, 1])
        quality = ("excellent" if roc_auc and roc_auc >= 0.9 else "good" if roc_auc and roc_auc >= 0.8
                   else "fair" if roc_auc and roc_auc >= 0.7 else "weak")
        fig_roc = ft.roc_curve_plot(fpr, tpr, roc_auc,
                                    title=f"{model_name}: {quality} class separation",
                                    subtitle=f"ROC curve on hold-out set · positive class = {unique_classes[1]}")

    # Precision-Recall Curve
    fig_pr = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        prec_arr, rec_arr, _ = precision_recall_curve(y_test == unique_classes[1], y_proba[:, 1])
        base_rate = float(np.mean(np.asarray(y_test) == unique_classes[1]))
        fig_pr = ft.pr_curve_plot(rec_arr, prec_arr, avg_prec, baseline=base_rate,
                                  title=f"Precision–recall (AP {avg_prec:.2f} vs {base_rate:.2f} baseline)"
                                  if avg_prec is not None else None)

    # Threshold Tradeoff Plot (FP vs FN)
    fig_thresh = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        t_range = np.linspace(0.05, 0.95, 50)
        fp_list, fn_list = [], []
        pos_p = y_proba[:, 1]
        y_true_binary = (y_test == unique_classes[1])

        for t in t_range:
            preds_t = (pos_p >= t)
            fp_list.append(np.sum((preds_t == True) & (y_true_binary == False)))
            fn_list.append(np.sum((preds_t == False) & (y_true_binary == True)))

        fp_arr, fn_arr = np.array(fp_list), np.array(fn_list)
        best_t = t_range[int(np.argmin(fp_arr + fn_arr))]
        fig_thresh, ax_th = plt.subplots(figsize=(6.4, 4.2))
        ax_th.plot(t_range, fp_arr, color=ft.NEGATIVE, lw=2, label="False positives")
        ax_th.plot(t_range, fn_arr, color=ft.NAVY, lw=2, label="False negatives")
        ft.reference_line(ax_th, threshold, "x", f"Active τ = {threshold:.2f}", color=ft.INK)
        ft.style_axes(ax_th,
                      f"Total errors are lowest near τ = {best_t:.2f}",
                      "False positives (Type I) vs false negatives (Type II) by decision threshold",
                      xlabel="Decision threshold (τ)", ylabel="Error count", grid_axis="y")
        ft.direct_label_lines(ax_th)
        ax_th.set_xlim(0, 1.12)
        fig_thresh.tight_layout()

    # Probability Distribution Plot
    fig_proba = None
    if is_binary and y_proba is not None and y_proba.shape[1] == 2:
        df_prob = pd.DataFrame({
            "Probability": y_proba[:, 1],
            "Actual": np.asarray(y_test).astype(str)
        })
        fig_proba, ax_pb = plt.subplots(figsize=(6.4, 4.2))
        sns.histplot(data=df_prob, x="Probability", hue="Actual", element="step", stat="density",
                     common_norm=False, palette=ft.categorical_palette(df_prob["Actual"].nunique()), ax=ax_pb)
        ft.reference_line(ax_pb, threshold, "x", f"τ = {threshold:.2f}", color=ft.INK)
        ft.style_axes(ax_pb, "Predicted probability by actual class",
                      f"Less overlap = better separation · P(Y = {unique_classes[1]})",
                      xlabel="Predicted probability", ylabel="Density", grid_axis="y")
        fig_proba.tight_layout()

    # KNN Elbow Curve Plot
    if model_name == "K-Nearest Neighbors (KNN)":
        k_values = range(1, min(21, len(X_train)))
        train_errors, test_errors = [], []
        for k in k_values:
            knn_k = KNeighborsClassifier(n_neighbors=k)
            knn_k.fit(X_train, y_train)
            train_errors.append(1.0 - accuracy_score(y_train, knn_k.predict(X_train)))
            test_errors.append(1.0 - accuracy_score(y_test, knn_k.predict(X_test)))

        k_list = list(k_values)
        best_k = k_list[int(np.argmin(test_errors))] if k_list else n_neighbors_val
        fig_knn_elbow, ax_k = plt.subplots(figsize=(6.4, 4.2))
        ax_k.plot(k_list, test_errors, color=ft.TEAL, marker='o', ms=4, lw=2, label="Test error")
        ax_k.plot(k_list, train_errors, color=ft.REFERENCE, linestyle='--', lw=1.6, label="Train error")
        ft.reference_line(ax_k, n_neighbors_val, "x", f"Selected k = {n_neighbors_val}", color=ft.INK)
        ft.style_axes(ax_k, f"Lowest test error at k = {best_k}",
                      "KNN error rate (1 − accuracy) by number of neighbours",
                      xlabel="Number of neighbours (k)", ylabel="Error rate", grid_axis="y")
        ft.direct_label_lines(ax_k)
        ax_k.margins(x=0.12)
        fig_knn_elbow.tight_layout()

    res_dict = {
        'model': model,
        'metrics': metrics,
        'fig_cm': fig_cm,
        'fig_feat': fig_feat,
        'fig_roc': fig_roc,
        'fig_pr': fig_pr,
        'fig_thresh': fig_thresh,
        'fig_proba': fig_proba,
        'fig_knn_elbow': fig_knn_elbow,
        'df': pd.DataFrame({"Actual": y_test, "Predicted": y_pred}),
        'y_test': y_test,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'best_params': best_params,
        'best_cv_score': best_cv_score,
        'feature_cols': list(X_train.columns),
        'feature_importance': feat_df
    }

    class ClassifierResult(dict):
        def __getitem__(self, key):
            if isinstance(key, int):
                tuple_mapping = [
                    self['model'], self['metrics'], self['fig_cm'],
                    self['fig_feat'], self['fig_roc'], self['df']
                ]
                return tuple_mapping[key]
            return super().__getitem__(key)

    return ClassifierResult(res_dict)


# =============================================================================
# 2. SUPERVISED REGRESSION
# =============================================================================
def train_and_eval_regressor(*args, **kwargs):
    """
    Trener og evaluerer en regresjonsmodell.
    Kalles enten med (X, y, ...) — da splittes 80/20 — eller med
    (X_train, X_test, y_train, y_test, ...).
    """
    if len(args) == 2:
        X_tr_in, y_tr_in = args
        X_train, X_test, y_train, y_test = train_test_split(
            X_tr_in, y_tr_in, test_size=kwargs.get('test_size', 0.2), random_state=42)
    elif len(args) == 4:
        X_train, X_test, y_train, y_test = args
    else:
        X_in, y_in = kwargs.get('X', kwargs.get('X_in')), kwargs.get('y', kwargs.get('y_in'))
        if X_in is not None and y_in is not None:
            X_train, X_test, y_train, y_test = train_test_split(X_in, y_in, test_size=0.2, random_state=42)
        else:
            X_train, X_test = kwargs['X_train'], kwargs['X_test']
            y_train, y_test = kwargs['y_train'], kwargs['y_test']

    params = kwargs.get('params') or {}
    model_type = kwargs.get('model_name', kwargs.get('model_type', "Linear Regression (OLS)"))
    alpha = kwargs.get('alpha', params.get("alpha", 1.0))
    l1_ratio = kwargs.get('l1_ratio', params.get("l1_ratio", 0.5))

    # One-hot encode any non-numeric features consistently across train/test
    X_train = pd.get_dummies(X_train, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True).reindex(columns=X_train.columns, fill_value=0)

    if model_type in ["Linear Regression (OLS)", "Linear Regression"]:
        model = LinearRegression()
    elif "Ridge" in model_type:
        model = Ridge(alpha=alpha, random_state=42)
    elif "Lasso" in model_type:
        model = Lasso(alpha=alpha, random_state=42)
    elif "ElasticNet" in model_type:
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    else:
        model = LinearRegression()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    n = len(y_test)
    p = X_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    metrics = {
        "R-squared (R2)": r2,
        "Adjusted R2": adj_r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse
    }

    fig_pred = ft.actual_vs_predicted(
        y_test, y_pred,
        title=f"{model_type} explains {max(r2, 0):.0%} of the variance",
        subtitle=f"Hold-out set, n = {n:,} · R² = {r2:.3f} · RMSE = {rmse:,.3g}"
    )

    residuals = y_test - y_pred
    fig_res = ft.residual_plot(y_pred, residuals)

    coefs = pd.Series(model.coef_, index=X_train.columns)
    top_coef = coefs.abs().idxmax() if len(coefs) else ""
    fig_coef = ft.diverging_barh(
        coefs,
        title=f"{top_coef} has the largest coefficient" if top_coef else "Regression coefficients",
        subtitle="Change in target per unit change in feature (unscaled) · green = positive, red = negative",
        xlabel="Coefficient", fmt="{:+,.3g}"
    )

    res_dict = {
        'model': model,
        'metrics': metrics,
        'fig_pred': fig_pred,
        'fig_res': fig_res,
        'fig_coef': fig_coef,
        'df': pd.DataFrame({"Actual": y_test, "Predicted": y_pred, "Residual": residuals}),
        'y_test': y_test,
        'y_pred': y_pred,
        'feature_cols': list(X_train.columns)
    }

    class RegressorResult(dict):
        def __getitem__(self, key):
            if isinstance(key, int):
                tuple_mapping = [
                    self['model'], self['metrics'], self['fig_pred'],
                    self['fig_res'], self['fig_coef'], self['df']
                ]
                return tuple_mapping[key]
            return super().__getitem__(key)

    return RegressorResult(res_dict)


# =============================================================================
# 3. UNSUPERVISED LEARNING & ANOMALY DETECTION
# =============================================================================
def _resolve_num_cols(df, num_cols):
    if num_cols is None:
        return df.select_dtypes(include="number").columns.tolist()
    return list(num_cols)


def _cluster_scatter(df_res, label_col, title, subtitle, noise_label=None):
    labels = df_res[label_col].astype(str)
    uniq = sorted(labels.unique(), key=lambda v: (v == noise_label, v))
    clusters = [u for u in uniq if u != noise_label]
    if len(clusters) <= ft.MAX_CATEGORIES:
        pal = ft.CATEGORICAL[:len(clusters)]
    else:
        pal = sns.color_palette("tab10", len(clusters))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, col in zip(clusters, pal):
        m = labels == c
        ax.scatter(df_res.loc[m, "PCA1"], df_res.loc[m, "PCA2"], s=22, alpha=0.65, color=col,
                   edgecolors="none", label=f"Cluster {c}")
        cx, cy = df_res.loc[m, "PCA1"].median(), df_res.loc[m, "PCA2"].median()
        ax.annotate(f"{c}", (cx, cy), fontsize=11, fontweight="bold", color=ft.INK,
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=col, lw=1.5))
    if noise_label is not None and (labels == noise_label).any():
        m = labels == noise_label
        ax.scatter(df_res.loc[m, "PCA1"], df_res.loc[m, "PCA2"], s=26, marker="x",
                   color=ft.NEGATIVE, alpha=0.8, label="Noise / anomaly")
    if len(clusters) > ft.MAX_CATEGORIES or noise_label is not None:
        ax.legend(loc="best", fontsize=8.5)
    ft.style_axes(ax, title, subtitle, xlabel="Principal component 1",
                  ylabel="Principal component 2", grid_axis="both")
    fig.tight_layout()
    return fig


def run_kmeans_clustering(df, num_cols=None, k=3, n_clusters=None):
    if n_clusters is not None:
        k = n_clusters
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, labels) if k > 1 and len(X) > k else 0.0

    df_res = df.loc[X.index].copy()
    df_res["Cluster"] = labels.astype(str)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_res["PCA1"] = coords[:, 0]
    df_res["PCA2"] = coords[:, 1]

    quality = "well-separated" if sil_score >= 0.5 else "moderately separated" if sil_score >= 0.25 else "overlapping"
    fig = _cluster_scatter(
        df_res, "Cluster",
        title=f"{k} {quality} clusters (silhouette {sil_score:.2f})",
        subtitle=f"K-Means on {len(num_cols)} standardised variables, projected to 2 PCA components "
                 f"({pca.explained_variance_ratio_.sum():.0%} of variance shown)"
    )

    k_range = list(range(1, min(11, len(X))))
    inertias = []
    for k_i in k_range:
        km_i = KMeans(n_clusters=k_i, random_state=42, n_init=5)
        km_i.fit(X_scaled)
        inertias.append(km_i.inertia_)

    fig_elbow, ax_e = plt.subplots(figsize=(6.4, 4.2))
    ax_e.plot(k_range, inertias, color=ft.TEAL, marker='o', ms=5, lw=2)
    if k in k_range:
        ax_e.plot([k], [inertias[k_range.index(k)]], 'o', color=ft.NEGATIVE, ms=9, zorder=3)
    ft.reference_line(ax_e, k, "x", f"Selected k = {k}", color=ft.INK)
    ax_e.set_ylim(bottom=0)
    ft.style_axes(ax_e, "Look for the elbow where gains flatten",
                  "Within-cluster sum of squares (inertia) by number of clusters",
                  xlabel="Number of clusters (k)", ylabel="Inertia", grid_axis="y")
    fig_elbow.tight_layout()

    centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=num_cols)

    return {
        'df_res': df_res,
        'silhouette_score': sil_score,
        'fig': fig,
        'fig_elbow': fig_elbow,
        'labels': labels,
        'centroids': centroids
    }


def run_dbscan_clustering(df, num_cols=None, eps=0.5, min_samples=5):
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)

    df_res = df.loc[X.index].copy()
    df_res["DBSCAN_Cluster"] = labels.astype(str)
    df_res["Is_Anomaly"] = labels == -1

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_res["PCA1"] = coords[:, 0]
    df_res["PCA2"] = coords[:, 1]

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    fig = _cluster_scatter(
        df_res, "DBSCAN_Cluster",
        title=f"{n_clusters} dense clusters, {n_noise:,} points flagged as noise ({n_noise / max(len(X), 1):.1%})",
        subtitle=f"DBSCAN eps = {eps}, min_samples = {min_samples} · red × = noise/anomaly · 2D PCA projection",
        noise_label="-1"
    )

    return {
        'df_res': df_res,
        'fig': fig,
        'labels': labels,
        'n_clusters': n_clusters,
        'n_noise': n_noise
    }


def run_pca_decomposition(df, num_cols=None, n_components=2):
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_comp = min(n_components, len(num_cols))
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(X_scaled)

    exp_var = pca.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)

    pca_cols = [f"PC{i+1}" for i in range(n_comp)]
    df_pca = pd.DataFrame(coords, columns=pca_cols, index=X.index)

    fig_var, ax_v = plt.subplots(figsize=(7, 4.2))
    ax_v.bar(pca_cols, exp_var * 100, color=ft.TEAL, width=0.6)
    ft.annotate_bars(ax_v, fmt="{:.1f}%", orient="v", fontsize=8.5)
    ax_v.plot(pca_cols, cum_var * 100, color=ft.NAVY, marker="o", lw=2)
    ax_v.annotate(f"Cumulative {cum_var[-1]:.0%}", (pca_cols[-1], cum_var[-1] * 100),
                  xytext=(6, 0), textcoords="offset points", color=ft.NAVY,
                  fontsize=9, fontweight="bold", va="center")
    ft.reference_line(ax_v, 80, "y", "80% threshold")
    ax_v.set_ylim(0, 105)
    ax_v.margins(x=0.12)
    ft.style_axes(ax_v, f"{n_comp} components capture {cum_var[-1]:.0%} of the variance",
                  "Explained variance per component (bars) and cumulative (line)",
                  xlabel="", ylabel="Explained variance (%)", grid_axis="y")
    fig_var.tight_layout()

    loadings = pd.DataFrame(pca.components_.T, index=num_cols, columns=pca_cols)

    return {
        'df_pca': df_pca,
        'explained_variance_ratio': exp_var,
        'cumulative_variance_ratio': cum_var,
        'total_explained_variance': float(cum_var[-1]),
        'fig_var': fig_var,
        'loadings': loadings,
        'n_components': n_comp
    }


# =============================================================================
# 4. BATCH PREDICTION ON UNSEEN DATA
# =============================================================================
def predict_on_unseen_data(model, expected_feature_cols, unseen_df, target_col=None, is_classification=True, threshold=0.50):
    df_pred_input = unseen_df.copy()
    if target_col and target_col in df_pred_input.columns:
        df_pred_input = df_pred_input.drop(columns=[target_col])

    X_unseen_encoded = pd.get_dummies(df_pred_input, drop_first=True)
    X_unseen_aligned = X_unseen_encoded.reindex(columns=expected_feature_cols, fill_value=0)

    scored_df = unseen_df.copy()

    if is_classification:
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_unseen_aligned)
            if y_proba.shape[1] == 2:
                prob_col = f"Probability_{target_col}" if target_col else "Probability_Class1"
                scored_df[prob_col] = y_proba[:, 1]
                classes = getattr(model, "classes_", [0, 1])
                pos_val = classes[1] if len(classes) == 2 else 1
                neg_val = classes[0] if len(classes) == 2 else 0
                pred_col = f"Predicted_{target_col}" if target_col else "Predicted_Class"
                scored_df[pred_col] = np.where(y_proba[:, 1] >= threshold, pos_val, neg_val)
            else:
                preds = model.predict(X_unseen_aligned)
                pred_col = f"Predicted_{target_col}" if target_col else "Predicted_Class"
                scored_df[pred_col] = preds
        else:
            preds = model.predict(X_unseen_aligned)
            pred_col = f"Predicted_{target_col}" if target_col else "Predicted_Class"
            scored_df[pred_col] = preds
    else:
        preds = model.predict(X_unseen_aligned)
        pred_col = f"Predicted_{target_col}" if target_col else "Predicted_Value"
        scored_df[pred_col] = preds

    return scored_df


# =============================================================================
# 5. PYCARET AUTOMATED MACHINE LEARNING (AutoML) EXPERIMENT ENGINE
# =============================================================================
def run_pycaret_automl_experiment(df, target_col, task_type="Classification", selected_features=None, session_id=42, fold=5):
    if selected_features:
        use_cols = [c for c in selected_features if c in df.columns]
        if target_col in df.columns and target_col not in use_cols:
            use_cols.append(target_col)
        df_exp = df[use_cols].dropna()
    else:
        df_exp = df.dropna()

    X_in = pd.get_dummies(df_exp.drop(columns=[target_col]), drop_first=True)
    y_in = df_exp[target_col]
    X_tr, X_te, y_tr, y_te = train_test_split(X_in, y_in, test_size=0.2, random_state=session_id)

    is_class = (task_type == "Classification")

    if is_class:
        models_to_test = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=session_id)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=session_id)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=session_id)),
            ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=5)),
            ("Naïve Bayes", GaussianNB())
        ]
    else:
        models_to_test = [
            ("Linear Regression (OLS)", LinearRegression()),
            ("Ridge Regression", Ridge(random_state=session_id)),
            ("Lasso Regression", Lasso(random_state=session_id)),
            ("ElasticNet Regression", ElasticNet(random_state=session_id))
        ]

    leaderboard_rows = []
    best_m = None
    best_score = -999.0

    for name, m in models_to_test:
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)

        if is_class:
            acc_i = accuracy_score(y_te, preds)
            prec_i = precision_score(y_te, preds, average='weighted', zero_division=0)
            rec_i = recall_score(y_te, preds, average='weighted', zero_division=0)
            f1_i = f1_score(y_te, preds, average='weighted', zero_division=0)

            auc_i = 0.0
            if hasattr(m, "predict_proba"):
                try:
                    pr = m.predict_proba(X_te)
                    if pr.shape[1] == 2:
                        auc_i = roc_auc_score(y_te == np.unique(y_tr)[1] if len(np.unique(y_tr)) == 2 else y_te, pr[:, 1])
                except Exception:
                    pass

            leaderboard_rows.append({
                "Model": name,
                "Accuracy": round(acc_i, 4),
                "AUC": round(auc_i, 4),
                "Recall": round(rec_i, 4),
                "Prec.": round(prec_i, 4),
                "F1": round(f1_i, 4),
                "Kappa": round(cohen_kappa_score(y_te, preds), 4),
                "MCC": round(matthews_corrcoef(y_te, preds), 4)
            })

            if f1_i > best_score:
                best_score = f1_i
                best_m = m
        else:
            r2_i = r2_score(y_te, preds)
            mae_i = mean_absolute_error(y_te, preds)
            mse_i = mean_squared_error(y_te, preds)
            rmse_i = np.sqrt(mse_i)

            leaderboard_rows.append({
                "Model": name,
                "MAE": round(mae_i, 4),
                "MSE": round(mse_i, 4),
                "RMSE": round(rmse_i, 4),
                "R2": round(r2_i, 4)
            })

            if r2_i > best_score:
                best_score = r2_i
                best_m = m

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    sort_col = "F1" if is_class else "R2"
    if sort_col in leaderboard_df.columns:
        leaderboard_df = leaderboard_df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)

    fig_leaderboard = None
    if not leaderboard_df.empty and sort_col in leaderboard_df.columns:
        lb = leaderboard_df.set_index("Model")[sort_col]
        fig_leaderboard = ft.ranked_barh(
            lb,
            title=f"{lb.idxmax()} leads on {sort_col}",
            subtitle=f"Hold-out {sort_col} per candidate model · {len(X_te):,} test rows",
            xlabel=sort_col, fmt="{:.3f}", top_n=None, highlight=lb.idxmax()
        )

    result = {
        "fig_leaderboard": fig_leaderboard,
        "engine": "Scikit-Learn AutoML Engine (Fallback)",
        "leaderboard": leaderboard_df,
        "best_model": best_m,
        "feature_cols": list(X_tr.columns)
    }

    # Full diagnostics for the winner on the same split, using the shared evaluators
    if not leaderboard_df.empty:
        best_name = leaderboard_df.iloc[0]["Model"]
        result["best_model_name"] = best_name
        try:
            if is_class:
                eval_name = {"K-Nearest Neighbors": "K-Nearest Neighbors (KNN)"}.get(best_name, best_name)
                ev = train_and_eval_classifier(X_tr, X_te, y_tr, y_te, model_name=eval_name,
                                               max_depth=5, n_estimators=100, n_neighbors=5)
                result.update({k: ev.get(k) for k in ("metrics", "fig_cm", "fig_roc", "fig_pr", "fig_feat")})
            else:
                ev = train_and_eval_regressor(X_tr, X_te, y_tr, y_te, model_name=best_name)
                result.update({"metrics": ev["metrics"], "fig_pred": ev["fig_pred"],
                               "fig_res": ev["fig_res"], "fig_feat": ev["fig_coef"]})
            result["best_model"] = ev["model"]
            result["best_params"] = ev["model"].get_params()
        except Exception:
            result["best_params"] = best_m.get_params() if best_m is not None else {}
    return result
