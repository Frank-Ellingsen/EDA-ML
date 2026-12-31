from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier,
                              RandomForestRegressor, VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score, silhouette_score
)

from src import reduce as rd
from src import viz_style as ft
from src.model_checks import calibration_plot, regression_checks
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame, split_data, validate_input
from src.monitoring import build_profile, prediction_profile


# =============================================================================
# 1. SUPERVISED CLASSIFICATION
# =============================================================================
MAX_CLASSES = 50


GRADIENT_BOOSTING = "Gradient Boosting"


WEIGHTED = ("Logistic Regression", "Decision Tree", "Random Forest", GRADIENT_BOOSTING)      # classifiers that can weight rare classes


def least_squares():
    """Ordinary least squares that also holds when columns add up to each other, as the columns of a category always do.
    LinearRegression then gives coefficients around 1e16. The penalty only chooses between equally good answers: predictions are the same."""
    return Ridge(alpha=1e-6, solver="svd")


def estimator(name: str, classification: bool, C=1.0, max_depth=5, n_estimators=100, n_neighbors=5, balanced=False, alpha=1.0, l1_ratio=0.5, **_):
    """The untrained model with this name and these settings. Settings it does not use are ignored."""
    if classification:
        weights = 'balanced' if balanced else None      # errors on rare classes count more
        if name in ('Decision Tree', 'dt'):
            return DecisionTreeClassifier(max_depth=max_depth, class_weight=weights, random_state=42)
        if name in ('Random Forest', 'rf'):
            return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight=weights, random_state=42)
        if name == GRADIENT_BOOSTING:
            return HistGradientBoostingClassifier(class_weight=weights, random_state=42)
        if name in ('K-Nearest Neighbors (KNN)', 'knn'):
            return KNeighborsClassifier(n_neighbors=n_neighbors)
        if name in ('Naïve Bayes', 'nb'):
            return GaussianNB()
        if "Voting" in name or "Ensemble" in name:
            return VotingClassifier([(m, estimator(m, True, C, max_depth, n_estimators, n_neighbors)) for m in _.get("ensemble_models") or ('lr', 'dt', 'knn')], voting='soft')
        return LogisticRegression(C=C, max_iter=1000, class_weight=weights, random_state=42)
    if "Ridge" in name:
        return Ridge(alpha=alpha, random_state=42)
    if "Lasso" in name:
        return Lasso(alpha=alpha, random_state=42)
    if "ElasticNet" in name:
        return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    if "Forest" in name:
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2)
    return HistGradientBoostingRegressor(random_state=42) if name == GRADIENT_BOOSTING else least_squares()


def shuffled_importance(model, X, y) -> pd.Series:
    """How much worse the model gets when one column is shuffled. For models without their own importance."""
    if len(X) > 2000:
        X = X.sample(2000, random_state=42)
        y = pd.Series(y).loc[X.index]
    return pd.Series(permutation_importance(model, X, y, n_repeats=3, random_state=42).importances_mean, index=X.columns)


def class_to_find(y):
    """The answer that precision and recall are about when nobody has chosen one: 1 or True, otherwise the rarer of two. None with more than two classes."""
    count = pd.Series(y).dropna().value_counts()
    if len(count) != 2:
        return None
    if {_plain(c) for c in count.index} == {"0", "1"}:
        return next(c for c in count.index if _plain(c) == "1")
    return min(count.index, key=lambda c: (count[c], str(c)))


def _plain(v) -> str:
    """1, 1.0, True and "1" are the same answer."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def _place(classes, positive) -> int:
    """The column with the probability of `positive`. The last one when it is not given, as in models saved before the choice existed."""
    if positive is None:
        return len(classes) - 1
    at = [i for i, c in enumerate(classes) if _plain(c) == _plain(positive)]
    if not at:
        raise ValueError(f"“{positive}” is not one of the classes: {', '.join(map(str, classes))}.")
    return at[0]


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
        X_train, X_test, y_train, y_test = split_data(X_in, y_in, kwargs.get('groups'), stratify=True)
    elif len(args) == 4:
        X_train, X_test, y_train, y_test = args[0], args[1], args[2], args[3]
    else:
        X_in = kwargs.get('X_in', kwargs.get('X'))
        y_in = kwargs.get('y_in', kwargs.get('y'))
        if X_in is not None and y_in is not None:
            X_train, X_test, y_train, y_test = split_data(X_in, y_in, kwargs.get('groups'), stratify=True)
        else:
            X_train = kwargs.get('X_train')
            X_test = kwargs.get('X_test')
            y_train = kwargs.get('y_train')
            y_test = kwargs.get('y_test')

    n_classes = pd.concat([pd.Series(y_train), pd.Series(y_test)]).nunique()
    if n_classes < 2 or n_classes > MAX_CLASSES:
        raise ValueError(f"The target column has {n_classes:,} different values. Classification needs between 2 and {MAX_CLASSES}. "
                         + ("Use regression for numbers that measure something." if n_classes > MAX_CLASSES else "Choose another column."))
    if pd.api.types.is_float_dtype(y_train) and (pd.Series(y_train) % 1 != 0).any():
        y_train, y_test = pd.Series(y_train).astype(str), pd.Series(y_test).astype(str)     # 0.5 and 1.5 are labels here

    # Raw features in, encoding learned on the training rows only
    schema = build_schema(X_train)
    X_raw_train = coerce_frame(X_train, schema)
    X_raw_test = coerce_frame(X_test, schema)
    prep = build_preprocessor(schema)
    X_train = prep.fit_transform(X_raw_train)
    X_test = prep.transform(X_raw_test)
    fewer, prepared = rd.step(kwargs.get('reduce'), True, schema), X_train.shape[1]
    if fewer is not None:
        X_train = fewer.fit_transform(X_train, y_train)
        X_test = fewer.transform(X_test)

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

    weights = 'balanced' if kwargs.get('balanced') else None      # errors on rare classes count more

    best_params = {}
    best_cv_score = None
    fig_knn_elbow = None

    # Base model initialization
    def _create_base_model(m_type):
        return estimator(m_type, True, C_val, max_depth_val, n_est_val, n_neighbors_val, balanced=bool(weights))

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
            base_m = LogisticRegression(max_iter=1000, class_weight=weights, random_state=42)
            param_grid = {'C': [0.01, 0.1, 1.0, 10.0]}
        elif model_name in ["Decision Tree", "Random Forest"]:
            base_m = (DecisionTreeClassifier if model_name == "Decision Tree" else RandomForestClassifier)(class_weight=weights, random_state=42)
            param_grid = {'max_depth': [3, 5, 10, None]}
        elif model_name == "K-Nearest Neighbors (KNN)":
            base_m = KNeighborsClassifier()
            param_grid = {'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15], 'weights': ['uniform', 'distance']}
        elif model_name == GRADIENT_BOOSTING:
            base_m = HistGradientBoostingClassifier(class_weight=weights, random_state=42)
            param_grid = {'learning_rate': [0.03, 0.1, 0.3], 'max_leaf_nodes': [7, 31]}
        else:
            base_m = LogisticRegression(max_iter=1000, random_state=42)
            param_grid = {'C': [0.1, 1.0, 10.0]}

        folds = min(cv_folds, max(2, len(X_train) // 3))
        groups = kwargs.get('groups')
        train_groups = groups.loc[X_raw_train.index].astype(str) if groups is not None else None
        cv = GroupKFold(min(folds, train_groups.nunique())) if train_groups is not None else folds
        grid = GridSearchCV(Pipeline([("prep", clone(prep)), *([("reduce", clone(fewer))] if fewer is not None else []), ("model", base_m)]),
                            {f"model__{k}": v for k, v in param_grid.items()},
                            cv=cv, scoring='f1_weighted', n_jobs=2)
        grid.fit(X_raw_train, y_train, groups=train_groups)
        model = grid.best_estimator_["model"]
        best_params = {k.removeprefix("model__"): v for k, v in grid.best_params_.items()}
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

    if fewer is not None:
        best_params = {**best_params, "Fewer columns": rd.in_words(fewer, prepared)}

    # Probabilities
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            pass

    # Threshold scoring. The class to find comes last, also in the probabilities
    unique_classes = np.unique(y_train)
    is_binary = len(unique_classes) == 2
    wanted = kwargs.get('positive')
    at = _place(unique_classes, class_to_find(y_train) if wanted is None else wanted) if is_binary else None
    if at == 0:
        unique_classes = unique_classes[::-1]
        y_proba = y_proba[:, ::-1] if y_proba is not None else None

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
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=list(unique_classes)).ravel()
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
        coefs = pd.Series(-coef_vals if at == 0 else coef_vals, index=X_train.columns)
        feat_df = coefs.reindex(coefs.abs().sort_values(ascending=False).index).reset_index()
        feat_df.columns = ['Feature', 'Coefficient']
        fig_feat = ft.diverging_barh(
            coefs,
            title=f"{feat_df.iloc[0]['Feature']} has the largest effect on the log-odds",
            subtitle=f"Model coefficients (green raises, red lowers the probability{f' of {unique_classes[1]}' if is_binary else ''}) · top 20 by |coef|",
            xlabel="Coefficient", fmt="{:+.3f}"
        )

    elif model_name == GRADIENT_BOOSTING:
        importances = shuffled_importance(model, X_test, y_test)
        feat_df = importances.sort_values(ascending=False).rename_axis("Feature").reset_index(name="Importance")
        fig_feat = ft.ranked_barh(importances.clip(lower=0), title=f"{importances.idxmax()} matters most to the model",
                                  subtitle="Loss of score when the column is shuffled, top 15", xlabel="Importance",
                                  fmt="{:.3f}", top_n=15)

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
        'model': Pipeline([("prep", prep), *([("reduce", fewer)] if fewer is not None else []), ("model", model)]),
        'fewer': rd.in_words(fewer, prepared) if fewer is not None else None,
        'schema': schema,
        'profile': build_profile(X_raw_train, schema),
        'prediction_profile': prediction_profile(y_proba[:, 1] if is_binary and y_proba is not None else y_pred),
        'metrics': metrics,
        'positive': unique_classes[1] if is_binary else None,
        'fig_cm': fig_cm,
        'fig_feat': fig_feat,
        'fig_roc': fig_roc,
        'fig_pr': fig_pr,
        'fig_thresh': fig_thresh,
        'fig_proba': fig_proba,
        'fig_knn_elbow': fig_knn_elbow,
        'fig_calibration': (calibration_plot(np.asarray(y_test) == unique_classes[1], y_proba[:, 1])
                            if is_binary and y_proba is not None and len(y_test) >= 60 else None),
        'baseline_accuracy': float(pd.Series(y_test).value_counts(normalize=True).max()),
        'train_accuracy': float(accuracy_score(y_train, model.predict(X_train))),
        'rare_share': float(pd.Series(y_train).value_counts(normalize=True).min()),
        'df': pd.DataFrame({"Actual": y_test, "Predicted": y_pred}),
        'y_test': y_test,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'best_params': best_params,
        'best_cv_score': best_cv_score,
        'feature_cols': list(schema),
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
        X_train, X_test, y_train, y_test = split_data(
            X_tr_in, y_tr_in, kwargs.get('groups'), test_size=kwargs.get('test_size', 0.2))
    elif len(args) == 4:
        X_train, X_test, y_train, y_test = args
    else:
        X_in, y_in = kwargs.get('X', kwargs.get('X_in')), kwargs.get('y', kwargs.get('y_in'))
        if X_in is not None and y_in is not None:
            X_train, X_test, y_train, y_test = split_data(X_in, y_in, kwargs.get('groups'))
        else:
            X_train, X_test = kwargs['X_train'], kwargs['X_test']
            y_train, y_test = kwargs['y_train'], kwargs['y_test']

    params = kwargs.get('params') or {}
    model_type = kwargs.get('model_name', kwargs.get('model_type', "Linear Regression (OLS)"))
    alpha = kwargs.get('alpha', params.get("alpha", 1.0))
    l1_ratio = kwargs.get('l1_ratio', params.get("l1_ratio", 0.5))

    # Raw features in, encoding learned on the training rows only
    schema = build_schema(X_train)
    X_raw_train = coerce_frame(X_train, schema)
    prep = build_preprocessor(schema)
    X_train = prep.fit_transform(X_raw_train)
    X_test = prep.transform(coerce_frame(X_test, schema))
    fewer, prepared = rd.step(kwargs.get('reduce'), False, schema), X_train.shape[1]
    if fewer is not None:
        X_train = fewer.fit_transform(X_train, y_train)
        X_test = fewer.transform(X_test)

    model = estimator(model_type, False, alpha=alpha, l1_ratio=l1_ratio)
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

    linear = hasattr(model, "coef_")
    if linear:
        coefs = pd.Series(model.coef_, index=X_train.columns)
        top_coef = coefs.abs().idxmax() if len(coefs) else ""
        fig_coef = ft.diverging_barh(
            coefs,
            title=f"{top_coef} has the largest coefficient" if top_coef else "Regression coefficients",
            subtitle="Change in target per standard deviation (numbers) or category against the average category · green = positive, red = negative",
            xlabel="Coefficient", fmt="{:+,.3g}"
        )
    else:
        importances = shuffled_importance(model, X_test, y_test)
        fig_coef = ft.ranked_barh(importances.clip(lower=0), title=f"{importances.idxmax()} matters most to the model",
                                  subtitle="Loss of R² when the column is shuffled, top 15", xlabel="Importance", fmt="{:.3f}", top_n=15)
    numeric = [c for c, i in schema.items() if i["kind"] != "category"]

    res_dict = {
        'model': Pipeline([("prep", prep), *([("reduce", fewer)] if fewer is not None else []), ("model", model)]),
        'fewer': rd.in_words(fewer, prepared) if fewer is not None else None,
        'schema': schema,
        'profile': build_profile(X_raw_train, schema),
        'prediction_profile': prediction_profile(y_pred),
        'metrics': metrics,
        'train_r2': float(r2_score(y_train, model.predict(X_train))),
        'fig_pred': fig_pred,
        'fig_res': fig_res,
        'fig_coef': fig_coef,
        'feature_importance': (coefs.reindex(coefs.abs().sort_values(ascending=False).index).rename_axis("Feature").reset_index(name="Coefficient") if linear
                               else importances.sort_values(ascending=False).rename_axis("Feature").reset_index(name="Importance")),
        'checks': regression_checks(X_train, y_train, model.predict(X_train), r2, numeric) if linear else None,
        'df': pd.DataFrame({"Actual": y_test, "Predicted": y_pred, "Residual": residuals}),
        'y_test': y_test,
        'y_pred': y_pred,
        'feature_cols': list(schema)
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


def _cluster_scatter(df_res, label_col, title, subtitle, noise_label=None, names=None):
    """`names`: group -> name for the legend. The numbers stay on the map."""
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
                   edgecolors="none", label=(names or {}).get(c, f"Cluster {c}"))
        cx, cy = df_res.loc[m, "PCA1"].median(), df_res.loc[m, "PCA2"].median()
        ax.annotate(f"{c}", (cx, cy), fontsize=11, fontweight="bold", color=ft.INK,
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=col, lw=1.5))
    if noise_label is not None and (labels == noise_label).any():
        m = labels == noise_label
        ax.scatter(df_res.loc[m, "PCA1"], df_res.loc[m, "PCA2"], s=26, marker="x",
                   color=ft.NEGATIVE, alpha=0.8, label="Noise / anomaly")
    if names or len(clusters) > ft.MAX_CATEGORIES or noise_label is not None:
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

    # The score compares every pair of rows, so large files are sampled
    sil_score = (silhouette_score(X_scaled, labels, sample_size=min(len(X), 10_000), random_state=42)
                 if k > 1 and len(X) > k else 0.0)

    df_res = df.loc[X.index].copy()
    df_res["Cluster"] = labels.astype(str)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_res["PCA1"] = coords[:, 0]
    df_res["PCA2"] = coords[:, 1]

    quality = "well-separated" if sil_score >= 0.5 else "moderately separated" if sil_score >= 0.25 else "overlapping"
    draw = partial(
        _cluster_scatter, df_res, "Cluster",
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

    by_k = silhouette_by_k(X_scaled)
    centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=num_cols)

    return {
        'df_res': df_res,
        'silhouette_score': sil_score,
        'fig': draw(),
        'map': lambda names: draw(names=names),
        'fig_elbow': fig_elbow,
        'fig_silhouette': silhouette_plot(by_k, k) if len(by_k) else None,
        'best_k': int(by_k.idxmax()) if len(by_k) else None,
        'labels': labels,
        'centroids': centroids
    }


def silhouette_by_k(X_scaled, most: int = 10) -> pd.Series:
    """How well separated the groups are for each number of groups. The highest value is the best supported."""
    ks = range(2, min(most, len(X_scaled) - 1) + 1)
    return pd.Series({k: silhouette_score(X_scaled, KMeans(k, random_state=42, n_init=5).fit_predict(X_scaled),
                                          sample_size=min(len(X_scaled), 3000), random_state=42) for k in ks}, dtype=float)


def silhouette_plot(scores: pd.Series, k: int):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(scores.index, scores, color=ft.TEAL, marker="o", ms=5, lw=2)
    best = int(scores.idxmax())
    if k in scores.index:
        ax.plot([k], [scores[k]], "o", color=ft.NEGATIVE, ms=9, zorder=3)
    ft.reference_line(ax, k, "x", f"Selected k = {k}", color=ft.INK)
    ax.set_ylim(min(0, scores.min()), max(0.5, scores.max() * 1.15))
    ft.style_axes(ax, f"Best separated with {best} clusters (silhouette {scores.max():.2f})",
                  "Over 0.5 = clear groups · 0.25–0.5 = weak · below 0.25 = hardly any groups",
                  xlabel="Number of clusters (k)", ylabel="Silhouette", grid_axis="y")
    fig.tight_layout()
    return fig


def run_hierarchical_clustering(df, num_cols=None, k=3, most: int = 3000):
    """Groups rows bottom-up (Ward). Needs all distances between rows, so large files are sampled."""
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    if len(X) > most:
        X = X.sample(most, random_state=42)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    tree = linkage(scaled, method="ward")
    labels = fcluster(tree, k, criterion="maxclust") - 1
    df_res = df.loc[X.index].copy()
    df_res["Cluster"] = labels.astype(str)
    df_res[["PCA1", "PCA2"]] = PCA(n_components=2, random_state=42).fit_transform(scaled)
    score = silhouette_score(scaled, labels) if 1 < len(set(labels)) < len(X) else 0.0
    fig_tree, ax = plt.subplots(figsize=(11, 4.2))
    cut = (tree[-k, 2] + tree[-k + 1, 2]) / 2 if 1 < k <= len(tree) else None
    dendrogram(tree, truncate_mode="lastp", p=30, ax=ax, color_threshold=cut, above_threshold_color=ft.REFERENCE, leaf_font_size=8)
    if cut:
        ax.axhline(cut, color=ft.INK, ls="--", lw=1)
    ft.style_axes(ax, f"Cutting at the dashed line gives {k} clusters",
                  "Tall branches = groups far apart · numbers in brackets = rows in the branch", xlabel="", ylabel="Distance", grid_axis="y")
    fig_tree.tight_layout()
    draw = partial(_cluster_scatter, df_res, "Cluster", f"{k} clusters (silhouette {score:.2f})",
                   f"Hierarchical (Ward) on {len(num_cols)} standardised variables, 2D PCA projection")
    return {"df_res": df_res, "labels": labels, "silhouette_score": float(score), "sampled": len(X), "fig_tree": fig_tree,
            "centroids": X.groupby(labels, observed=True).mean().rename_axis("Cluster"),
            "fig": draw(), "map": lambda names: draw(names=names)}


def run_tsne(df, num_cols=None, color=None, perplexity: int = 30, most: int = 2000):
    """2D map where similar rows lie close. For looking only: distances between groups mean nothing."""
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    if len(X) < 10:
        raise ValueError("t-SNE needs at least 10 rows without missing values.")
    if len(X) > most:
        X = X.sample(most, random_state=42)
    xy = TSNE(2, perplexity=min(perplexity, (len(X) - 1) // 3), random_state=42, init="pca").fit_transform(StandardScaler().fit_transform(X))
    out = pd.DataFrame(xy, columns=["t-SNE 1", "t-SNE 2"], index=X.index)
    if color:
        out[color] = df.loc[X.index, color]
    fig = ft.scatter_relationship(out, "t-SNE 1", "t-SNE 2", hue=color, trend=False, title="Similar rows lie close together",
                                  subtitle=f"t-SNE on {len(num_cols)} variables, {len(X):,} rows · distances between groups cannot be compared")
    return {"df": out, "fig": fig, "sampled": len(X)}


def run_dbscan_clustering(df, num_cols=None, eps=0.5, min_samples=5, most: int = 20_000):
    num_cols = _resolve_num_cols(df, num_cols)
    X = df[num_cols].dropna()
    if len(X) > most:      # every row is compared with its neighbours, which fills the memory on long files
        X = X.sample(most, random_state=42)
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

    draw = partial(
        _cluster_scatter, df_res, "DBSCAN_Cluster",
        title=f"{n_clusters} dense clusters, {n_noise:,} points flagged as noise ({n_noise / max(len(X), 1):.1%})",
        subtitle=f"DBSCAN eps = {eps}, min_samples = {min_samples} · red × = noise/anomaly · 2D PCA projection",
        noise_label="-1"
    )

    return {
        'df_res': df_res,
        'fig': draw(),
        'map': lambda names: draw(names=names),
        'labels': labels,
        'sampled': len(X),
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
    every = PCA(random_state=42).fit(X_scaled).explained_variance_ratio_

    return {
        'needed': rd.components_needed(every),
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
def predict_on_unseen_data(model, schema, unseen_df, target_col=None, is_classification=True, threshold=0.50, positive=None):
    """
    Scores new rows with the encoding learned in training. The probability and the threshold are about the class `positive`.
    Returns (scored rows, warnings). Raises InputError if a needed column is missing or has the wrong type.
    """
    X, warnings = validate_input(unseen_df, schema)
    scored_df = unseen_df.copy()
    pred_col = f"Predicted_{target_col}" if target_col else "Predicted"

    classes = getattr(model, "classes_", []) if is_classification else []
    if len(classes) == 2 and hasattr(model, "predict_proba"):
        at = _place(classes, positive)
        proba = model.predict_proba(X)[:, at]
        scored_df[f"Probability_{target_col}" if target_col else "Probability"] = proba
        scored_df[pred_col] = np.where(proba >= threshold, classes[at], classes[1 - at])
    else:
        scored_df[pred_col] = model.predict(X)
    return scored_df, warnings


# =============================================================================
# 5. MODEL COMPARISON (AutoML, scikit-learn)
# =============================================================================
def run_automl_experiment(df, target_col, task_type="Classification", selected_features=None,
                          session_id=42, fold=5, group_col=None):
    """
    Ranks candidate models by cross-validation on the training rows. The hold-out
    set is used once, to evaluate the winner, so its score is not flattered by selection.
    """
    feats = [c for c in (selected_features or df.columns) if c in df.columns and c not in (target_col, group_col)]
    if not feats:
        raise ValueError("Select at least one feature.")
    df_exp = df.dropna(subset=[target_col])
    groups = df_exp[group_col] if group_col else None
    is_class = task_type == "Classification"
    X_tr, X_te, y_tr, y_te = split_data(df_exp[feats], df_exp[target_col], groups, stratify=is_class, seed=session_id)

    if is_class:
        candidates = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ("K-Nearest Neighbors (KNN)", KNeighborsClassifier(n_neighbors=5)),
            ("Naïve Bayes", GaussianNB()),
            (GRADIENT_BOOSTING, HistGradientBoostingClassifier(random_state=42))
        ]
        scoring = {"Accuracy": "accuracy", "F1": "f1_weighted", "Recall": "recall_weighted",
                   "MCC": "matthews_corrcoef"}
        if y_tr.nunique() == 2:
            scoring["AUC"] = "roc_auc"
        sort_col, smallest = "F1", int(y_tr.value_counts().min())
        if y_tr.nunique() < 2 or (smallest < 2 and groups is None):
            raise ValueError(f"'{target_col}' does not work as a class: it needs at least two values with several "
                             "rows each. Pick another target, or use Regression for numbers.")
    else:
        candidates = [
            ("Linear Regression (OLS)", least_squares()),
            ("Ridge Regression (L2)", Ridge(random_state=42)),
            ("Lasso Regression (L1)", Lasso(random_state=42)),
            ("ElasticNet Regression", ElasticNet(random_state=42)),
            ("Random Forest", RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2)),
            (GRADIENT_BOOSTING, HistGradientBoostingRegressor(random_state=42))
        ]
        scoring = {"R2": "r2", "MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error"}
        sort_col, smallest = "R2", len(y_tr)

    if groups is not None:
        g_tr = groups.loc[X_tr.index].astype(str)
        cv = GroupKFold(max(2, min(fold, g_tr.nunique())))
    else:
        g_tr = None
        n = max(2, min(fold, smallest))
        cv = (StratifiedKFold if is_class else KFold)(n, shuffle=True, random_state=session_id)

    schema = build_schema(X_tr)
    X_cv = coerce_frame(X_tr, schema)
    rows = []
    for name, est in candidates:
        res = cross_validate(Pipeline([("prep", build_preprocessor(schema)), ("model", est)]),
                             X_cv, y_tr, groups=g_tr, cv=cv, scoring=scoring)
        row = {"Model": name}
        for label, scorer in scoring.items():
            row[label] = round(float(np.mean(res[f"test_{label}"])) * (-1 if scorer.startswith("neg_") else 1), 4)
        row[f"{sort_col} std"] = round(float(np.std(res[f"test_{sort_col}"])), 4)
        rows.append(row)

    leaderboard = pd.DataFrame(rows).sort_values(sort_col, ascending=False).reset_index(drop=True)
    best = leaderboard.iloc[0]["Model"]
    scores = leaderboard.set_index("Model")[sort_col]
    evaluate = train_and_eval_classifier if is_class else train_and_eval_regressor
    ev = evaluate(X_tr, X_te, y_tr, y_te, model_name=best)

    result = {k: ev.get(k) for k in ("model", "schema", "profile", "prediction_profile", "metrics", "positive", "feature_cols",
                                     "fig_cm", "fig_roc", "fig_pr", "fig_pred", "fig_res")}
    result.update({
        "engine": "scikit-learn",
        "leaderboard": leaderboard,
        "best_model": ev["model"],
        "best_model_name": best,
        "best_params": ev["model"]["model"].get_params(),
        "fig_feat": ev.get("fig_feat") or ev.get("fig_coef"),
        "fig_leaderboard": ft.ranked_barh(
            scores, title=f"{best} leads on {sort_col}",
            subtitle=f"Mean {sort_col} in cross-validation · {len(X_tr):,} training rows",
            xlabel=sort_col, fmt="{:.3f}", top_n=None, highlight=best),
    })
    return result
