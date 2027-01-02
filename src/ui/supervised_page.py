"""Machine learning with an answer to learn from: choose columns, check the table, train, evaluate and improve."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import model_advice as advice
from src import readiness
from src import reduce as rd
from src import tuning
from src.analytics import generate_ft_model_audit_pdf_bytes
from src.glossary import tip
from src.machine_learning import class_to_find, train_and_eval_classifier, train_and_eval_regressor
from src.model_pipeline import split_data, suggest_features
from src.ui import monitoring_page, prepare_page
from src.ui.cache import cache_data
from src.ui.interpret_box import explain
from src.ui.keep import keep, restore
from src.ui.lazy_tabs import intro_tabs
from src.ui.tables import headings
from src.viz_interactive import tuning_curve

OWN = {"cls": ("ml_cls_target", "ml_cls_positive", "cls_positive_for", "ml_cls_algo", "ml_cls_features", "cls_features_for", "ml_cls_group", "radio_cls_mode", "slider_cls_threshold", "chk_grid_search", "search_size_cls", "search_score_cls", "chk_balance", "mselect_ensemble_base_models", "slider_cv",
               "hp_C", "hp_max_depth", "hp_n_est", "hp_knn_k", "cls_way", "cls_count", "cls_share", "cls_anyway"),
       "reg": ("ml_reg_target", "ml_reg_algo", "ml_reg_features", "reg_features_for", "ml_reg_group", "reg_alpha", "reg_l1_ratio", "chk_grid_search_reg", "search_size_reg", "search_score_reg", "slider_cv_reg", "reg_way", "reg_count", "reg_share", "reg_anyway")}
START = {"slider_cls_threshold": 0.5, "slider_cv": 5, "slider_cv_reg": 5, "hp_C": 1.0, "hp_max_depth": 5, "hp_n_est": 100, "hp_knn_k": 5, "reg_alpha": 1.0, "reg_l1_ratio": 0.5,
         "mselect_ensemble_base_models": ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"]}
# setting -> the control that decides it, so that a tested improvement can be put to use
CONTROL = {"balanced": "chk_balance", "max_depth": "hp_max_depth", "C": "hp_C", "n_neighbors": "hp_knn_k"}


@cache_data(show_spinner="Checking whether the table is ready …", max_entries=8)
def _check(df, target, features: tuple, classification: bool, group, made_from: tuple = ()):
    return readiness.check(df, target, list(features), classification, group, made_from)


# -----------------------------------------------------------------------------
# Before training
# -----------------------------------------------------------------------------
def _features(df, target, key: str, classification: bool, table) -> list:
    """The column picker, with a ranking on request. The choice starts again for another table or target."""
    chosen, options = f"ml_{key}_features", [c for c in df.columns if c != target]
    if st.session_state.get(f"{key}_features_for") != (table, target) or chosen not in st.session_state:
        st.session_state[chosen] = suggest_features(df, target, 5)
        st.session_state[f"{key}_features_for"] = (table, target)
    st.session_state[chosen] = [c for c in st.session_state[chosen] if c in options]
    features = st.multiselect("Choose features (X)", options, key=chosen, help=tip("Feature"))

    with st.expander("🔎 Help me choose the columns (feature selection)", expanded=st.session_state.get(f"{key}_rank", {}).get("of") == (table, target, tuple(df.columns), len(df))):
        st.caption("Ranks all the columns by how much worse new rows are predicted without them. Only the training rows are used, so the test stays fair.")
        if st.button("Rank the columns", key=f"btn_rank_{key}", help=tip("btn_rank")):
            try:
                with st.spinner("Ranking the columns..."):
                    rows = df.dropna(subset=[target])
                    X, _, y, _ = split_data(rows[options], rows[target], stratify=classification)
                    st.session_state[f"{key}_rank"] = {"of": (table, target, tuple(df.columns), len(df)), "table": rd.rank(X, y, classification)}
            except ValueError as e:
                st.warning(f"The columns could not be ranked: {e}")
        kept = st.session_state.get(f"{key}_rank")
        if kept and kept["of"] == (table, target, tuple(df.columns), len(df)):
            order = kept["table"]
            st.dataframe(order, hide_index=True, width="stretch", column_config={
                "Strength": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d", help=tip("Feature selection")), "Why": st.column_config.TextColumn(width="large")})
            good = list(order.Column[order.Keep])
            if good:
                def use():
                    st.session_state[chosen] = good
                st.button(f"Use the {len(good)} suggested column{'s' if len(good) > 1 else ''}", key=f"btn_use_rank_{key}", on_click=use, disabled=set(good) == set(features), help=tip("btn_use_rank"))
            else:
                st.warning("No column predicts the target better than chance. New columns will help more than another model.")
    return features


def _fewer(key: str, n: int) -> dict:
    """Reduction as a part of the model: learned from the training rows, and saved with it."""
    a, b = st.columns(2)
    way = a.selectbox("Fewer columns in the model", rd.WAYS, key=f"{key}_way", help=tip("reduce_way"))
    if way == rd.STRONGEST and n > 1:
        most = max(2, n)
        st.session_state[f"{key}_count"] = min(st.session_state.get(f"{key}_count", max(1, (n + 1) // 2)), most)
        return {"way": way, "count": b.slider("Number of columns to keep", 1, most, key=f"{key}_count", help=tip("reduce_count"))}
    if way == rd.COMPONENTS:
        st.session_state.setdefault(f"{key}_share", 90)
        return {"way": way, "share": b.slider("Variation to keep (%)", 50, 99, key=f"{key}_share", help=tip("reduce_share")) / 100}
    return {"way": rd.ALL}


def _ready(df, target, features: list, key: str, classification: bool, group, source) -> bool:
    """The control before training. Serious faults stop the training until the user says otherwise."""
    st.markdown("#### 🚦 Is the table ready for a model?", help=tip("H: 🚦 Is the table"))
    if not features:
        st.info("Choose at least 1 feature column.")
        return True
    made_from = prepare_page.labels(source).get(target, ())
    found = _check(df, target, tuple(features), classification, group, made_from)
    st.session_state[f"{key}_ready"] = {"table": prepare_page.table_name(source), "target": target, "found": found, "own": [c for c in features if c in made_from]}
    bad, watch = ([f for f in found if f.status == s] for s in (readiness.BAD, readiness.WATCH))
    if bad:
        st.warning(f"**Not ready.** Fix first: {'; '.join(f'{f.check.lower()} ({f.measured})' for f in bad)}.")
    elif watch:
        st.info(f"Ready, with {len(watch)} thing{'s' if len(watch) > 1 else ''} to look at: {', '.join(f.check.lower() for f in watch)}.")
    else:
        st.success(f"Ready. All {len(found)} checks are fine.")
    with st.expander("See all the checks", expanded=bool(bad)):
        st.dataframe(pd.DataFrame([{"Check": f.check, "Status": f.status, "Measured": f.measured, "What it means": f.meaning} for f in found]),
                     hide_index=True, width="stretch", column_config={"What it means": st.column_config.TextColumn(width="large")})
        st.caption("Gaps are filled, numbers scaled and categories turned into columns automatically, learned from the training rows only.")
    out = readiness.leave_out(found, features)
    if out:
        def drop():
            st.session_state[f"ml_{key}_features"] = [c for c in features if c not in out]
        st.button(f"Leave out {', '.join(map(str, out[:4]))}{f' and {len(out) - 4} more' if len(out) > 4 else ''}", key=f"btn_drop_{key}", on_click=drop, help=tip("btn_drop"))
    who = next((f.together for f in found if f.together is not None), None)
    if who is not None:
        def together():
            st.session_state[f"ml_{key}_group"] = who
        st.button(f"Keep the rows of each {who} together", key=f"btn_together_{key}", on_click=together, help=tip("btn_together"))
    return not bad or st.checkbox("Train anyway", key=f"{key}_anyway", help=tip("train_anyway"))


# -----------------------------------------------------------------------------
# After training
# -----------------------------------------------------------------------------
def _keep(key: str, table, df, target, features, group, settings: dict, res, algorithm: str, path, rows: int, threshold=None) -> None:
    """The result stays on the page until another model is trained or another table is opened."""
    classification = key == "cls"
    found = res["search"]["best"] if res.get("search") else {}
    direct = ("C", "max_depth", "n_neighbors") if classification else ("alpha", "l1_ratio")
    tuned, extra = {k: v for k, v in found.items() if k in direct}, {k: v for k, v in found.items() if k not in direct}
    for k in [k for k in res if k.startswith("fig_") and res[k] is not None]:
        plt.close(res[k])
    try:
        shown = ("Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "Average Precision", "Threshold", "TP", "TN", "FP", "FN")
        pdf = generate_ft_model_audit_pdf_bytes(algorithm + (f" · precision and recall are about “{res['positive']}”" if res.get("positive") is not None else ""), {k: v for k, v in res["metrics"].items() if k in shown or not classification},
                                                fig_roc=res.get("fig_roc") or res.get("fig_cm") or res.get("fig_pred"), fig_feat=res.get("fig_feat") or res.get("fig_coef")).getvalue()
    except Exception as e:
        pdf = str(e)
    st.session_state[f"{key}_run"] = {"table": table, "target": target, "features": features, "group": group, "settings": settings, "effective": {**settings, **tuned, "extra": extra, "own": st.session_state[f"{key}_ready"]["own"]},
                                      "res": res, "pdf": pdf, "rows": len(df)}
    best = {**res["best_params"]} if classification else {**(found or {"alpha": settings["alpha"], "l1_ratio": settings["l1_ratio"]}), **({"Fewer columns": res["fewer"]} if res["fewer"] else {})}
    st.session_state[f"trained_{key}"] = {"result": {**{k: res[k] for k in ("model", "schema", "profile", "prediction_profile", "metrics")}, "positive": res.get("positive"), "best_params": best},
                                          "algorithm": algorithm, "target": target, "is_classification": classification, "data_path": path, "rows": rows,
                                          **({"threshold": threshold} if threshold is not None else {})}


def _kept(key: str, table, df, now: tuple):
    """The last result for this table, with a note when the choices above have changed since."""
    run = st.session_state.get(f"{key}_run")
    if not run or run["table"] != table or run["rows"] != len(df):
        return None
    st.success(f"✅ {run['settings']['model_name']} was trained successfully! Target: {run['target']}.")
    if now != (run["target"], run["features"], run["group"], run["settings"]):
        st.caption("⚠️ The choices above have changed since this model was trained. Train again to see their effect.")
    if run["res"]["fewer"]:
        st.caption(f"🧹 {run['res']['fewer']}.")
    return run


def _pdf(run, key: str) -> None:
    if isinstance(run["pdf"], str):
        st.warning(f"Could not create the audit PDF: {run['pdf']}")
        return
    st.download_button("📄 Download Model Audit PDF", data=run["pdf"], file_name=f"model_audit_{run['settings']['model_name'].replace(' ', '_')}.pdf",
                       mime="application/pdf", key=f"btn_download_{key}_audit", on_click="ignore", help=tip("btn_download_audit"))


def _apply(key: str, change: dict) -> None:
    for name, value in change.items():
        if name == "model_name":
            st.session_state[f"ml_{key}_algo"] = value
        elif name == "reduce":
            st.session_state[f"{key}_way"] = value["way"]
            if "count" in value:
                st.session_state[f"{key}_count"] = value["count"]
            if "share" in value:
                st.session_state[f"{key}_share"] = round(100 * value["share"])
        else:
            st.session_state[CONTROL[name]] = value
    if set(change) - {"balanced", "reduce"}:
        st.session_state["chk_grid_search" if key == "cls" else "chk_grid_search_reg"] = False       # the search would overrule the tested setting


def _weak(df, run, classification: bool) -> pd.DataFrame:
    """Error analysis: the kinds of rows the model gets wrong more often than the rest."""
    if "weak" not in run:
        run["weak"] = advice.weak_spots(df.loc[run["res"]["df"].index, run["features"]], run["res"], classification)
    st.markdown("#### 🔬 Where is the model wrong?", help=tip("H: 🔬 Where is"))
    if run["weak"].empty:
        st.caption("No kind of row has clearly larger errors than the rest of the test rows.")
    else:
        st.dataframe(run["weak"][["Where", "Rows", "Measured"]], hide_index=True, width="stretch", column_config={"Measured": st.column_config.TextColumn("Error", width="large")})
        st.caption("Look at these rows first. More data of this kind, or a column that explains them, helps more than another algorithm.")
    return run["weak"]


def _evaluate(df, run, key: str) -> None:
    """The findings, where the errors are, tested improvements, and an interpretation by the language model."""
    classification, settings = key == "cls", run["effective"]
    found = advice.review(run["res"], classification, settings)
    st.markdown("#### 🩺 How good is the model, and what can be improved?", help=tip("H: 🩺 How good"))
    line = advice.verdict(found)
    (st.success if all(f.status == advice.OK for f in found) else st.warning)(f"**{line}**")
    st.dataframe(pd.DataFrame([{"Check": f.check, "Status": f.status, "Measured": f.measured, "Advice": f.advice} for f in found]), hide_index=True, width="stretch",
                 column_config={"Measured": st.column_config.TextColumn(width="medium"), "Advice": st.column_config.TextColumn(width="large")})

    weak = _weak(df, run, classification)
    tests = advice.ideas(found, classification, settings, len(run["features"]))
    if st.button("🧪 Test the improvements", key=f"btn_improve_{key}", disabled=not tests, help=tip("btn_improve")):
        bar = st.progress(0.0)
        rows = df.dropna(subset=[run["target"]])
        try:
            run["tried"] = advice.try_out(rows[run["features"]], rows[run["target"]], classification, settings, tests, rows[run["group"]] if run["group"] is not None else None,
                                          progress=lambda share, label: bar.progress(share, f"Testing: {label}"))
            run["tests"] = tests
        except ValueError as e:
            st.warning(f"The improvements could not be tested: {e}")
        bar.empty()
    tried = run.get("tried")
    if tried is not None:
        number = st.column_config.NumberColumn
        st.dataframe(tried, hide_index=True, width="stretch", column_config={tried.columns[1]: number(format="%.3f", help=tip("Cross-validation")), "Gain": number(format="%+.3f"),
                                                                             "Chance": number(format="±%.3f", help=tip("chance_gain"))})
        top = advice.best(tried)
        if top is None:
            st.info("No change is better than chance on these rows. Better or more columns will help more than another setting.")
        else:
            label, change = run["tests"][top]
            st.caption(("Clearly better" if tried.Result.iloc[top + 1] == "Better" else "The gain may still be chance")
                       + ". Measured on the training rows. Train again to see the effect on the test rows.")
            st.button(f"Use “{label}”", key=f"btn_apply_{key}", on_click=_apply, args=(key, change), help=tip("btn_apply"))

    searched = f"\nGrid search: {tuning.in_words(run['res']['search'])}" if run["res"].get("search") else ""
    explain(key, advice.question(found, tried, settings, run["target"], classification, run["res"].get("feature_importance"), weak, run["res"]["schema"], run["res"].get("positive")) + searched, all(f.status == advice.OK for f in found))


def _search(key: str, algo: str, classification: bool, rows: int) -> dict:
    """The choices for the grid search. {} when it is off or the model has nothing to search."""
    end = "" if key == "cls" else "_reg"
    if not tuning.can_tune(algo):
        st.caption("This model has no settings to search." + (" Ridge, Lasso and ElasticNet are linear models that have." if not classification else " It combines the models chosen above."))
        return {}
    if not st.checkbox("Search for the best settings automatically (GridSearchCV)", value=False, key=f"chk_grid_search{end}", help=tip("chk_grid_search")):
        return {}
    a, b = st.columns(2)
    size = a.selectbox("How many settings", tuning.SIZES, key=f"search_size_{key}", help=tip("search_size"))
    score = b.selectbox("Compare by", list(tuning.scores(classification)), key=f"search_score_{key}", help=tip("search_score"))
    folds = st.slider("Cross-Validation Folds (k-fold)", 3, 10, key=f"slider_cv{end}", help=tip("Cross-validation"))
    n = tuning.combinations(algo, classification, size, min(int(0.8 * rows * (1 - 1 / folds)), tuning.ROWS))
    st.caption(f"Up to {n} settings × {folds} folds = {n * folds} trainings." + (" This can take several minutes for this model." if n * folds > 100 and ("Forest" in algo or "Boosting" in algo) else ""))
    return {"grid_search": True, "cv_folds": folds, "search_size": size, "search_score": score}


def searched(found: dict, key: str) -> None:
    """The best settings, all that were tried, and what the most important setting does."""
    (st.success if found["better"] else st.info)(f"🎯 {tuning.in_words(found)}")
    with st.expander(f"All {found['tried']} settings that were tried", icon=":material/tune:"):
        number = st.column_config.NumberColumn
        st.dataframe(found["table"], hide_index=True, width="stretch", key=f"tbl_search_{key}",
                     column_config={found["measure"]: number(format="%.4g", help=tip("Cross-validation")), "Spread": number(format="%.3g", help=tip("Cross-validation")), "On the training rows": number(format="%.4g", help=tip("Overfitting")),
                                    "Standard": st.column_config.CheckboxColumn(help=tip("search_standard"))})
        if found["curve"]:
            st.plotly_chart(tuning_curve(found), theme=None, key=f"plot_search_{key}")


def render_classification(df, targets: list, path, source, table) -> None:
    restore("cls", OWN["cls"], table, START, {"ml_cls_target": targets})
    _classification(df, targets, path, source, table)
    keep("cls", OWN["cls"], table)


def _classification(df, targets: list, path, source, table) -> None:
    st.subheader("1. Supervised Classification Modeling", help=tip("H: 1. Supervised Classification"))
    st.markdown("Predict categories or yes/no outcomes (Ref: *Data Science in Python - Classification*).")
    if not targets:
        st.info("The table has no column to predict.")
        return
    a, b = st.columns(2)
    cls_target = a.selectbox("Choose target column (y)", targets, key="ml_cls_target", help="Columns with few different values come first, since they can be predicted as classes.")
    cls_algo = b.selectbox("Choose classification algorithm",
                           ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes", "Gradient Boosting", "Voting Classifier (Soft Ensemble)"],
                           key="ml_cls_algo", help=tip("ml_cls_algo"))
    positive = _positive(df[cls_target], (table, cls_target))
    picked = _features(df, cls_target, "cls", True, table)
    cls_group = st.selectbox("Keep rows together by (optional)", [None] + [c for c in df.columns if c != cls_target], key="ml_cls_group", help=tip("keep_together"))
    features = [c for c in picked if c != cls_group]
    reduce = _fewer("cls", len(features))

    st.divider()
    col_m_mode, col_m_thresh = st.columns(2)

    with col_m_mode:
        st.markdown("#### 🎛️ Classification mode & decision threshold", help=tip("Threshold"))
        cls_mode = st.radio(
            "Choose prediction mode",
            ["Hard Classification (Standard argmax / 0.50 Threshold)", "Soft Classification (adjustable probability threshold)"],
            key="radio_cls_mode", help=tip("radio_cls_mode")
        )

    with col_m_thresh:
        threshold_val = 0.50
        if "Soft Classification" in cls_mode:
            threshold_val = st.slider(
                "Decision threshold",
                min_value=0.05, max_value=0.95, step=0.01,
                key="slider_cls_threshold", help=tip("Threshold")
            )
            st.caption("💡 **Adjusting the threshold:** Lower it (e.g. to 0.20) to find more of the class you look for and reduce false negatives (FN / type II errors in variance and fraud audits).")

    st.divider()
    selected_ensemble_models = ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors (KNN)"]
    if "Voting" in cls_algo or "Ensemble" in cls_algo:
        st.markdown("#### 🤝 Ensemble Base Model Selection (Voting='soft')", help=tip("Ensemble"))
        selected_ensemble_models = st.multiselect(
            "Choose 3 base models for the soft voting ensemble",
            ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)", "Naïve Bayes"],
            key="mselect_ensemble_base_models", help=tip("Ensemble")
        )
        st.caption("💡 **Soft Voting Ensemble (voting='soft'):** Combines the predicted probabilities P(Y=1) of the 3 chosen models (*Ref: Data Science in Python - Classification.pdf*).")

    col_hp1, col_hp2 = st.columns(2)

    with col_hp1:
        st.markdown("#### ⚡ Hyperparameter Search & Tuning", help=tip("Hyperparameter"))
        grid_search = _search("cls", cls_algo, True, len(df))

        balance = cls_algo in ("Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting") and st.checkbox(
            "Give rare classes more weight", value=False, key="chk_balance", help=tip("chk_balance"))
        shares = df[cls_target].value_counts(normalize=True)
        if len(shares) > 1 and shares.iloc[-1] < 0.2 / len(shares) * 2 and len(shares) <= 50:
            st.caption(f"Imbalanced target: “{shares.index[0]}” is {shares.iloc[0]:.0%} of the rows and “{shares.index[-1]}” only "
                       f"{shares.iloc[-1]:.1%}. Look at recall and F1, not just accuracy.")

    with col_hp2:
        C_val = 1.0
        max_depth_val = 5
        n_est_val = 100
        n_neighbors_val = 5

        if not grid_search:
            tuned = ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors (KNN)"]
            more = st.expander("More options") if cls_algo in tuned else None
            if cls_algo in ["Logistic Regression"]:
                C_val = more.slider("Regularization strength (C)", 0.01, 10.0, step=0.05, key="hp_C", help=tip("hp_C"))
            elif cls_algo in ["Decision Tree", "Random Forest"]:
                max_depth_val = more.slider("Max tree depth (max_depth)", 1, 20, key="hp_max_depth", help=tip("hp_max_depth"))
                if cls_algo == "Random Forest":
                    n_est_val = more.slider("Number of trees (n_estimators)", 10, 300, step=10, key="hp_n_est", help=tip("hp_n_est"))
            elif cls_algo in ["K-Nearest Neighbors (KNN)"]:
                n_neighbors_val = more.slider("Number of neighbours (k)", 1, 15, key="hp_knn_k", help=tip("hp_knn_k"))

    ready = _ready(df, cls_target, features, "cls", True, cls_group, source)
    settings = {"model_name": cls_algo, **grid_search, "threshold": threshold_val,
                "classification_mode": "Soft Classification" if "Soft" in cls_mode else "Hard Classification", "ensemble_models": selected_ensemble_models,
                "C": C_val, "max_depth": max_depth_val, "n_estimators": n_est_val, "n_neighbors": n_neighbors_val, "balanced": balance, "reduce": reduce, "positive": positive}
    if st.button("🚀 Train & Evaluate Model", key="btn_run_cls", type="primary", disabled=not ready, help=tip("btn_run_cls")):
        if not features:
            st.error("Choose at least 1 feature column.")
        else:
            try:
                with st.spinner("Training the classification model..."):
                    rows = df.dropna(subset=[cls_target])
                    found = train_and_eval_classifier(rows[features], rows[cls_target], groups=rows[cls_group] if cls_group else None, voting="soft", **settings)
                    _keep("cls", table, df, cls_target, features, cls_group, settings, found, cls_algo, path, len(rows), threshold_val)
            except Exception as e:
                st.session_state.pop("trained_cls", None)
                st.session_state.pop("cls_run", None)
                st.error(f"Error while training the model: {e}")
    run = _kept("cls", table, df, (cls_target, features, cls_group, settings))
    if run:
        _classes(run)
        _pdf(run, "cls")
        _evaluate(df, run, "cls")
    monitoring_page.save_model("cls")


def _positive(y: pd.Series, basis: tuple):
    """The class to find, when there are two. Starts with 1, or the rarer one."""
    start = class_to_find(y)
    if start is None:
        st.session_state.pop("ml_cls_positive", None)
        return None
    options = sorted(y.dropna().unique().tolist(), key=str)
    if st.session_state.get("cls_positive_for") != basis or st.session_state.get("ml_cls_positive") not in options:
        st.session_state["ml_cls_positive"], st.session_state["cls_positive_for"] = next(o for o in options if o == start), basis
    return st.radio("Which answer do you want to find?", options, key="ml_cls_positive", horizontal=True, help=tip("ml_cls_positive"))


def about(positive, classes: int) -> str:
    """What the numbers below are about. Precision without a class can be read the wrong way round."""
    if positive is None:
        return f"Precision, recall and F1 are averages over the {classes} classes, weighted by their size."
    return f"🎯 Precision, recall, F1, positives and negatives are about finding **{positive}**. A missed case is a “{positive}” that the model did not find."


def _classes(run) -> None:
    res = run["res"]
    if res.get("best_params"):
        shown = {k: v for k, v in res["best_params"].items() if k != "Fewer columns"}
        if res.get("search"):
            searched(res["search"], "cls")
        elif shown:
            st.info(f"🎯 **Chosen hyperparameters:** `{shown}`")
    # Metrics Cards
    m = res['metrics']
    st.markdown(about(res.get("positive"), pd.Series(res["y_test"]).nunique()))
    of = f" · {str(res['positive'])[:18]}" if res.get("positive") is not None else ""
    col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
    col_m1.metric("Accuracy", f"{m['Accuracy']:.3f}", help=tip("Accuracy"))
    col_m2.metric(f"Precision{of}", f"{m['Precision']:.3f}", help=tip("Precision"))
    col_m3.metric(f"Recall{of}", f"{m['Recall']:.3f}", help=tip("Recall"))
    col_m4.metric("Specificity", f"{m['Specificity']:.3f}", help=tip("Specificity"))
    col_m5.metric(f"F1{of}", f"{m['F1-Score']:.3f}", help=tip("F1"))
    col_m6.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}" if m['ROC-AUC'] is not None else "N/A", help=tip("ROC-AUC"))

    gain, gap = m['Accuracy'] - res['baseline_accuracy'], res['train_accuracy'] - m['Accuracy']
    (st.caption if gain > 0.02 else st.warning)(
        f"Always guessing the most common class gives accuracy {res['baseline_accuracy']:.3f}. "
        + ("The model is better than that." if gain > 0.02 else "The model is hardly better than that on this measure. Look at recall and F1."))
    if gap > 0.1:
        st.warning(f"Accuracy is {res['train_accuracy']:.3f} in training and {m['Accuracy']:.3f} in the test. The model is probably "
                   "overfitted. Try a lower tree depth, stronger regularization or fewer features.")

    # Audit Error Matrix (FN vs FP)
    st.markdown("#### 🛡️ Audit view & confusion matrix (FN vs FP)", help=tip("H: 🛡️ Audit"))
    col_fn1, col_fn2, col_fn3, col_fn4 = st.columns(4)
    col_fn1.metric("True Positives (TP)", f"{m['True Positives (TP)']}", help=tip("True positive"))
    col_fn2.metric("False Negatives (FN - Type II)", f"{m['False Negatives (FN)']}", delta="⚠️ Risk (missed cases)" if m['False Negatives (FN)'] > 0 else "No FN", delta_color="inverse",
        help=tip("False negative"))
    col_fn3.metric("False Positives (FP - Type I)", f"{m['False Positives (FP)']}", delta="False alarm" if m['False Positives (FP)'] > 0 else "No FP", delta_color="off",
        help=tip("False positive"))
    col_fn4.metric("True Negatives (TN)", f"{m['True Negatives (TN)']}", help=tip("True negative"))

    # Visualizations Tabs
    st.write("#### 📊 Model charts & diagnostics")
    t_cm, t_roc, t_pr, t_thresh, t_calib, t_elbow, t_feat = intro_tabs([
        "🧱 Confusion Matrix",
        "📈 ROC curve",
        "🎯 Precision-recall curve",
        "⚖️ Threshold Tradeoff (FP vs FN)",
        "🌡️ Calibration",
        "📉 KNN Elbow Plot",
        "📊 Feature importance / coefficients"
    ])

    with t_cm:
        st.pyplot(res['fig_cm'])

    with t_roc:
        if res['fig_roc'] is not None:
            st.pyplot(res['fig_roc'])
        else:
            st.info("The ROC curve needs a two-class target (0/1) and probabilities.")

    with t_pr:
        if res.get('fig_pr') is not None:
            st.pyplot(res.get('fig_pr'))
        else:
            st.info("The precision-recall curve needs a two-class target (0/1).")

    with t_thresh:
        if res.get('fig_thresh') is not None:
            col_th1, col_th2 = st.columns(2)
            col_th1.pyplot(res.get('fig_thresh'))
            if res.get('fig_proba') is not None:
                col_th2.pyplot(res.get('fig_proba'))
        else:
            st.info("The threshold chart needs a two-class target and a model with probabilities.")

    with t_calib:
        if res['fig_calibration'] is not None:
            st.pyplot(res['fig_calibration'])
            st.caption("Matters when you use the probability itself, for example for expected loss. Weighting rare classes makes the probabilities too high.")
        else:
            st.info("Calibration needs a target with two classes and at least 60 test rows.")

    with t_elbow:
        if res.get('fig_knn_elbow') is not None:
            st.pyplot(res['fig_knn_elbow'])
            st.caption("💡 **KNN Elbow Plot (error rate vs. k):** Shows how the test and training error change with the number of neighbours (k). The 'elbow' (the k where the error is lowest or flattens out) balances overfitting (low k) and underfitting (high k).")
        else:
            st.info("📉 The KNN elbow plot is drawn automatically when K-Nearest Neighbors (KNN) is the chosen algorithm.")

    with t_feat:
        if res['fig_feat'] is not None:
            st.pyplot(res['fig_feat'])
        elif res.get('feature_importance') is not None:
            st.dataframe(res['feature_importance'], column_config=headings(res['feature_importance']))
        else:
            st.info("This model has no feature importances or coefficients to show.")


def render_regression(df, targets: list, path, source, table) -> None:
    restore("reg", OWN["reg"], table, START, {"ml_reg_target": targets})
    _regression(df, targets, path, source, table)
    keep("reg", OWN["reg"], table)


def _regression(df, targets: list, path, source, table) -> None:
    st.subheader("2. Supervised Regression Modeling", help=tip("H: 2. Supervised Regression"))
    st.markdown("Predict numbers (Ref: *Data Science in Python - Regression*).")
    if not targets:
        st.info("The table has no number to predict.")
        return
    a, b = st.columns(2)
    reg_target = a.selectbox("Choose target column (y)", targets, key="ml_reg_target", help=tip("Target column"))
    reg_algo = b.selectbox("Choose regression model",
                           ["Linear Regression (OLS)", "Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression", "Random Forest", "Gradient Boosting"],
                           key="ml_reg_algo", help=tip("ml_reg_algo"))
    picked = _features(df, reg_target, "reg", False, table)
    reg_group = st.selectbox("Keep rows together by (optional)", [None] + [c for c in df.columns if c != reg_target], key="ml_reg_group", help=tip("keep_together"))
    features = [c for c in picked if c != reg_group]
    reduce = _fewer("reg", len(features))

    alpha_val = 1.0
    l1_ratio_val = 0.5
    st.markdown("#### ⚡ Hyperparameter Search & Tuning", help=tip("Hyperparameter"))
    grid_search = _search("reg", reg_algo, False, len(df))
    if not grid_search and reg_algo in ["Ridge Regression (L2)", "Lasso Regression (L1)", "ElasticNet Regression"]:
        col_rhp1, col_rhp2 = st.expander("More options").columns(2)
        alpha_val = col_rhp1.slider("Regularization factor (alpha)", 0.01, 20.0, step=0.1, key="reg_alpha",
            help=tip("Regularization"))
        if reg_algo == "ElasticNet Regression":
            l1_ratio_val = col_rhp2.slider("L1 Ratio (Lasso/Ridge mix)", 0.0, 1.0, step=0.05, key="reg_l1_ratio",
                help=tip("reg_l1_ratio"))

    ready = _ready(df, reg_target, features, "reg", False, reg_group, source)
    settings = {"model_name": reg_algo, "alpha": alpha_val, "l1_ratio": l1_ratio_val, "reduce": reduce, **grid_search}
    if st.button("🚀 Train Regression Model", key="btn_run_reg", type="primary", disabled=not ready, help=tip("btn_run_reg")):
        if not features:
            st.error("Choose at least 1 feature column.")
        else:
            try:
                with st.spinner("Training the regression model..."):
                    rows = df.dropna(subset=[reg_target])
                    found = train_and_eval_regressor(rows[features], rows[reg_target], groups=rows[reg_group] if reg_group else None, **settings)
                    _keep("reg", table, df, reg_target, features, reg_group, settings, found, reg_algo, path, len(rows))
            except Exception as e:
                st.session_state.pop("trained_reg", None)
                st.session_state.pop("reg_run", None)
                st.error(f"Error while training the regression: {e}")
    run = _kept("reg", table, df, (reg_target, features, reg_group, settings))
    if run:
        _numbers(run)
        _pdf(run, "reg")
        _evaluate(df, run, "reg")
    monitoring_page.save_model("reg")


def _numbers(run) -> None:
    res = run["res"]
    if res["search"]:
        searched(res["search"], "reg")
    # Metrics
    rm = res['metrics']
    col_rm1, col_rm2, col_rm3, col_rm4, col_rm5 = st.columns(5)
    col_rm1.metric("R² Score", f"{rm['R-squared (R2)']:.4f}", help=tip("R²"))
    col_rm2.metric("Adjusted R²", f"{rm['Adjusted R2']:.4f}", help=tip("Adjusted R²"))
    col_rm3.metric("MAE", f"{rm['MAE']:.4f}", help=tip("MAE"))
    col_rm4.metric("MSE", f"{rm['MSE']:.4f}", help=tip("MSE"))
    col_rm5.metric("RMSE", f"{rm['RMSE']:.4f}", help=tip("RMSE"))

    # Actual vs Predicted & Residual Plots (FT Correlation / Deviation)
    col_rp1, col_rp2 = st.columns(2)
    col_rp1.pyplot(res['fig_pred'])
    col_rp2.pyplot(res['fig_res'])
    st.pyplot(res['fig_coef'])
    if res['checks']:
        st.markdown("#### 🔎 Can the coefficients be trusted?", help=tip("H: 🔎 Can the coeff"))
        left, right = st.columns([5, 3])
        left.dataframe(res['checks']['table'], hide_index=True, width="stretch",
                       column_config={"Meaning": st.column_config.TextColumn(width="large")})
        if res['checks']['fig'] is not None:
            right.pyplot(res['checks']['fig'])
        st.caption("Judged by size, not p-value: in large files even trivial deviations become significant. A coefficient shows a relation, not a cause.")
