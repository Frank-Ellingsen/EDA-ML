"""Machine learning without a known answer: which method fits the data, and the page for each method."""
import matplotlib.pyplot as plt
import streamlit as st

from src import cluster_choice as cc
from src import scan
from src.glossary import tip
from src.machine_learning import run_tsne
from src.ui import anomaly_page, cluster_page, pca_page
from src.ui.cache import cache_data
from src.ui.keep import keep, restore

PCA_, TSNE_ = "PCA Dimensionality Reduction", "t-SNE Map"
METHODS = [*cluster_page.METHODS, anomaly_page.METHOD, PCA_, TSNE_]
KEYS = ("mselect_uns_feats", "select_uns_algo", "uns_logs", "kmeans_k", "hier_k", "dbscan_eps", "dbscan_min_samples", "anomaly_method", "anomaly_share", "anomaly_need", "anomaly_eps", "pca_n_comp")
START = {"kmeans_k": 3, "hier_k": 3, "dbscan_eps": 0.5, "dbscan_min_samples": 5}


@cache_data(show_spinner="Trying three methods on the data …", max_entries=4)
def _compare(df, columns: tuple):
    return cc.compare(df, list(columns))


def _use(found: dict) -> None:
    st.session_state["select_uns_algo"] = found["best"]
    s = found["settings"]
    if "k" in s:
        st.session_state["kmeans_k" if found["best"] == cc.KMEANS else "hier_k"] = s["k"]
    else:
        st.session_state["dbscan_eps"], st.session_state["dbscan_min_samples"] = min(5.0, max(0.05, round(s["eps"], 2))), s["min_samples"]


@cache_data(show_spinner=False, max_entries=6)
def _start(df, numbers: tuple) -> list:
    return scan.amounts(df.head(5000), list(numbers), 2) or list(numbers[:4])


def render(df, numbers: list, colours: list, path, table) -> None:
    st.subheader("3. Unsupervised Learning, Clustering & Dimensionality Reduction", help=tip("H: 3. Unsupervised"))
    st.markdown("Clustering, unusual rows and dimensionality reduction without known answers (Ref: *Data Science in Python - Unsupervised Learning*).")
    restore("uns", KEYS, table, {**START, "mselect_uns_feats": _start(df, tuple(numbers))})
    st.session_state["mselect_uns_feats"] = [c for c in st.session_state["mselect_uns_feats"] if c in numbers] or _start(df, tuple(numbers))
    features = st.multiselect("Choose numeric columns for the analysis", numbers, key="mselect_uns_feats", help=tip("mselect_uns_feats"))
    tails = cc.skewed(df, features)
    logs = tails if tails and st.checkbox(f"Use the logarithm of {', '.join(map(str, tails))}", key="uns_logs", help=tip("uns_logs")) else []
    if tails and not logs:
        st.caption(f"💡 {', '.join(map(str, tails))} {'has' if len(tails) == 1 else 'have'} a few very large values that can decide the groups alone. The logarithm lets the other rows count too.")
    ready = cc.with_logs(df[features], logs) if features else df[[]]
    _which(ready, features, (table, tuple(features), tuple(logs), len(df)))
    method = st.selectbox("Choose method", METHODS, key="select_uns_algo", help=tip("select_uns_algo"))
    if method in cluster_page.METHODS:
        cluster_page.render(df, features, method, table, logs, path)
    elif method == anomaly_page.METHOD:
        anomaly_page.render(df, features, logs, table, path)
    elif method == PCA_:
        pca_page.render(df, features, table, logs)
    else:
        _tsne(ready.join(df[[c for c in colours if c not in features]]), features, colours)
    keep("uns", KEYS, table)


def _which(ready, features: list, basis: tuple) -> None:
    """Tries the methods on the data and shows the difference, so the choice can be seen and not only read."""
    on = st.session_state.get("compared") == basis
    with st.expander("🧭 Which method fits my data?", expanded=True):
        st.caption("Tries K-Means, hierarchical clustering and DBSCAN on the chosen columns, and shows the same rows coloured by each of them.")
        if st.button("Compare the methods", key="btn_compare", disabled=len(features) < 2, help=tip("btn_compare")):
            st.session_state["compared"] = basis
            on = True
        if not on:
            return
        try:
            found = _compare(ready, tuple(features))
        except ValueError as e:
            st.warning(str(e))
            return
        (st.success if found["best"] else st.warning)(f"**{found['best'] or 'No clear groups'}.** {found['why']}")
        fig = cc.compare_plot(found)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(found["table"], hide_index=True, width="stretch", column_config={
            "Silhouette": st.column_config.NumberColumn(format="%.2f", help=tip("Silhouette")), "Neighbours together": st.column_config.NumberColumn(format="percent", help=tip("neighbours_together")),
            "Outliers": st.column_config.NumberColumn(format="percent", help=tip("DBSCAN"))})
        st.caption(f"Tried on {found['rows']:,} rows. Silhouette favours round groups, so shapes are judged by whether close neighbours end up together.")
        if found["best"]:
            st.button(f"Use {found['best']} with these settings", key="btn_use_compare", type="primary", on_click=_use, args=(found,), help=tip("btn_use_compare"))


def _tsne(df, features: list, colours: list) -> None:
    a, b = st.columns(2)
    colour = a.selectbox("Colour by", [None] + colours, key="tsne_color", help=tip("tsne_color"))
    perplexity = b.slider("Perplexity", 5, 50, 30, key="tsne_perp", help=tip("tsne_perp"))
    if st.button("🚀 Make t-SNE map", key="btn_run_tsne", help=tip("btn_run_tsne")):
        if len(features) < 2:
            st.error("Choose at least 2 columns.")
            return
        try:
            with st.spinner("Drawing the map..."):
                st.pyplot(run_tsne(df, features, colour, perplexity)["fig"])
        except ValueError as e:
            st.error(str(e))
