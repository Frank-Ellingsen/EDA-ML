"""Machine learning, groups of rows: K-Means, hierarchical and DBSCAN, with names that can be suggested and changed."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import assistant as ai
from src import cluster_choice as cc
from src import cluster_names as cn
from src import interpret
from src.cluster_choice import DENSITY, KMEANS, TREE
from src.glossary import tip
from src.machine_learning import run_dbscan_clustering, run_hierarchical_clustering, run_kmeans_clustering
from src.ui import local_ai
from src.ui import group_tools
from src.ui.assistant_page import pick_model
from src.ui.interpret_box import explain

METHODS = (KMEANS, TREE, DENSITY)


def render(df, features: list, method: str, table: str, logs: list, path: str) -> None:
    """`logs`: the columns the method sees as logarithms. Names and averages use the original numbers.
    The groups stay on the page until another table, method, column or setting is chosen."""
    if method == DENSITY:
        a, b = st.columns(2)
        settings = {"eps": a.slider("Epsilon (eps)", 0.05, 5.0, step=0.05, key="dbscan_eps", help=tip("dbscan_eps")),
                    "min_samples": b.slider("Min Samples", 2, 20, key="dbscan_min_samples", help=tip("dbscan_min_samples"))}
        run = st.button("🚀 Run DBSCAN", key="btn_run_dbscan", help=tip("btn_run_dbscan"))
    elif method == TREE:
        settings = {"k": st.slider("Number of clusters (k)", 2, 10, key="hier_k", help=tip("Number of clusters"))}
        run = st.button("🚀 Run hierarchical clustering", key="btn_run_hier", help=tip("btn_run_hier"))
    else:
        settings = {"k": st.slider("Number of clusters (k)", 2, 10, key="kmeans_k", help=tip("Number of clusters"))}
        run = st.button("🚀 Run K-Means", key="btn_run_kmeans", help=tip("btn_run_kmeans"))
    basis = (table, method, tuple(features), tuple(settings.items()), tuple(logs), len(df))
    if run:
        rows = df[features].dropna() if features else df.head(0)
        if len(features) < 2:
            st.error("Choose at least 2 columns.")
            return
        if len(rows) <= settings.get("k", 1):
            st.error("Too few rows without missing values.")
            return
        with st.spinner("Finding the groups..."):
            work = {KMEANS: run_kmeans_clustering, TREE: run_hierarchical_clustering, DENSITY: run_dbscan_clustering}[method]
            found = work(cc.with_logs(rows, logs), features, **settings)
        shape = cn.profile(rows.loc[found["df_res"].index].astype(float), found["labels"])
        st.session_state["clusters"] = {"basis": basis, "found": found, "profile": shape, "names": cn.from_numbers(shape), "of": len(rows),
                                        "run": st.session_state.get("clusters", {}).get("run", 0) + 1}
    kept = st.session_state.get("clusters")
    if not kept or kept["basis"] != basis:
        return
    found = kept["found"]
    if method == DENSITY:
        st.success(f"DBSCAN finished! Number of clusters: {found['n_clusters']} | Outliers/noise: {found['n_noise']}")
    else:
        st.success(f"{'K-Means' if method == KMEANS else 'Hierarchical clustering'} finished! Silhouette score: {found['silhouette_score']:.4f}")
    if found.get("sampled", kept["of"]) < kept["of"]:
        st.caption(f"Based on {found['sampled']:,} random rows, since the method compares the rows with each other.")
    names = _names(kept)
    labels = pd.Series(found["labels"], index=found["df_res"].index).astype(str).map(names)
    if len(kept["profile"].distance.drop("-1", errors="ignore")):
        group_tools.as_labels(df, labels, features, path, "Group", "cluster")
    if method == DENSITY:
        _density(found, names, settings, cc.with_logs(df[features], logs), features)
    else:
        {KMEANS: _kmeans, TREE: _tree}[method](found, names, settings)
    if len(kept["profile"].distance.drop("-1", errors="ignore")) == 0:
        st.warning("No dense area was found, so all the rows are outliers. Raise eps, or compare the methods above.")
        return
    group_tools.space(df, features, labels, logs, "cluster")
    fig = cc.profile_plot(kept["profile"], names)
    st.pyplot(fig)
    plt.close(fig)
    _tables(df, kept, names, features)
    explain("cluster", *interpret.clusters(method, kept["profile"], names, found.get("silhouette_score")))


def _names(kept) -> dict:
    """The names in use: from the numbers, from the language model, or typed."""
    p, groups = kept["profile"], [g for g in kept["profile"].rows.index if g != "-1"]
    if not groups:
        return kept["names"]
    key = lambda g: f"cluster_name_{kept['run']}_{g}"
    st.markdown("#### 🏷️ Name the groups", help=tip("H: 🏷️ Name the groups"))
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    model = pick_model(a, local_ai.models(), "cluster_model", "the names are made from the numbers only")
    if b.button("✨ Let the AI assistant suggest names", key="btn_name_clusters", disabled=model is None, help=tip("btn_name_clusters")):
        try:
            with st.spinner(f"{model} is thinking of names. It can take half a minute on this machine."):
                got = cn.read("".join(ai.chat(model, cn.RULES, cn.question(p), 40 * len(groups) + 60)), p)
        except Exception as e:
            local_ai.failed()
            st.warning(f"The language model did not answer ({e}). The names are as before.")
        else:
            taken = {n.casefold() for g, n in kept["names"].items() if g not in got}
            got = {g: n for g, n in got.items() if n.casefold() not in taken}
            for g, n in got.items():
                kept["names"][g] = st.session_state[key(g)] = n
            left = len(groups) - len(got)
            if left:
                st.warning(f"The model gave no usable name for {left} of {len(groups)} groups. Those keep the name they had.")
            else:
                st.caption(f"Suggested by {model}. A name is a guess from the averages: check it against the numbers beside it.")
    for g in groups:
        a, b = st.columns([2, 3], vertical_alignment="center")
        st.session_state.setdefault(key(g), kept["names"][g])
        typed = a.text_input(f"Group {g} · {p.rows[g]:,} rows ({p.rows[g] / p.rows.sum():.0%})", key=key(g), max_chars=60, help=tip("cluster_name"))
        kept["names"][g] = typed.strip() or cn.from_numbers(p)[g]
        b.caption(cn.in_words(p, g, 4))
    return kept["names"]


def _map(place, found, names) -> None:
    fig = found["map"](names)      # drawn again when a name changes
    place.pyplot(fig)
    plt.close(fig)


def _kmeans(found, names, settings) -> None:
    a, b = st.columns(2)
    a.markdown("#### 📍 K-Means 2D PCA Clusters", help=tip("K-means"))
    _map(a, found, names)
    b.markdown("#### 📉 K-Means Elbow Plot (Inertia vs. k)", help=tip("Inertia"))
    b.pyplot(found["fig_elbow"])
    if found["fig_silhouette"] is not None:
        a, b = st.columns(2)
        a.pyplot(found["fig_silhouette"])
        if found["best_k"] != settings["k"]:
            b.info(f"The numbers support {found['best_k']} clusters better than {settings['k']}. Still, choose the number that gives groups you can act on.")


def _tree(found, names, _) -> None:
    st.pyplot(found["fig_tree"])
    _map(st, found, names)


def _density(found, names, settings, ready, features) -> None:
    a, b = st.columns(2)
    _map(a, found, names)
    fig = cc.distance_plot(ready, features, settings["eps"], settings["min_samples"])
    b.pyplot(fig)
    plt.close(fig)


def _tables(df, kept, names, features) -> None:
    p = kept["profile"]
    name = pd.Series(names).reindex(p.rows.index)
    a, b = st.columns(2)
    a.markdown("#### 📊 Cluster sizes", help=tip("DBSCAN" if "-1" in names else "Number of clusters"))
    a.dataframe(pd.DataFrame({"Group": p.rows.index, "Name": name.to_numpy(), "Rows": p.rows.to_numpy(), "Share": (p.rows / p.rows.sum()).map("{:.1%}".format).to_numpy()}), hide_index=True)
    b.markdown("#### 🎯 Cluster centroids (mean per cluster)", help=tip("H: 🎯 Cluster centroids"))
    b.dataframe(p.mean.set_axis([f"{g} · {n}" for g, n in name.items()]))

    def rows() -> bytes:
        labels = pd.Series(kept["found"]["labels"], index=kept["found"]["df_res"].index).astype(str)
        new, n = "Group", 1
        while new in df.columns:
            n += 1
            new = f"Group {n}"
        return df.loc[labels.index].assign(**{new: labels.map(names)}).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download the rows with their group", rows, file_name="groups.csv", mime="text/csv", key="btn_dl_clusters", on_click="ignore", help=tip("btn_dl_clusters"))
