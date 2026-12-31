"""Machine learning, fewer dimensions: PCA that says how many components are needed and what each one stands for."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import cluster_choice as cc
from src import interpret, viz_3d
from src import viz_style as ft
from src.glossary import tip
from src.machine_learning import run_pca_decomposition
from src.ui.interpret_box import explain


def _meaning(loadings: pd.DataFrame, component: str, most: int = 4) -> str:
    """The columns that pull a component most, the strongest first."""
    v = loadings[component]
    v = v[v.abs().sort_values(ascending=False, kind="stable").index]
    v = v[v.abs() >= 0.5 * v.abs().iloc[0]][:most]
    return ", ".join(f"{'high' if x > 0 else 'low'} {c}" for c, x in v.items())


def render(df, features: list, table, logs: list) -> None:
    if len(features) < 2:
        st.info("Choose at least 2 columns.")
        return
    most = min(10, len(features))
    if most > 2:
        st.session_state["pca_n_comp"] = min(st.session_state.get("pca_n_comp", 2), most)
        count = st.slider("Number of principal components", 2, most, key="pca_n_comp", help=tip("PCA"))
    else:
        count = 2
    basis = (table, tuple(features), tuple(logs), count, len(df))
    if st.button("🚀 Run PCA", key="btn_run_pca", help=tip("btn_run_pca")):
        rows = df[features].dropna()
        if len(rows) < 3:
            st.error("Too few rows without missing values.")
            return
        found = run_pca_decomposition(cc.with_logs(rows, logs), features, n_components=count)
        plt.close(found["fig_var"])
        st.session_state["pca"] = {"basis": basis, "found": found}
    kept = st.session_state.get("pca")
    if not kept or kept["basis"] != basis:
        return
    found = kept["found"]
    names, need, map_ = list(found["loadings"].columns), found["needed"], found["df_pca"]
    st.success(f"PCA finished! Total explained variance: {found['total_explained_variance'] * 100:.2f}%")
    st.info(f"Of {len(features)} columns, {need[0.8]} component{'s' if need[0.8] > 1 else ''} keep 80% of the variation, {need[0.9]} keep 90% and {need[0.95]} keep 95%. "
            + ("The columns repeat each other, so merging them loses little." if need[0.9] <= len(features) / 2 else "The columns measure different things, so merging them loses information."))
    a, b = st.columns(2)
    a.pyplot(found["fig_var"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    some = map_.sample(3000, random_state=42) if len(map_) > 3000 else map_
    ax.scatter(some.PC1, some.PC2, s=16, color=ft.TEAL, alpha=0.5, edgecolors="none")
    ft.style_axes(ax, "Rows close together are alike", f"{len(some):,} rows on the first two components", xlabel="PC1", ylabel="PC2", grid_axis="both")
    fig.tight_layout()
    b.pyplot(fig)
    plt.close(fig)

    if count >= 3:
        st.plotly_chart(viz_3d.cloud(map_[["PC1", "PC2", "PC3"]], pd.Series(cc.NORMAL, index=map_.index), "The first three components", f"{found['cumulative_variance_ratio'][2]:.0%} of the variation is shown · turn it with the mouse"), theme=None, key="pca_space")
    meaning = {c: _meaning(found["loadings"], c) for c in names}
    st.markdown("#### 📊 Explained variance per component", help=tip("PCA"))
    st.dataframe(pd.DataFrame({"Component": names, "Explained %": [f"{v:.2%}" for v in found["explained_variance_ratio"]],
                               "Total %": [f"{v:.2%}" for v in found["cumulative_variance_ratio"]], "A high value means": list(meaning.values())}), hide_index=True, width="stretch")
    st.markdown("#### 🧭 Component loadings", help=tip("H: 🧭 Component loadings"))
    st.dataframe(found["loadings"].style.background_gradient(cmap=ft.DIVERGING_CMAP, vmin=-1, vmax=1), width="stretch")

    explain("pca", *interpret.components(features, need, meaning, found["explained_variance_ratio"]))

    def rows() -> bytes:
        new = map_.rename(columns={c: c if c not in df.columns else f"{c} (PCA)" for c in map_})
        return df.loc[map_.index].join(new).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download the rows with their components", rows, file_name="components.csv", mime="text/csv", key="btn_dl_pca", on_click="ignore", help=tip("btn_dl_pca"))
    st.caption("To use PCA in a model, open Classification or Regression and choose “Merge the columns with PCA” under “Fewer columns in the model”. Then it learns from the training rows only.")
