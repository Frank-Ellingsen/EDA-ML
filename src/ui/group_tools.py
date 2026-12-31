"""What every way of grouping rows shares: the 3D view, and the groups as a column that the whole app can use."""
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import cluster_choice as cc
from src import viz_3d
from src.glossary import tip
from src.ui import navigation, prepare_page

PRESSED, OWN = "All the columns, pressed onto three axes (PCA)", "Three columns I choose"


def space(df, features: list, labels: pd.Series, logs: list, key: str) -> None:
    """`labels`: row -> name of its group."""
    st.markdown("#### 🧊 3D view", help=tip("H: 🧊 3D view"))
    if len(features) < 3:
        st.caption("A 3D view needs at least 3 columns. Choose more columns at the top.")
        return
    a, b = st.columns([2, 3])
    how = a.radio("Axes", [PRESSED, OWN], key=f"space_{key}", help=tip("space"))
    rows = df.loc[labels.index, features].astype(float)
    if how == OWN:
        spread = cc.with_logs(rows, logs)
        far = ((spread.groupby(labels.to_numpy()).mean() - spread.mean()) / spread.std()).abs().max().sort_values(ascending=False)      # the columns that tell the groups apart best
        axes = b.multiselect("Columns on the axes", features, default=[c for c in far.index[:3]], max_selections=3, key=f"space_axes_{key}_{'|'.join(map(str, features))}", help=tip("space_axes"))
        if len(axes) < 3:
            st.caption("Choose three columns.")
            return
        points, on_log = rows[axes], [c for c in axes if c in logs and rows[c].min() > 0]
        note = f"{len(rows):,} rows · turn it with the mouse, zoom with the wheel, click a name to hide it"
    else:
        pca = PCA(3, random_state=42)
        points = pd.DataFrame(pca.fit_transform(StandardScaler().fit_transform(cc.with_logs(rows, logs))), columns=["PC1", "PC2", "PC3"], index=rows.index)
        on_log, note = [], f"{pca.explained_variance_ratio_.sum():.0%} of the variation is shown · turn it with the mouse, click a name to hide it"
    st.plotly_chart(viz_3d.cloud(points, labels, "Rows close together are alike", note, on_log), theme=None, key=f"space_chart_{key}")


def as_labels(df, labels: pd.Series, made_from: list, path: str, name: str, key: str) -> None:
    """Turns the groups into a column, so that supervised learning can use them as the answer."""
    st.markdown("#### 🏷️ Use the groups in further analysis", help=tip("H: 🏷️ Use the groups"))
    st.caption("Adds the groups as a column on all the pages. Then you can train a classifier with the groups as the target, compare them under Statistics, or pivot by them.")
    own = prepare_page.labels(path)
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    typed = a.text_input("Name of the new column", value=name, key=f"label_name_{key}", max_chars=40, help=tip("label_name")).strip() or name
    taken = typed in df.columns and typed not in own

    def add(train: bool):
        prepare_page.add_label(path, typed, df, labels, made_from)
        if train:
            rest = [c for c in df.columns if c not in made_from and c not in own and c != typed]
            st.session_state["ml_cls_target"] = typed
            navigation.open_tab("open_ml", "🎯 Supervised Classification")
            st.session_state["label_said"] = f"“{typed}” is the target now. " + ("" if rest else "All the other columns were used to make the groups, so a high score only shows that the groups can be recognised.")
        else:
            st.session_state["label_said"] = f"“{typed}” is now a column on all the pages."
    b.button("Add the column", key=f"btn_label_{key}", disabled=taken, on_click=add, args=(False,), width="stretch", help=tip("btn_label"))
    b.button("Add it and train a classifier on it", key=f"btn_label_train_{key}", type="primary", disabled=taken, on_click=add, args=(True,), width="stretch", help=tip("btn_label_train"))
    if taken:
        st.warning(f"{typed} is already a column in the file. Choose another name.")
    missing = len(df) - len(labels)
    if missing:
        st.caption(f"{missing:,} rows have no group, because they have missing values or were not in the sample. A classifier trained on the groups can place them.")
    for i, x in enumerate(own):
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.write(f"**{x}** is in use, made from {', '.join(map(str, own[x]))}.")
        b.button("Remove", key=f"btn_label_remove_{key}_{i}", on_click=prepare_page.remove_label, args=(path, x), help=tip("btn_prepare_bin_remove"))
