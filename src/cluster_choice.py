"""Which way of finding groups, or unusual rows, fits these numbers? Every method is tried on the data and judged on the same measures."""
from __future__ import annotations

import textwrap
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src import viz_style as ft
from src.interpret import num

KMEANS, TREE, DENSITY = "K-Means Clustering", "Hierarchical Clustering", "DBSCAN Density Clustering"
ROWS = 2000              # rows used to compare the methods
MOST = 20_000            # rows used by methods that compare rows with their neighbours
FOREST, LOCAL, BOTH, SPARSE = "Isolation Forest", "Local Outlier Factor", "Marked by both", "DBSCAN"
UNUSUAL, NORMAL = "Unusual", "Normal"


def skewed(df: pd.DataFrame, columns: list) -> list:
    """Columns without negative values and with a long tail, where the logarithm shows the pattern better."""
    out = []
    for c in columns:
        v = df[c].dropna().astype(float)
        if len(v) > 20 and v.nunique() > 10 and v.min() >= 0 and v.skew() > 2 and abs(np.log1p(v).skew()) < v.skew() / 2:
            out.append(c)
    return out


def with_logs(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """log(1 + value), which also copes with 0."""
    return df.assign(**{str(c): np.log1p(df[c].astype(float)) for c in columns}) if columns else df


COMPACT = 0.55           # silhouette of round groups that stand apart. Moons, rings and spirals stay below it, however they are cut


def neighbours_needed(columns: int) -> int:
    return int(np.clip(2 * columns, 5, 20))


def distances(X: np.ndarray, k: int) -> np.ndarray:
    """Distance from each row to neighbour number k, sorted."""
    k = min(k, len(X) - 1)
    return np.sort(NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1])


def _together(X: np.ndarray, labels: np.ndarray) -> float:
    """Share of the nearest neighbours that are in the same group. Falls when a method cuts through a dense area, whatever its shape."""
    use = labels != -1
    if use.sum() < 12:
        return 0.0
    near = NearestNeighbors(n_neighbors=11).fit(X[use]).kneighbors(X[use])[1][:, 1:]
    return float((labels[use][near] == labels[use][:, None]).mean())


def _score(X, labels) -> float:
    use = labels != -1
    return float(silhouette_score(X[use], labels[use])) if 1 < len(set(labels[use])) < use.sum() else 0.0


def _real(labels: np.ndarray) -> np.ndarray:
    """A handful of rows is not a group but outliers (-1), also when the method gives them a number of their own."""
    size = pd.Series(labels).value_counts()
    return np.where(pd.Series(labels).map(size) >= max(3, 0.03 * len(labels)), labels, -1)


def _dense(X: np.ndarray, need: int):
    """The DBSCAN result with real groups and little noise, over several distances. None when there is no such result."""
    far, best = distances(X, need), None
    for q in (0.8, 0.85, 0.9, 0.95, 0.98, 0.995):
        eps = float(np.quantile(far, q))
        if eps <= 0:
            continue
        labels = DBSCAN(eps=eps, min_samples=need).fit_predict(X)
        size = pd.Series(labels[labels != -1]).value_counts()
        noise = float((labels == -1).mean())
        big = int((size >= max(5, 0.03 * len(X))).sum())
        if big >= 2 and noise <= 0.25 and size[size < max(5, 0.03 * len(X))].sum() <= 0.05 * len(X):
            worth = _together(X, labels) * (1 - noise)
            if best is None or worth > best[0]:
                best = (worth, q, labels, noise)
    return best


def compare(df: pd.DataFrame, columns: list) -> dict:
    """Tries the three methods. Returns the table, the best method with settings and reason, and what is needed for the maps."""
    X = df[columns].dropna().astype(float)
    if len(X) < 20 or len(columns) < 2:
        raise ValueError("The comparison needs at least 2 columns and 20 rows without missing values.")
    some = X.sample(ROWS, random_state=42) if len(X) > ROWS else X
    Z = StandardScaler().fit_transform(some)
    tries, ks = {}, range(2, min(9, len(Z) // 5 + 1))
    for name, make in ((KMEANS, lambda k: KMeans(k, random_state=42, n_init=5)), (TREE, lambda k: AgglomerativeClustering(k))):
        runs = {k: make(k).fit_predict(Z) for k in ks}
        runs = {k: _real(v) for k, v in runs.items()}
        k = max(runs, key=lambda k: (_score(Z, runs[k]) - 0.5 * float((runs[k] == -1).mean())))
        tries[name] = {"labels": runs[k], "settings": {"k": k}, "silhouette": _score(Z, runs[k]), "together": _together(Z, runs[k]), "noise": float((runs[k] == -1).mean())}
    need = neighbours_needed(len(columns))
    dense = _dense(Z, need)
    if dense:
        full = StandardScaler().fit_transform(X.sample(MOST, random_state=42) if len(X) > MOST else X)
        eps = float(np.ceil(np.quantile(distances(full, need), dense[1]) * 20) / 20)       # more rows lie closer, so the distance is found again
        tries[DENSITY] = {"labels": dense[2], "settings": {"eps": eps, "min_samples": need}, "silhouette": _score(Z, dense[2]), "together": _together(Z, dense[2]), "noise": dense[3]}
    else:
        tries[DENSITY] = {"labels": np.zeros(len(Z), int), "settings": {}, "silhouette": 0.0, "together": 0.0, "noise": 0.0}

    round_, tree, density = tries[KMEANS], tries[TREE], tries[DENSITY]
    # Merging two groups that touch also raises "together". So when the round groups stand well apart already, DBSCAN must gain much more to be the better one
    gain = 0.02 if max(round_["silhouette"], tree["silhouette"]) > COMPACT else 0.004
    if dense and density["together"] - max(round_["together"], tree["together"]) > gain and adjusted_rand_score(round_["labels"][density["labels"] != -1], density["labels"][density["labels"] != -1]) < 0.9:
        best, why = DENSITY, "The groups have shapes that K-Means cuts through. DBSCAN keeps rows that lie close together in the same group."
    elif max(round_["silhouette"], tree["silhouette"]) < 0.25:
        best, why = None, "No method finds groups that stand apart. The rows form one cloud, so any division is a choice, not a discovery. Try other columns."
    elif tree["silhouette"] > round_["silhouette"] + 0.02:
        best, why = TREE, "The groups differ in size or form, and the tree separates them better than K-Means does."
    else:
        best, why = KMEANS, "The groups are compact and about equally wide, which is what K-Means looks for. It also takes all the rows and is easiest to explain."
    if best and tries[best]["noise"] and best != DENSITY:
        why += " A few rows are so far away that they take a group for themselves. Look at them first with Anomaly Detection."
    elif best and best != DENSITY and dense and density["noise"] > 0.02:
        why += f" DBSCAN marks {density['noise']:.0%} of the rows as outliers. Consider looking at those first."
    table = pd.DataFrame([{"Method": n, "Groups": len(set(t["labels"]) - {-1}) if t["settings"] else 1, "Silhouette": t["silhouette"], "Neighbours together": t["together"], "Outliers": t["noise"],
                           "Settings": ", ".join(f"{k} = {v:g}" for k, v in t["settings"].items()) or "Finds one group only", "Fits": "✅ Best" if n == best else ""} for n, t in tries.items()])
    return {"table": table, "best": best, "why": why, "settings": tries[best]["settings"] if best else {}, "tries": tries, "xy": PCA(2, random_state=42).fit_transform(Z), "rows": len(some)}


def compare_plot(found: dict):
    """The same rows, coloured by each method."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    xy = found["xy"]
    for ax, (name, t) in zip(axes, found["tries"].items()):
        labels = t["labels"]
        groups = [g for g in pd.Series(labels[labels != -1]).value_counts().index]
        for g, color in zip(groups, colours(len(groups))):
            ax.scatter(*xy[labels == g].T, s=10, color=color, alpha=0.6, edgecolors="none")
        if (labels == -1).any():
            ax.scatter(*xy[labels == -1].T, s=18, color=ft.NEGATIVE, marker="x", linewidths=0.9)
        ft.style_axes(ax, name.replace(" Clustering", "").replace(" Density", "") + (" · best fit" if name == found["best"] else ""),
                      f"{len(groups)} group{'s' if len(groups) != 1 else ''}, silhouette {t['silhouette']:.2f}" + (f", {(t['labels'] == -1).sum():,} outlier{'s' if (t['labels'] == -1).sum() != 1 else ''}" if t["noise"] else ""), xlabel="PC1", ylabel="PC2", grid_axis="both")
    fig.tight_layout()
    return fig


def colours(n: int) -> list:
    extra = ["#8c564b", "#9467bd", "#7a9a01", "#e377c2", "#17becf", "#bcbd22", "#444444"]
    base = list(ft.CATEGORICAL) + extra
    return [base[i % len(base)] for i in range(n)]


def distance_plot(df: pd.DataFrame, columns: list, eps: float, need: int):
    """Helps to choose eps: it should lie where the curve bends upwards."""
    X = df[columns].dropna().astype(float)
    far = distances(StandardScaler().fit_transform(X.sample(MOST, random_state=42) if len(X) > MOST else X), need)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(np.linspace(0, 100, len(far)), far, color=ft.TEAL, lw=2)
    ft.reference_line(ax, eps, "y", f"eps = {eps:g}", color=ft.INK)
    ft.style_axes(ax, f"{(far <= eps).mean():.0%} of the rows are in a dense area", "Choose eps where the curve bends upwards: rows after the bend are outliers",
                  xlabel="Share of the rows (%)", ylabel=f"Distance to neighbour number {need}", grid_axis="y")
    fig.tight_layout()
    return fig


def profile_plot(profile, names: dict):
    """What sets each group apart, in standard deviations from the average of all the rows."""
    z = profile.distance.rename(index=lambda g: names.get(g, g))
    fig, ax = plt.subplots(figsize=(max(6.4, 1.0 * z.shape[1] + 3), 0.55 * len(z) + 1.9))
    edge = max(1.0, float(z.abs().to_numpy().max()))
    ax.imshow(z.to_numpy(), cmap=ft.DIVERGING_CMAP, vmin=-edge, vmax=edge, aspect="auto")
    for i, j in np.ndindex(z.shape):
        ax.text(j, i, f"{z.iloc[i, j]:+.1f}", ha="center", va="center", fontsize=9, color="white" if abs(z.iloc[i, j]) > 0.65 * edge else ft.INK)
    columns = [textwrap.shorten(str(c), 24, placeholder="…") if " " in str(c) else str(c)[:24] for c in z.columns]
    flat = z.shape[1] <= 6 and max(map(len, columns)) <= 12           # longer names run into each other
    ax.set_xticks(range(z.shape[1]), columns, rotation=0 if flat else 30, ha="center" if flat else "right")
    ax.set_yticks(range(len(z)), [textwrap.fill(str(n), 26, max_lines=2, placeholder=" …") for n in z.index])
    ft.style_axes(ax, "What sets each group apart", "Standard deviations from the average of all the rows · 0 = like everyone else", grid_axis=None)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Unusual rows
# -----------------------------------------------------------------------------
def _reasons(X: pd.DataFrame, marked: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Per marked row: in words, and the short form used for counting. From the distance to the median, which outliers do not move."""
    middle = X.median()
    spread = (X.quantile(0.75) - X.quantile(0.25)).where(lambda s: s > 0, X.std()).replace(0, np.nan)
    z = ((X - middle) / (spread / 1.349)).fillna(0)
    X, z = X[marked], z[marked]
    long, short = [], []
    for i in range(len(X)):
        v = z.iloc[i]
        far = v[v.abs() >= 3]
        far = far[far.abs().sort_values(ascending=False).index][:3]
        if len(far):
            long.append("; ".join(f"{c} is {'high' if s > 0 else 'low'} ({num(X.iloc[i][c])}, typical {num(middle[c])})" for c, s in far.items()))
            short.append(f"{'High' if far.iloc[0] > 0 else 'Low'} {far.index[0]}")
        else:
            long.append("no single value is extreme, but the combination is rare")
            short.append("A rare combination of values")
    return pd.Series(long, index=X.index), pd.Series(short, index=X.index)


def suggest_eps(df: pd.DataFrame, columns: list, need: int) -> tuple[float, float]:
    """The distance where the curve of distances bends upwards, and the largest one that makes a difference."""
    X = df[columns].dropna().astype(float)
    far = distances(StandardScaler().fit_transform(X.sample(MOST, random_state=42) if len(X) > MOST else X), need - 1)
    part = far[len(far) // 2: max(len(far) // 2 + 2, int(np.ceil(0.995 * len(far))))]       # the very last rows would hide the bend
    rise = (part - part[0]) / max(part[-1] - part[0], 1e-12)
    bend = float(part[int(np.argmax(np.linspace(0, 1, len(part)) - rise))])
    return max(0.05, round(bend, 2)), max(0.1, float(np.ceil(far[-1] * 100) / 100))


def _outside(Z: np.ndarray, eps: float, need: int) -> np.ndarray:
    """Distance to the nearest row in a dense area. Above eps is what DBSCAN calls noise. Uses little memory, also with many rows close together."""
    near = NearestNeighbors(n_neighbors=min(need, len(Z))).fit(Z)
    dense = near.kneighbors(Z)[0][:, -1] <= eps
    if not dense.any():
        raise ValueError("No dense area was found, so every row would be unusual. Raise the distance, or lower the number of neighbours.")
    return NearestNeighbors(n_neighbors=1).fit(Z[dense]).kneighbors(Z)[0][:, 0]


def anomalies(df: pd.DataFrame, columns: list, method: str = FOREST, share: float = 0.05, near: int = 20, eps: float = 0.5, need: int = 5) -> dict:
    """Marks the most unusual rows. Score: higher = more unusual, 0 to 100 as a rank among the rows.
    `share` decides how many, except for DBSCAN, where `eps` and `need` decide which rows lie outside every dense area."""
    X = df[columns].dropna().astype(float)
    if len(X) < 20:
        raise ValueError("Finding unusual rows needs at least 20 rows without missing values.")
    X = X.sample(MOST, random_state=42).sort_index() if len(X) > MOST else X
    Z = StandardScaler().fit_transform(X)
    count = max(1, round(share * len(X)))
    scores = {}
    if method == SPARSE:
        scores[SPARSE] = _outside(Z, eps, need)
    if method in (FOREST, BOTH):
        scores[FOREST] = -IsolationForest(n_estimators=200, random_state=42).fit(Z).score_samples(Z)
    if method in (LOCAL, BOTH):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # many equal rows: they get a normal score
            scores[LOCAL] = -LocalOutlierFactor(n_neighbors=min(near, len(X) - 1)).fit(Z).negative_outlier_factor_
    rank = pd.DataFrame({n: pd.Series(s, index=X.index).rank(method="first") for n, s in scores.items()})
    marked = pd.Series(scores[SPARSE] > eps, index=X.index) if method == SPARSE else (rank > len(X) - count).all(axis=1)
    raw = pd.Series(next(iter(scores.values())), index=X.index) if len(scores) == 1 else rank.min(axis=1)
    score = (100 * raw.rank(method="first") / len(X)).round(1)
    order = score[marked].sort_values(ascending=False).index
    long, short = _reasons(X, marked)
    top = pd.DataFrame({"Score": score[order], "Why": long[order]}).join(df.loc[order])
    return {"method": method, "rows": len(X), "count": int(marked.sum()), "marked": marked, "raw": raw, "limit": float(raw[marked].min()) if marked.any() else None, "Z": Z,
            "top": top, "reasons": short.value_counts().head(6), "labels": np.where(marked, UNUSUAL, NORMAL), "index": X.index}


def second_opinion(df: pd.DataFrame, columns: list, found: dict, near: int = 20) -> tuple | None:
    """(the other method, how many rows both mark, how many this one marks), for the two methods that mark a fixed number of rows."""
    other = {FOREST: LOCAL, LOCAL: FOREST}.get(found["method"])
    if other is None or not found["count"]:
        return None
    marked = anomalies(df, columns, other, found["count"] / found["rows"], near)["marked"]
    return other, int((marked & found["marked"]).sum()), found["count"]


def suits(df: pd.DataFrame, columns: list) -> tuple[str, str]:
    """The method for unusual rows that fits the data, and why."""
    found = compare(df, columns)
    if found["best"] == DENSITY:
        return SPARSE, "The rows lie in dense areas of uneven shape. A row outside all of them is unusual, whatever the shape."
    if found["best"] and found["table"].Silhouette.max() >= 0.5:
        return LOCAL, "The rows form clear groups, so each row should be compared with its own neighbours. A row between two groups is unusual even when every value is normal."
    return FOREST, "The rows form no clear groups, so it works best to look for rows that are easy to separate from all the others."


def score_plot(found: dict):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    raw = found["raw"]
    edges = np.histogram_bin_edges(raw, bins=50)
    ax.hist(raw[~found["marked"]], bins=edges, color=ft.TEAL, alpha=0.8, label=NORMAL)
    ax.hist(raw[found["marked"]], bins=edges, color=ft.NEGATIVE, alpha=0.9, label=UNUSUAL)
    ax.set_yscale("log")
    ax.legend(fontsize=8.5)
    ft.style_axes(ax, f"{found['count']:,} rows are marked as unusual", "A gap before the red bars means that they really stand apart · number of rows on a log scale", xlabel="How unusual (score from the method)", ylabel="Rows", grid_axis="y")
    fig.tight_layout()
    return fig


def anomaly_map(found: dict):
    xy = PCA(2, random_state=42).fit_transform(found["Z"])
    m = found["marked"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(*xy[~m].T, s=12, color=ft.TEAL, alpha=0.4, edgecolors="none", label=NORMAL)
    ax.scatter(*xy[m].T, s=30, color=ft.NEGATIVE, marker="x", label=UNUSUAL)
    ax.legend(fontsize=8.5)
    ft.style_axes(ax, "Where the unusual rows lie", "All the columns pressed onto two axes, so some look normal from this side", xlabel="PC1", ylabel="PC2", grid_axis="both")
    fig.tight_layout()
    return fig
