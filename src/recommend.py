"""Recommendations: from what people have rated or bought, and from what the items are like. Every method is measured against plain averages."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from src import infer

AVERAGE, NEIGHBOURS, FACTORS = "Averages only", "Similar items", "Hidden tastes (SVD)"
PEOPLE, ITEMS = 20_000, 3_000        # the most active are used when there are more
NEAR = 40                            # similar items that count
CALM = 10                            # an average of few ratings is pulled towards the average of all
TOP = 10


# -----------------------------------------------------------------------------
# Which columns?
# -----------------------------------------------------------------------------
def rating_like(s: pd.Series) -> bool:
    v = s.dropna()
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and 3 <= v.nunique() <= 101 and v.min() >= -10 and v.max() - v.min() <= 100


def _names_someone(s: pd.Series) -> bool:
    """Text, or whole numbers that fill their range the way customer numbers do. Ages, years and marks have too few values."""
    if not pd.api.types.is_numeric_dtype(s):
        return not pd.api.types.is_datetime64_any_dtype(s)
    v = s.dropna()
    return pd.api.types.is_integer_dtype(s) and v.nunique() >= 100 and len(v) >= 3 * v.nunique()


def suggest(df: pd.DataFrame) -> dict | None:
    """{person, item, rating} from the values: two columns that repeat, but hardly ever as the same pair. Which of the two is the person cannot be seen, so the first one is taken."""
    some = df.head(200_000)
    many = {c: some[c].nunique() for c in some.columns}
    able = [c for c in some.columns if 5 <= many[c] <= 0.5 * len(some) and _names_someone(some[c])]
    best = None
    for i, a in enumerate(able):
        for b in able[i + 1:]:
            pairs = len(some[[a, b]].drop_duplicates())
            if pairs < 0.9 * len(some) or pairs <= 1.5 * max(many[a], many[b]):       # the same pair again and again, or two names for one thing
                continue
            rating = [c for c in some.columns if c not in (a, b) and rating_like(some[c]) and not infer.is_identifier(some[c], some)]
            names = sum(not pd.api.types.is_numeric_dtype(some[c]) for c in (a, b))
            rank = (bool(rating), names, min(many[a], many[b]))
            if best is None or rank > best[0]:
                best = (rank, {"person": a, "item": b, "rating": min(rating, key=lambda c: many[c]) if rating else None})
    return best[1] if best else None


def wide_columns(df: pd.DataFrame) -> list:
    """Columns that look like one item each: numbers on the same short scale, with gaps where nobody has answered."""
    able = [c for c in df.columns if rating_like(df[c]) and df[c].isna().mean() > 0]
    return able if len(able) >= 5 and max(df[c].max() for c in able) <= 1.5 * max(1, np.median([df[c].max() for c in able])) else []


def to_long(df: pd.DataFrame, person, items: list) -> pd.DataFrame:
    who = df[person].astype(str) if person is not None else pd.Series([f"Row {i}" for i in df.index], index=df.index)
    return df[items].assign(Person=who.to_numpy()).melt("Person", var_name="Item", value_name="Rating").dropna()


# -----------------------------------------------------------------------------
# From ratings or purchases
# -----------------------------------------------------------------------------
@dataclass
class Table:
    """Who has rated or bought what. `rated` is False when only the fact that something was bought is known."""
    R: sparse.csr_matrix
    people: pd.Index
    items: pd.Index
    rated: bool
    left_out: int


def table(df: pd.DataFrame, person, item, rating=None) -> Table:
    if person == item or rating in (person, item):
        raise ValueError("Choose different columns.")
    d = pd.DataFrame({"p": df[person].astype("string"), "i": df[item].astype("string"), "r": df[rating].astype(float) if rating is not None else 1.0}).dropna()
    rows = len(d)
    for c, most in (("i", ITEMS), ("p", PEOPLE)):
        size = d[c].value_counts()
        if len(size) > most:
            d = d[d[c].isin(size.index[:most])]
    d = d.groupby(["p", "i"], as_index=False).r.agg("mean" if rating is not None else "max")
    p, i = pd.Categorical(d.p), pd.Categorical(d.i)
    if len(p.categories) < 5 or len(i.categories) < 4 or len(d) < 30:
        raise ValueError("Recommendations need at least 5 people, 4 items and 30 ratings or purchases.")
    if rating is not None and d.r.nunique() < 2:
        raise ValueError(f"{rating} has the same value everywhere. Choose another column, or None if a row means that something was bought.")
    R = sparse.csr_matrix((d.r + (1e-9 if rating is not None else 0), (p.codes, i.codes)), shape=(len(p.categories), len(i.categories)))      # a rating of 0 is also a rating
    return Table(R, pd.Index(p.categories), pd.Index(i.categories), rating is not None, rows - len(d))


@dataclass
class Model:
    method: str
    rated: bool
    mean: float
    by_item: np.ndarray           # how much better or worse than average each item is, or how many have bought it
    by_person: np.ndarray
    link: np.ndarray | None       # item x item: what liking one says about the other
    low: float
    high: float
    count: np.ndarray

    def scores(self, known: sparse.csr_matrix, person: np.ndarray) -> np.ndarray:
        """One row per person and one column per item. `known`: what each has rated above or below expectation, or bought."""
        if not self.rated:
            return known @ self.link if self.link is not None else np.tile(self.by_item, (known.shape[0], 1))
        out = self.mean + person[:, None] + self.by_item[None, :]
        if self.link is not None:
            more = known @ self.link
            if self.method == NEIGHBOURS:
                more = more / (abs(known.sign()) @ abs(self.link) + 0.1)
            out = out + more
        return np.clip(out, self.low, self.high)


def _averages(R: sparse.csr_matrix) -> tuple:
    mean, coo = float(R.data.mean()), R.tocoo()
    item = np.bincount(coo.col, coo.data - mean, R.shape[1]) / (np.bincount(coo.col, minlength=R.shape[1]) + CALM)
    person = np.bincount(coo.row, coo.data - mean - item[coo.col], R.shape[0]) / (np.bincount(coo.row, minlength=R.shape[0]) + CALM / 2)
    return mean, item, person


def surprise(R: sparse.csr_matrix, model: Model, person: np.ndarray) -> sparse.csr_matrix:
    """Each rating, minus what the averages expect. A 4 from someone who always gives 5 is not praise."""
    if not model.rated:
        return R
    coo = R.tocoo()
    return sparse.csr_matrix((coo.data - model.mean - person[coo.row] - model.by_item[coo.col], (coo.row, coo.col)), shape=R.shape)


def fit(R: sparse.csr_matrix, rated: bool, method: str, factors: int = 12) -> Model:
    count = np.asarray((R != 0).sum(0)).ravel()
    mean, item, person = _averages(R) if rated else (0.0, count / R.shape[0], np.zeros(R.shape[0]))
    m = Model(method, rated, mean, item, person, None, float(R.data.min()), float(R.data.max()), count)
    if method == AVERAGE:
        return m
    D = surprise(R, m, person)
    if method == NEIGHBOURS:
        N = normalize(D.tocsc(), axis=0)
        both = ((R != 0).astype(float).T @ (R != 0).astype(float)).toarray()
        link = (N.T @ N).toarray() * both / (both + CALM)            # likeness from few common people counts less
        np.fill_diagonal(link, 0)
        if link.shape[0] > NEAR:
            cut = -np.partition(-link, NEAR, axis=0)[NEAR]
            link = np.where(link > cut, link, 0)
        m.link = np.maximum(link, 0)
    else:
        V = TruncatedSVD(max(1, min(factors, min(D.shape) - 1)), random_state=42).fit(D).components_
        m.link = V.T @ V
    return m


def compare(t: Table, times: int = 4) -> pd.DataFrame:
    """Hides some of what is known, predicts it, and compares the methods on the same hidden part.
    Ratings: typical error (lower is better). Purchases: how often the hidden item is among the ten suggested (higher is better)."""
    rng, runs = np.random.default_rng(42), {n: [] for n in (AVERAGE, NEIGHBOURS, FACTORS)}
    coo = t.R.tocoo()
    for _ in range(times):
        if t.rated:
            hide = rng.random(coo.nnz) < 0.2
        else:                                                   # one purchase from each person who has at least two
            order = rng.permutation(coo.nnz)
            first = pd.Series(order).groupby(coo.row[order]).first()
            hide = np.zeros(coo.nnz, bool)
            hide[first[np.asarray((t.R != 0).sum(1)).ravel()[first.index] >= 2]] = True
        if hide.sum() < 5 or (~hide).sum() < 10:
            raise ValueError("Too few people have rated or bought more than one item to test the methods.")
        train = sparse.csr_matrix((coo.data[~hide], (coo.row[~hide], coo.col[~hide])), shape=t.R.shape)
        who, what, real = coo.row[hide], coo.col[hide], coo.data[hide]
        people = np.unique(who)[:4000]
        use = np.isin(who, people)
        who, what, real = np.searchsorted(people, who[use]), what[use], real[use]
        for name in runs:
            m = fit(train, t.rated, name)
            s = np.asarray(m.scores(surprise(train, m, m.by_person)[people], m.by_person[people]))
            if t.rated:
                runs[name].append(float(np.sqrt(np.mean((s[who, what] - real) ** 2))))
            else:
                s = np.where((train[people] != 0).toarray(), -np.inf, s + 1e-9 * m.by_item)
                runs[name].append(float(((s > s[who, what][:, None]).sum(1) < min(TOP, max(1, t.R.shape[1] // 4))).mean()))
    base, sign = np.array(runs[AVERAGE]), -1 if t.rated else 1
    rows = []
    for name, v in runs.items():
        gain = sign * (np.array(v) - base)
        chance = 2 * gain.std(ddof=1) / np.sqrt(times) if name != AVERAGE else 0.0
        verdict = "The yardstick" if name == AVERAGE else "Better" if gain.mean() > max(chance, 0.01 * abs(base.mean())) else "Worse" if gain.mean() < -max(chance, 0.01 * abs(base.mean())) else "About the same"
        rows.append({"Method": name, "Measure": float(np.mean(v)), "Gain": float(gain.mean()), "Chance": float(chance), "Result": verdict})
    return pd.DataFrame(rows)


def best(tested: pd.DataFrame) -> str:
    good = tested[tested.Result == "Better"]
    return AVERAGE if good.empty else good.loc[good.Gain.idxmax(), "Method"]


def recommend(t: Table, m: Model, near: Model, person: str | None = None, likes: list = (), most: int = TOP) -> pd.DataFrame:
    """[Item, Expected or Match, Rated by / Bought by, Why] for someone in the table, or for a new person who likes `likes`. `near` explains the choice."""
    if person is not None:
        u = t.people.get_loc(str(person))
        row, level = t.R[u], m.by_person[[u]]
        known = surprise(t.R, m, m.by_person)[u]
    else:
        at = t.items.get_indexer([str(x) for x in likes])
        if not len(at) or (at < 0).any():
            raise ValueError("Choose at least one item.")
        lift = max(0.5 * (m.high - m.mean), 1e-6) if t.rated else 1.0
        known = sparse.csr_matrix((np.full(len(at), lift), (np.zeros(len(at), int), at)), shape=(1, len(t.items)))
        row, level = known, np.zeros(1)
    s = np.asarray(m.scores(known, level)).ravel()
    s = np.where((row != 0).toarray().ravel(), -np.inf, s)
    order = [i for i in np.lexsort((-m.count, -s)) if np.isfinite(s[i])][:most]
    liked = known.toarray().ravel()
    rows = []
    for i in order:
        pull = np.maximum(liked, 0) * near.link[:, i]
        why = [str(t.items[j]) for j in np.argsort(-pull)[:2] if pull[j] > 0]
        rows.append({"Item": t.items[i], "Expected rating" if t.rated else "Match": float(s[i]), "Rated by" if t.rated else "Bought by": int(m.count[i]),
                     "Why": f"People who {'liked' if t.rated else 'bought'} {' and '.join(why)} also {'liked' if t.rated else 'bought'} this" if why and m.method != AVERAGE else "Popular with everyone"})
    return pd.DataFrame(rows, columns=["Item", "Expected rating" if t.rated else "Match", "Rated by" if t.rated else "Bought by", "Why"])


def alike(t: Table, near: Model, item: str, most: int = TOP) -> pd.DataFrame:
    """Items liked or bought by the same people. Empty when too few people have both."""
    i = t.items.get_loc(str(item))
    both = np.asarray(((t.R != 0).astype(int).T @ (t.R[:, [i]] != 0).astype(int)).todense()).ravel()
    s = near.link[:, i]
    order = [j for j in np.argsort(-s)[:most] if s[j] > 0]
    return pd.DataFrame({"Item": t.items[order], "Likeness": s[order].astype(float), "People with both": both[order].astype(int)})


# -----------------------------------------------------------------------------
# From what the items are like
# -----------------------------------------------------------------------------
SPLIT = re.compile(r"\s*[,;|/]\s*")


def traits(df: pd.DataFrame, name) -> list:
    """Columns that can describe the items: not the name, and not a number that only counts the rows."""
    return [c for c in df.columns if c != name and df[c].nunique() > 1 and not (pd.api.types.is_numeric_dtype(df[c]) and infer.is_identifier(df[c], df)) and not pd.api.types.is_datetime64_any_dtype(df[c])]


def name_column(df: pd.DataFrame):
    """The column that names each row: text that is different on nearly every row, and short."""
    able = [c for c in df.columns if infer.is_text(df[c]) and df[c].nunique() > 0.6 * df[c].notna().sum()]
    return min(able, key=lambda c: (df[c].astype(str).str.len().mean() > 80, list(df.columns).index(c)), default=None)


def describe(df: pd.DataFrame, name, columns: list) -> tuple[sparse.csr_matrix, list, pd.Index, pd.Index]:
    """One row per item and one column per trait. Each column of the file counts equally, whether it is a number, a category, a list of categories or sentences."""
    d = df.dropna(subset=[name]).drop_duplicates(name)
    if len(d) < 5:
        raise ValueError("The items need at least 5 different names.")
    parts, words, sentences = [], [], set(infer.text_columns(d))
    for c in columns:
        v = d[c]
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            x = v.astype(float)
            z = ((x - x.mean()) / x.std() if x.std() > 0 else x * 0).fillna(0).clip(-3, 3) / 2
            parts.append(sparse.csr_matrix(z.to_numpy()[:, None]))
            words.append((c, None))
            continue
        text = v.astype("string").fillna("").astype(str)
        try:
            pieces = pd.Series([w for s in text for w in SPLIT.split(s.strip()) if w])
            listed = text.str.contains(SPLIT).mean() > 0.2 and pieces.nunique() < 0.5 * len(pieces)       # the pieces of a list come again, those of a sentence do not
            if c in sentences and not listed:
                make = TfidfVectorizer(stop_words="english", min_df=2 if len(d) > 30 else 1, max_features=5000, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
            else:
                make = CountVectorizer(tokenizer=(lambda s: [w for w in SPLIT.split(s.strip()) if w]) if listed else (lambda s: [s.strip()] if s.strip() else []), token_pattern=None, lowercase=False, binary=True, max_features=2000)
            parts.append(normalize(make.fit_transform(text)))
        except ValueError:                                    # nothing but empty or very common words
            continue
        words += [(c, w) for w in make.get_feature_names_out()]
    if not parts:
        raise ValueError("Choose at least one column that describes the items.")
    return sparse.hstack(parts).tocsr(), words, pd.Index(d[name].astype(str)), d.index


def similar(X: sparse.csr_matrix, words: list, names: pd.Index, chosen: list, most: int = TOP) -> pd.DataFrame:
    """[Item, Likeness, In common] for the items most like the chosen ones."""
    at = names.get_indexer([str(c) for c in chosen])
    if not len(at) or (at < 0).any():
        raise ValueError("Choose at least one item.")
    want = np.asarray(X[at].mean(0)).ravel()
    size = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) * np.sqrt(want @ want)
    s = np.divide(X @ want, size, out=np.zeros(len(names)), where=size > 0)
    s[at] = -np.inf
    rows = []
    for i in np.argsort(-s, kind="stable")[:most]:
        if s[i] <= 0:
            break
        shared = np.asarray(X[i].multiply(want[None, :]).todense()).ravel()
        why = []
        for j in np.argsort(-shared)[:4]:
            if shared[j] > 0.05 * max(shared.sum(), 1e-12):
                c, w = words[j]
                why.append(f"{c}: {w}" if w is not None else f"{'high' if want[j] > 0 else 'low'} {c}")
        rows.append({"Item": names[i], "Likeness": float(s[i]), "In common": "; ".join(why)})
    return pd.DataFrame(rows, columns=["Item", "Likeness", "In common"])


# -----------------------------------------------------------------------------
# In words
# -----------------------------------------------------------------------------
def summary(t: Table, tested: pd.DataFrame) -> str:
    rows, use = tested.set_index("Method"), best(tested)
    score = (lambda n: f"a typical error of {rows.Measure[n]:.2f}") if t.rated else (lambda n: f"a hit rate of {rows.Measure[n]:.0%}")
    if use == AVERAGE:
        return f"No method beats plain averages ({score(AVERAGE)}), so everyone gets the most liked items. More {'ratings' if t.rated else 'purchases'} per person are needed to see personal taste."
    return f"{use} works best, with {score(use)}. Plain averages give {score(AVERAGE).split(' of ')[1]}."


def facts(t: Table, tested: pd.DataFrame, person, got: pd.DataFrame) -> str:
    """For the language model: results only."""
    kind = "ratings" if t.rated else "purchases"
    lines = [f"Result: recommendations from {t.R.nnz:,} {kind} by {len(t.people):,} people of {len(t.items):,} items.", f"Verdict: {summary(t, tested)}",
             f"Known: {t.R.nnz / np.prod(t.R.shape):.1%} of all combinations.", f"Suggested for {person or 'a new person'}, best first:"]
    lines += [f"- {r.Item}. {r.Why}." for r in got.head(5).itertuples()]
    lines.append("Advice: " + ("Collect more of them before using this for personal suggestions." if best(tested) == AVERAGE else "Show the suggestions to a few people and count how many they use. New items and new people have no history, so give them popular or similar items first."))
    return "\n".join(lines)


def for_everyone(t: Table, m: Model, most: int = TOP) -> pd.DataFrame:
    """The best items for each person, in one table."""
    out = []
    for start in range(0, len(t.people), 1000):
        part = slice(start, start + 1000)
        s = np.asarray(m.scores(surprise(t.R, m, m.by_person)[part], m.by_person[part]))
        s = np.where((t.R[part] != 0).toarray(), -np.inf, s)
        best_ones = np.argsort(-s, axis=1, kind="stable")[:, :most]
        who, place = np.repeat(np.arange(len(s)), best_ones.shape[1]), np.tile(np.arange(1, best_ones.shape[1] + 1), len(s))
        score = s[who, best_ones.ravel()]
        out.append(pd.DataFrame({"Person": t.people[start + who], "Place": place, "Item": t.items[best_ones.ravel()], "Expected rating" if t.rated else "Match": score.round(3)})[np.isfinite(score)])
    return pd.concat(out, ignore_index=True)
