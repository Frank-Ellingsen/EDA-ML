"""
Neural networks. A small network written out step by step for the lessons, so that every number can be seen, and scikit-learn's network
on the user's own data, always compared with simpler models on the same rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import readiness
from src.model_pipeline import build_preprocessor, build_schema, coerce_frame

ROWS, FOLDS = 5000, 5
# name -> (the function, its slope, scikit-learn's name, what it does)
ACTIVATIONS = {
    "Sigmoid": (lambda z: 1 / (1 + np.exp(-np.clip(z, -60, 60))), lambda z: (s := 1 / (1 + np.exp(-np.clip(z, -60, 60)))) * (1 - s), "logistic", "Turns any number into something between 0 and 1. Good for the last node when the answer is yes or no. Flat at both ends, so learning is slow there."),
    "ReLU": (lambda z: np.maximum(0.0, z), lambda z: (z > 0).astype(float), "relu", "Zero below zero, and unchanged above. Simple, quick and the usual choice inside the network. A node can get stuck at zero."),
    "Tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2, "tanh", "As the sigmoid, but between -1 and 1, so the values are centred around zero. Often learns quicker than the sigmoid."),
    "Identity": (lambda z: np.asarray(z, float), lambda z: np.ones_like(np.asarray(z, float)), "identity", "Does nothing. However many layers you add, the network can then only draw straight lines. Used in the last node when the answer is a number."),
}


def lemonade(n: int = 120, seed: int = 3) -> pd.DataFrame:
    """Made-up days at a lemonade stand: warm days pay, and weekends pay at lower temperatures."""
    r = np.random.default_rng(seed)
    warm, weekend = r.uniform(5, 35, n).round(0), (r.random(n) < 2 / 7).astype(int)
    chance = 1 / (1 + np.exp(-(0.45 * (warm - 21) + 3.0 * weekend)))
    return pd.DataFrame({"Temperature": warm, "Weekend": weekend, "Profitable": (r.random(n) < chance).astype(int)})


def rings(n: int = 200, seed: int = 1) -> pd.DataFrame:
    """Made-up points where one kind lies inside the other, so that no straight line can part them."""
    r = np.random.default_rng(seed)
    inside = np.arange(n) % 2
    far, turn = np.where(inside, r.uniform(0, 1.0, n), r.uniform(1.4, 2.4, n)), r.uniform(0, 2 * np.pi, n)
    return pd.DataFrame({"x": far * np.cos(turn), "y": far * np.sin(turn), "Inside": inside})


def parameters(sizes: list) -> tuple[int, int]:
    """(weights, biases): one weight per line between two nodes, and one bias per node after the input."""
    return sum(a * b for a, b in zip(sizes, sizes[1:])), sum(sizes[1:])


class Net:
    """A network for yes or no. `sizes` is the number of nodes per layer, such as [2, 3, 1]."""

    def __init__(self, sizes: list, activation: str = "ReLU", seed: int = 0):
        r = np.random.default_rng(seed)
        self.sizes, self.activation = list(sizes), activation
        self.weights = [r.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X) -> tuple[list, list]:
        """(the weighted sums, the values) of each layer."""
        sums, values = [], [np.atleast_2d(np.asarray(X, float))]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = values[-1] @ w + b
            f = ACTIVATIONS["Sigmoid" if i == len(self.weights) - 1 else self.activation][0]
            sums.append(z)
            values.append(f(z))
        return sums, values

    def predict(self, X) -> np.ndarray:
        return self.forward(X)[1][-1][:, 0]

    def loss(self, X, y) -> float:
        p = np.clip(self.predict(X), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def slopes(self, X, y) -> tuple[list, list]:
        """How the loss changes with each weight and bias, found backwards from the answer (back propagation)."""
        sums, values = self.forward(X)
        error = (values[-1] - np.asarray(y, float)[:, None]) / len(y)               # for log loss and a sigmoid at the end
        w_out, b_out = [], []
        for i in range(len(self.weights) - 1, -1, -1):
            w_out.insert(0, values[i].T @ error)
            b_out.insert(0, error.sum(axis=0))
            if i:
                error = (error @ self.weights[i].T) * ACTIVATIONS[self.activation][1](sums[i - 1])
        return w_out, b_out

    def step(self, X, y, rate: float = 0.5) -> None:
        """One round of learning: every weight moves a little in the direction that lowers the loss."""
        w, b = self.slopes(X, y)
        self.weights = [a - rate * d for a, d in zip(self.weights, w)]
        self.biases = [a - rate * d for a, d in zip(self.biases, b)]


def train(net: Net, X, y, rounds: int, rate: float = 0.5) -> list:
    """The loss before the first round and after each of them."""
    out = [net.loss(X, y)]
    for _ in range(rounds):
        net.step(X, y, rate)
        out.append(net.loss(X, y))
    return out


# ---- On the user's own data ---------------------------------------------------
@dataclass
class Comparison:
    table: pd.DataFrame              # Model, Training, New rows, Spread, Parameters
    verdict: str
    advice: list
    better: bool                     # the network is clearly better than the best of the others
    measure: str
    left_out: list
    rows: int
    curve: list = field(default_factory=list)      # the loss per round
    parameters: int = 0


NETWORK, SIMPLE_C, SIMPLE_R, FOREST, GUESS = "Neural network", "Logistic regression", "Linear regression (ridge)", "Random forest", "Always the same answer"


def compare(df: pd.DataFrame, target, features: list, classification: bool, hidden: tuple = (32, 16), activation: str = "ReLU", alpha: float = 0.001, seed: int = 42) -> Comparison:
    """The network against simpler models, on the same folds. What gives the answer away is left out."""
    d = df[df[target].notna()]
    d = (d.sample(ROWS, random_state=seed) if len(d) > ROWS else d).reset_index(drop=True)
    if classification:
        size = d[target].value_counts()
        d = d[d[target].isin(size.index[size >= FOLDS * 2])].reset_index(drop=True)
        if d[target].nunique() < 2:
            raise ValueError(f"{target} has too few rows of each category.")
    if len(d) < 50:
        raise ValueError("At least 50 rows are needed, and a network usually needs many more.")
    out = readiness.leave_out(readiness.check(d, target, features, classification), features)
    used = [c for c in features if c not in out]
    if not used:
        raise ValueError("No columns are left to learn from.")
    schema = build_schema(d[used])
    X, y = coerce_frame(d[used], schema), pd.factorize(d[target])[0] if classification else d[target].astype(float).to_numpy()
    mlp = dict(hidden_layer_sizes=tuple(hidden), activation=ACTIVATIONS[activation][2], alpha=alpha, random_state=seed, max_iter=400, early_stopping=len(d) >= 500, n_iter_no_change=15)
    if classification:
        models = {GUESS: DummyClassifier(), SIMPLE_C: LogisticRegression(max_iter=1000), FOREST: RandomForestClassifier(150, min_samples_leaf=2, random_state=seed, n_jobs=2), NETWORK: MLPClassifier(**mlp)}
        folds, score, measure = StratifiedKFold(FOLDS, shuffle=True, random_state=seed), balanced_accuracy_score, "Balanced accuracy"
    else:
        models = {GUESS: DummyRegressor(), SIMPLE_R: Ridge(), FOREST: RandomForestRegressor(150, min_samples_leaf=2, random_state=seed, n_jobs=2), NETWORK: TransformedTargetRegressor(MLPRegressor(**mlp), transformer=StandardScaler())}
        folds, score, measure = KFold(FOLDS, shuffle=True, random_state=seed), r2_score, "R²"
    seen, new, curve, count = {m: [] for m in models}, {m: [] for m in models}, [], 0
    import warnings
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for a, b in folds.split(X, y):
            for m, model in models.items():
                fit = make_pipeline(build_preprocessor(schema), clone(model)).fit(X.iloc[a], y[a])
                seen[m].append(score(y[a], fit.predict(X.iloc[a])))
                new[m].append(score(y[b], fit.predict(X.iloc[b])))
                if m == NETWORK:
                    net = fit[-1] if classification else fit[-1].regressor_
                    curve, count = list(net.loss_curve_), sum(w.size for w in net.coefs_) + sum(b_.size for b_ in net.intercepts_)
    t = pd.DataFrame({"Model": list(models), "Training": [np.mean(v) for v in seen.values()], "New rows": [np.mean(v) for v in new.values()], "Spread": [np.std(v, ddof=1) for v in new.values()]}).sort_values("New rows", ascending=False, ignore_index=True)
    rest = t[t.Model != NETWORK].iloc[0]
    gap = np.array(new[NETWORK]) - np.array(new[rest.Model])
    error = np.sqrt(gap.var(ddof=1) * (1 / FOLDS + 1 / (FOLDS - 1)))                  # the folds share rows, so the plain error is too small
    better, worse = gap.mean() > 2.13 * error and gap.mean() > 0.005, gap.mean() < -2.13 * error and gap.mean() < -0.005
    net = t[t.Model == NETWORK].iloc[0]
    of = lambda v: f"{v:.0%}" if classification else f"{v:.2f}"
    against = f"{of(net['New rows'])} against {of(rest['New rows'])} on rows it had not seen"
    verdict = (f"The network is better than {rest.Model.lower()}: {against}." if better else f"The network is not worth it here. {rest.Model} is better: {of(rest['New rows'])} against {of(net['New rows'])} on rows it had not seen." if worse
               else f"The network and {rest.Model.lower()} are about equal: {against}. Choose the simpler one, since it is easier to explain.")
    advice = []
    if net["New rows"] <= t.set_index("Model")["New rows"][GUESS] + 0.02:
        advice.append("No better than always giving the same answer. The columns say little about the target, or the network needs other settings.")
    if net.Training - net["New rows"] > 0.1:
        advice.append(f"It has learned the training rows by heart ({of(net.Training)} there, {of(net['New rows'])} on new rows). Use fewer nodes, a higher penalty or more rows.")
    if count > len(d):
        advice.append(f"It has {count:,} weights and biases to set from {len(d):,} rows. Fewer nodes are safer.")
    if len(d) < 1000:
        advice.append("Networks seldom win on tables with fewer than some thousand rows.")
    return Comparison(t, verdict, advice, bool(better), measure, out, len(d), curve, count)
