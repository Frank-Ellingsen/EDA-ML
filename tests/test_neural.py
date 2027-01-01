"""The lessons must calculate right, and the comparison must be fair."""
import numpy as np
import pandas as pd
import pytest

from src import neural as nn


@pytest.mark.parametrize("activation", list(nn.ACTIVATIONS))
def test_back_propagation_gives_the_slopes_of_the_loss(activation):
    d = nn.lemonade(40)
    X, y = np.column_stack([(d.Temperature - 20) / 9, d.Weekend]), d.Profitable.to_numpy()
    net = nn.Net([2, 4, 3, 1], activation, seed=1)
    w, b = net.slopes(X, y)
    for found, real in ((w, net.weights), (b, net.biases)):
        for g, v in zip(found, real):
            for at in np.ndindex(v.shape):
                old, h = v[at], 1e-6
                v[at] = old + h; up = net.loss(X, y)
                v[at] = old - h; down = net.loss(X, y)
                v[at] = old
                assert g[at] == pytest.approx((up - down) / (2 * h), abs=1e-5)


def test_activations_and_parameters():
    f = {k: v[0] for k, v in nn.ACTIVATIONS.items()}
    assert f["Sigmoid"](0) == 0.5 and f["ReLU"](np.array([-2.0, 3.0])).tolist() == [0, 3] and f["Tanh"](0) == 0 and f["Identity"](2.5) == 2.5
    assert nn.parameters([2, 3, 1]) == (9, 4) and nn.parameters([2, 1]) == (2, 1)


def test_training_lowers_the_loss_and_layers_can_bend_the_border():
    d = nn.rings()
    X, y = d[["x", "y"]].to_numpy(), d.Inside.to_numpy()
    line, net = nn.Net([2, 1], seed=2), nn.Net([2, 8, 1], "Tanh", seed=2)
    a, b = nn.train(line, X, y, 600), nn.train(net, X, y, 1500, 1.0)
    right = lambda m: ((m.predict(X) > 0.5) == y).mean()
    assert b[-1] < b[0] and len(b) == 1501 and right(net) > 0.97 and right(line) < 0.7
    straight = nn.Net([2, 8, 1], "Identity", seed=2)
    nn.train(straight, X, y, 600)
    assert right(straight) < 0.7                            # layers without an activation are still a line


def test_one_node_is_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    d = nn.lemonade(300)
    X, y = np.column_stack([(d.Temperature - 20) / 9, d.Weekend]), d.Profitable.to_numpy()
    net = nn.Net([2, 1])
    nn.train(net, X, y, 6000, 1.0)
    known = LogisticRegression(C=1e9, max_iter=5000).fit(X, y)
    assert net.weights[0][:, 0] == pytest.approx(known.coef_[0], rel=0.02) and net.biases[0][0] == pytest.approx(known.intercept_[0], rel=0.03)


def table(n, kind, seed=0):
    r = np.random.default_rng(seed)
    a, b = r.uniform(-2, 2, n), r.uniform(-2, 2, n)
    y = {"line": a + b + r.normal(0, 0.3, n), "nothing": r.normal(size=n)}[kind]
    return pd.DataFrame({"c1": a, "c2": b, "c3": r.choice(["u", "v"], n), "c4": y, "copy": y * 2})


def test_a_simple_model_is_preferred_when_it_is_as_good():
    r = nn.compare(table(300, "line"), "c4", ["c1", "c2", "c3", "copy"], False, (16,))
    assert not r.better and "copy" in r.left_out and r.table["New rows"].max() > 0.9 and "New rows" in r.table
    assert nn.NETWORK in set(r.table.Model) and len(r.curve) > 5 and r.parameters == 4 * 16 + 16 + 17


def test_the_network_wins_when_it_should_and_says_when_nothing_is_learned():
    X = np.random.default_rng(4).uniform(-1, 1, (1500, 6))                       # a wave across six columns: trees cut it in blocks
    d = pd.DataFrame(X, columns=list("abcdef")).assign(z=np.sin(2 * X.sum(axis=1)))
    r = nn.compare(d, "z", list("abcdef"), False, (32,), "Tanh")
    assert r.better and r.verdict.startswith("The network is better")
    d = table(200, "nothing").assign(c4=lambda t: np.where(t.c4 > 0, "yes", "no"))
    r = nn.compare(d, "c4", ["c1", "c2"], True, (64, 64))
    assert not r.better and r.advice
    with pytest.raises(ValueError, match="50 rows"):
        nn.compare(d.head(30), "c4", ["c1"], True)
