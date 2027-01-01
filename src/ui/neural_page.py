"""Neural networks: five short lessons where every number can be seen, and a fair test on the open file."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from src import neural as nn
from src import viz_style as ft
from src.glossary import tip
from src.model_pipeline import suggest_features
from src.ui.cache import cache_data

LESSONS = ["1 · One node", "2 · Layers", "3 · Activation functions", "4 · How it learns", "5 · Deep learning in brief"]
TRY = "Try it on your file"
ROUNDS = [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800]
SIDES = LinearSegmentedColormap.from_list("sides", ["#d9dde0", "white", ft.TEAL])
DEEP = pd.DataFrame([
    ("Feed-forward (this page)", "Tables with rows and columns", "Every node gets all the values from the layer before", "Often no better than a forest of trees on tables"),
    ("Convolutional (CNN)", "Pictures, scans, sound", "Small filters slide over the picture and find edges, then shapes, then things", "Needs many labelled pictures, or a network that is already trained"),
    ("Recurrent (RNN, LSTM)", "Text and time series, in order", "Carries a memory from one step to the next", "Slow on long series, and now mostly replaced by transformers"),
    ("Transformer", "Language, and more and more else", "Attention: each word looks at all the others and weighs which matter", "Very large. Used ready-trained, seldom from the beginning"),
    ("Autoencoder", "Finding what is unusual, and making data smaller", "Squeezes the row through a narrow layer and tries to build it up again", "What it cannot build up again is unusual, but not always wrong"),
], columns=["Kind", "Good for", "The idea", "Worth knowing"])


def _draw(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


# ---- The lessons -------------------------------------------------------------------
def _node() -> None:
    st.markdown(r"""A **node** does two small things. It weighs what comes in and adds a **bias**: $z = w_1x_1 + w_2x_2 + b$. Then it sends $z$ through an **activation function**, here the sigmoid, which gives a number between 0 and 1.

The example is a made-up lemonade stand. Will the day pay? It depends on the temperature and on whether it is a weekend. Move the weights, and try to get as many days right as you can.""")
    d = nn.lemonade()
    a, b, c = st.columns(3)
    w1 = a.slider("Weight of temperature", -1.0, 1.0, 0.1, 0.05, key="nn_w1", help=tip("nn_w1"))
    w2 = b.slider("Weight of weekend", -5.0, 5.0, 0.0, 0.5, key="nn_w2", help=tip("nn_w2"))
    bias = c.slider("Bias", -20.0, 20.0, 0.0, 0.5, key="nn_bias", help=tip("nn_bias"))
    f = nn.ACTIVATIONS["Sigmoid"][0]
    z = w1 * d.Temperature + w2 * d.Weekend + bias
    right = ((f(z) >= 0.5) == (d.Profitable == 1)).mean()
    usual = max(d.Profitable.mean(), 1 - d.Profitable.mean())
    grid = np.linspace(4, 36, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, weekend, title in zip(axes, (0, 1), ("Weekdays", "Weekends")):
        t = d[d.Weekend == weekend]
        ax.plot(grid, f(w1 * grid + w2 * weekend + bias), color=ft.TEAL, lw=2.5)
        ax.axhline(0.5, color=ft.REFERENCE, ls="--", lw=1)
        ax.plot(t.Temperature, t.Profitable, "o", color=ft.INK, alpha=0.35, ms=6, mec="white")
        ax.set_ylim(-0.08, 1.08)
        ft.style_axes(ax, title, "Dots: what happened · line: what the node says", xlabel="Temperature", ylabel="Chance that the day pays" if not weekend else "", grid_axis=None)
    fig.tight_layout()
    _draw(fig)
    x, y = st.columns(2)
    x.metric("Days it gets right", f"{right:.0%}", f"{right - usual:+.0%} against always the same answer", help=tip("nn_right"))
    day, end = y.slider("Look at one day: temperature", 5, 35, 20, key="nn_day", help=tip("nn_day")), y.checkbox("It is a weekend", key="nn_end", help=tip("nn_end"))
    one = w1 * day + w2 * end + bias
    y.markdown(f"z = {w1:g} × {day} + {w2:g} × {int(end)} + ({bias:g}) = **{one:.2f}**, and the sigmoid makes it **{f(one):.0%}**.")
    with st.expander("Show a good answer"):
        st.markdown("Temperature 0.45, weekend 3 and bias -9.5. In words: warm days pay, and a weekend counts as much as about 7 degrees. A single node with a sigmoid is the same as **logistic regression**.")


def _layers() -> None:
    st.markdown("""Nodes side by side are a **layer**. The values from one layer are what the next one gets. The layers between what goes in and what comes out are **hidden**: nobody tells them what to look for. With more than one or two hidden layers, people call it **deep learning**.

Each line in the drawing is a **weight**, and each node after the first layer has a bias. These are the numbers the network has to learn.""")
    a, b, c, d = st.columns(4)
    into = a.slider("Columns in", 1, 30, 4, key="nn_in", help=tip("nn_in"))
    layers = b.slider("Hidden layers", 0, 5, 2, key="nn_layers", help=tip("nn_layers"))
    nodes = c.slider("Nodes in each", 1, 64, 6, key="nn_nodes", help=tip("nn_nodes"))
    out = d.slider("Answers out", 1, 10, 1, key="nn_out", help=tip("nn_out"))
    sizes = [into, *[nodes] * layers, out]
    weights, biases = nn.parameters(sizes)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    shown = [min(n, 8) for n in sizes]
    low = -(max(shown) - 1) / 2 - 0.7
    place = [[(i, (n - 1) / 2 - j) for j in range(n)] for i, n in enumerate(shown)]
    for one, two in zip(place, place[1:]):
        for p in one:
            for q in two:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#c3c9ce", lw=0.7, zorder=1)
    for i, layer in enumerate(place):
        ax.scatter(*zip(*layer), s=170, color=ft.NAVY if i == 0 else ft.TEAL if i < len(place) - 1 else ft.NEGATIVE, zorder=2, edgecolor="white", lw=1.5)
        ax.text(i, low, ("In" if i == 0 else "Out" if i == len(place) - 1 else f"Hidden {i}") + f"\n{sizes[i]}" + (" (8 drawn)" if sizes[i] > 8 else ""), ha="center", va="top", fontsize=9.5, color=ft.INK)
    ax.set(ylim=(low - 1.3, -low), xlim=(-0.4, len(sizes) - 0.6), xticks=[], yticks=[])
    ft.style_axes(ax, f"{weights + biases:,} numbers to learn", f"{weights:,} weights and {biases:,} biases", grid_axis=None)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    _draw(fig)
    st.markdown("Weights: " + " + ".join(f"{m} × {n}" for m, n in zip(sizes, sizes[1:])) + f" = **{weights:,}**. Biases: " + " + ".join(map(str, sizes[1:])) + f" = **{biases:,}**.")
    st.caption("More nodes can follow more complicated patterns, but also learn the noise by heart. With fewer rows than numbers to learn, be careful.")


@cache_data(show_spinner="Training four small networks …", max_entries=8)
def _shapes(nodes: int) -> dict:
    d = nn.rings()
    X, y = d[["x", "y"]].to_numpy(), d.Inside.to_numpy()
    side = np.linspace(-2.6, 2.6, 90)
    grid = np.array([(u, v) for v in side for u in side])
    out = {}
    for name in nn.ACTIVATIONS:
        net = nn.Net([2, nodes, 1], name, seed=1)
        nn.train(net, X, y, 1500, 0.5)
        out[name] = (net.predict(grid).reshape(90, 90), float(((net.predict(X) >= 0.5) == y).mean()))
    return out


def _activations() -> None:
    st.markdown("""Without an activation function, layers on top of each other collapse into one straight line. The function gives the **bend**. Here the same network learns to tell the inner points from the outer ones, once with each function. No straight line can do that.""")
    nodes = st.slider("Nodes in the hidden layer", 1, 12, 6, key="nn_bend", help=tip("nn_bend"))
    found, d = _shapes(nodes), nn.rings()
    z = np.linspace(-4, 4, 200)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), height_ratios=[1, 1.7])
    for i, (name, (image, right)) in enumerate(found.items()):
        top, low = axes[0, i], axes[1, i]
        top.axhline(0, color="#d5d9dc", lw=0.8)
        top.axvline(0, color="#d5d9dc", lw=0.8)
        top.plot(z, nn.ACTIVATIONS[name][0](z), color=ft.TEAL, lw=2.2)
        top.set_title(name, loc="left", fontweight="bold", color=ft.INK, fontsize=11)
        low.imshow(image, extent=(-2.6, 2.6, -2.6, 2.6), origin="lower", cmap=SIDES, vmin=0, vmax=1, alpha=0.55)
        for inside, color in ((0, "#6b747b"), (1, ft.TEAL)):
            p = d[d.Inside == inside]
            low.plot(p.x, p.y, "o", color=color, ms=3.5, mec="white", mew=0.4)
        low.set_title(f"{right:.0%} right", loc="left", fontsize=10, color=ft.INK)
        low.set(xticks=[], yticks=[])
        for ax in (top, low):
            ax.tick_params(labelsize=8, length=0)
            for side in ax.spines.values():
                side.set_visible(False)
    fig.tight_layout()
    _draw(fig)
    st.caption("Above: the function. Below: what the network believes, green for inside and grey for outside. The points are made up.")
    st.markdown("\n".join(f"- **{n}:** {v[3]}" for n, v in nn.ACTIVATIONS.items()))
    st.markdown("**Softmax** is used in the last layer when there are several answers to choose from. It turns the numbers into shares that add up to 100%.")


@cache_data(show_spinner="Training …", max_entries=24)
def _trained(rate: float) -> tuple:
    d = nn.lemonade()
    X, y = np.column_stack([(d.Temperature - d.Temperature.mean()) / d.Temperature.std(), d.Weekend]), d.Profitable.to_numpy()
    net, losses, seen = nn.Net([2, 3, 1], "Tanh", seed=4), [], {}
    grid = np.linspace(5, 35, 120)
    for i in range(ROUNDS[-1] + 1):
        losses.append(net.loss(X, y))
        if i in ROUNDS:
            lines = [net.predict(np.column_stack([(grid - d.Temperature.mean()) / d.Temperature.std(), np.full(120, w)])) for w in (0, 1)]
            seen[i] = (lines, float(((net.predict(X) >= 0.5) == y).mean()))
        net.step(X, y, rate)
    return losses, seen, grid


def _learning() -> None:
    st.markdown("""The network starts with random weights, so the first answers are guesses. Then it repeats four steps, and one time through all the rows is called an **epoch**:

1. **Forward:** send the rows through and get an answer for each.
2. **Loss:** measure how wrong the answers are, as one number.
3. **Backward:** find out how much each weight is to blame (**back propagation**).
4. **Step:** move each weight a little in the direction that lowers the loss (**gradient descent**). The **learning rate** says how far.""")
    a, b = st.columns(2)
    after = a.select_slider("Rounds of learning", ROUNDS, 0, key="nn_rounds", help=tip("nn_rounds"))
    rate = b.select_slider("Learning rate", [0.01, 0.1, 0.5, 2.0, 30.0], 0.5, key="nn_rate", help=tip("nn_rate"))
    losses, seen, grid = _trained(rate)
    (week, end), right = seen[after]
    d = nn.lemonade()
    fig, (left, side) = plt.subplots(1, 2, figsize=(10.5, 4))
    for line, color, name, w in ((week, ft.NAVY, "Weekday", 0), (end, ft.TEAL, "Weekend", 1)):
        left.plot(grid, line, color=color, lw=2.3, label=name)
        t = d[d.Weekend == w]
        left.plot(t.Temperature, t.Profitable + (0.03 if w else -0.03), "o", color=color, alpha=0.4, ms=5, mec="white")
    left.set_ylim(-0.1, 1.1)
    left.legend(frameon=False, loc="center right", fontsize=9)
    ft.style_axes(left, f"After {after} rounds: {right:.0%} right", "Dots: what happened · lines: what the network says", xlabel="Temperature", ylabel="Chance that the day pays", grid_axis=None)
    side.plot(range(len(losses)), losses, color="#8a9299", lw=1.8)
    side.plot([after], [losses[after]], "o", color=ft.NEGATIVE, ms=9, mec="white")
    side.set_ylim(0, max(1.0, float(np.quantile(losses, 0.98))) * 1.05)
    wild = losses[-1] > losses[0] or np.diff(losses[50:]).max() > 0.05
    ft.style_axes(side, "The steps are too long: the loss jumps" if wild else "Hardly any learning yet: the steps are short" if losses[0] - losses[-1] < 0.1 else "The loss falls quickly, then slowly", "Loss for each round · red: where you are now", xlabel="Round", grid_axis="y")
    fig.tight_layout()
    _draw(fig)
    st.markdown("**Try this:** go from 0 to 800 rounds. Then set the learning rate to 0.01, and to 30.")
    st.caption("Real training takes the rows in small groups (**batches**), so the weights move many times per epoch. It also keeps some rows aside and stops when the loss on those no longer falls (**early stopping**).")


def _deep() -> None:
    st.markdown("""**Deep** means many layers. Early layers find simple things, and later layers put them together: edges become shapes, and shapes become a face. That is why deep networks do so well on pictures, sound and language, where nobody can write down which columns to use.

On an ordinary table, the columns already have meaning. There, a forest of trees or a plain regression is often just as good, quicker, and far easier to explain.""")
    st.dataframe(DEEP, hide_index=True, width="stretch")
    st.markdown("""**Use one that is already trained.** Few people train a large network from the beginning. They take one that has learned from millions of examples, and teach it the last bit with their own (**transfer learning** and **fine-tuning**). The language models you can use in this app are transformers that run on this machine.

**Is a network right for this?**

| Question | Points to a network | Points to something simpler |
|---|---|---|
| What is the data? | Pictures, sound, free text | A table |
| How many rows? | Tens of thousands or more | Hundreds or a few thousand |
| Must each answer be explained? | No | Yes, such as credit or hiring |
| What is the pattern like? | Many things that work together | A few clear effects |

**Keep it from learning by heart:** fewer nodes, a penalty on large weights, **dropout** (some nodes are switched off at random during training), early stopping, and more rows.

**Tools:** scikit-learn for small networks on tables, as on this page. Keras and PyTorch for deep networks. They are not part of this app, since they are large and work best with a graphics card.""")


# ---- On the open file -----------------------------------------------------------------
@cache_data(show_spinner="Training the network and the simpler models five times each …", max_entries=8)
def _compared(df: pd.DataFrame, target, features: list, classification: bool, hidden: tuple, activation: str, alpha: float) -> nn.Comparison:
    return nn.compare(df, target, features, classification, hidden, activation, alpha)


def _try(df: pd.DataFrame, targets: list, numbers: list, table: str) -> None:
    st.markdown("The network is trained five times and tested each time on rows it has not seen. Simpler models get the same rows. **A network is only worth it when it is clearly better.**")
    choices = {f"Number: {c}": (c, False) for c in numbers if df[c].nunique() > 10} | {f"Category: {c}": (c, True) for c in targets if 2 <= df[c].nunique() <= 20}
    if not choices or df.shape[1] < 2:
        st.info("This file has no column to predict. It needs a number with many values, or a category with 2 to 20 values.")
        return
    first = next((i for i, (_, c) in enumerate(choices.values()) if c), 0)
    a, b = st.columns(2)
    picked = a.selectbox("What to predict", list(choices), first, key=f"nn_target_{table}", help=tip("nn_target"))
    target, classification = choices[picked]
    rest = [c for c in df.columns if c != target]
    features = b.multiselect("From these columns", rest, [c for c in suggest_features(df, target, 10) if c in rest], key=f"nn_features_{table}_{picked}", help=tip("nn_features"))
    a, b, c, d = st.columns(4)
    layers = a.slider("Hidden layers", 1, 3, 2, key="nn_own_layers", help=tip("nn_layers"))
    nodes = b.select_slider("Nodes in the first", [4, 8, 16, 32, 64, 128], 32, key="nn_own_nodes", help=tip("nn_own_nodes"))
    activation = c.selectbox("Activation", ["ReLU", "Tanh", "Sigmoid"], key="nn_own_activation", help=tip("nn_activation"))
    alpha = d.select_slider("Penalty on large weights", [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0], 0.001, key="nn_own_alpha", help=tip("nn_alpha"))
    hidden = tuple(max(2, nodes // 2 ** i) for i in range(layers))
    asked = (table, picked, tuple(features), hidden, activation, alpha)
    if st.button("Train and compare", type="primary", key="btn_nn_train", disabled=not features, help=tip("btn_nn_train")):
        st.session_state["nn_asked"] = asked
    if st.session_state.get("nn_asked") != asked:
        st.caption(f"Layers: {' → '.join(map(str, hidden))}. Press the button to train. It usually takes under a minute.")
        return
    try:
        r = _compared(df[[*features, target]], target, features, classification, hidden, activation, alpha)
    except ValueError as e:
        st.info(str(e))
        return
    st.subheader("Is the network worth it?")
    (st.success if r.better else st.info)(r.verdict)
    t = r.table.iloc[::-1]
    scale = 100 if classification else 1
    fig, ax = plt.subplots(figsize=(10, 3.2))
    values = t["New rows"] * scale
    ax.barh(t.Model, values, color=[ft.TEAL if m == nn.NETWORK else "#c3c9ce" for m in t.Model], height=0.58, xerr=t.Spread * scale, error_kw={"ecolor": "#6b747b", "lw": 1.2, "capsize": 3})
    for i, (v, s) in enumerate(zip(values, t.Spread * scale)):
        ax.text(max(v, 0) + s + 0.012 * max(1e-9, values.abs().max()), i, f" {v:.0f}%" if classification else f" {v:.2f}", va="center", fontsize=10, color=ft.INK)
    ax.axvline(0, color=ft.INK, lw=0.8)
    ft.style_axes(ax, f"{r.table.Model[0]} does best on new rows" if r.table["New rows"][0] - r.table["New rows"][1] > r.table.Spread[0] else "The best models are close", f"{r.measure} on rows the model had not seen · thin line: how much it varies", grid_axis=None)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    _draw(fig)
    for line in r.advice:
        st.markdown(f"- {line}")
    if r.left_out:
        st.caption(f"Left out, since they give the answer away or say nothing: {', '.join(map(str, r.left_out))}.")
    with st.expander("The numbers and the learning curve"):
        st.dataframe(r.table.style.format({c: "{:.3f}" for c in ("Training", "New rows", "Spread")}), hide_index=True, width="stretch")
        st.caption(f"{r.rows:,} rows are used. The network has {r.parameters:,} weights and biases.")
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(range(1, len(r.curve) + 1), r.curve, color=ft.TEAL, lw=2)
        ft.style_axes(ax, f"It went through the rows {len(r.curve)} times", "Loss on the training rows, from the last of the five times", xlabel="Round", grid_axis="y")
        fig.tight_layout()
        _draw(fig)
    st.caption("To use a model on new rows, train it under Supervised Classification or Regression.")


def render(df, targets: list, numbers: list, table: str) -> None:
    for k in [k for k in st.session_state if str(k).startswith("nn_") and k != "nn_asked"]:
        st.session_state[k] = st.session_state[k]          # Streamlit forgets what is not drawn, and so the settings of the other lessons
    what = st.radio("Lesson", [*LESSONS, TRY], horizontal=True, key="nn_what", help=tip("nn_what"))
    if what == TRY:
        _try(df, targets, numbers, table)
    else:
        {LESSONS[0]: _node, LESSONS[1]: _layers, LESSONS[2]: _activations, LESSONS[3]: _learning, LESSONS[4]: _deep}[what]()
