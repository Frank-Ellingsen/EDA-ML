"""Linear programming from the beginning: seven lessons with the mathematics and a model that can be solved."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src import optimize as op


def workshop(saw: float = 4, lathe: float = 12, paint: float = 18, kind: str = op.NUMBER) -> op.Problem:
    return op.Problem(op.MAX, (op.Decision("Chairs", 300, kind=kind), op.Decision("Tables", 500, kind=kind)),
                      (op.Limit("Saw hours", {"Chairs": 1}, op.AT_MOST, saw), op.Limit("Lathe hours", {"Tables": 2}, op.AT_MOST, lathe), op.Limit("Paint hours", {"Chairs": 3, "Tables": 2}, op.AT_MOST, paint)), "Margin")


def two_services() -> op.Problem:
    return op.Problem(op.MAX, (op.Decision("Visits", 40), op.Decision("Reports", 30)), (op.Limit("Field hours", {"Visits": 2, "Reports": 1}, op.AT_MOST, 100), op.Limit("Desk hours", {"Visits": 1, "Reports": 2}, op.AT_MOST, 80)), "Margin")


def rounding() -> op.Problem:
    """The best plan without whole numbers is 3.75 and 2.25. Rounding it gives a plan that is worse or not possible."""
    return op.Problem(op.MAX, (op.Decision("Large jobs", 8, kind=op.WHOLE), op.Decision("Small jobs", 5, kind=op.WHOLE)), (op.Limit("People", {"Large jobs": 1, "Small jobs": 1}, op.AT_MOST, 6), op.Limit("Hours", {"Large jobs": 9, "Small jobs": 5}, op.AT_MOST, 45)), "Margin")


def impossible() -> op.Problem:
    return op.Problem(op.MIN, (op.Decision("Own staff", 400), op.Decision("Hired help", 700)), (op.Limit("Hours needed", {"Own staff": 1, "Hired help": 1}, op.AT_LEAST, 1000), op.Limit("Own hours", {"Own staff": 1}, op.AT_MOST, 600), op.Limit("Money", {"Own staff": 400, "Hired help": 700}, op.AT_MOST, 450000)), "Cost")


def two_goals(weight: float) -> op.Problem:
    """Margin and overtime in one goal. `weight` is what one hour of overtime is said to cost, in the same unit as the margin."""
    return op.Problem(op.MAX, (op.Decision("Chairs", 300), op.Decision("Tables", 500), op.Decision("Overtime", -float(weight), 0, 20)),
                      (op.Limit("Saw hours", {"Chairs": 1}, op.AT_MOST, 10), op.Limit("Lathe hours", {"Tables": 2}, op.AT_MOST, 12), op.Limit("Paint hours", {"Chairs": 3, "Tables": 2, "Overtime": -1}, op.AT_MOST, 18)), "Margin after the cost of overtime")


def one_at_a_time(share: float) -> tuple[op.Solution, op.Solution]:
    """First the highest margin. Then the least overtime that keeps `share` of that margin."""
    first = op.solve(two_goals(0))
    p = two_goals(0)
    margin = {d.name: d.worth for d in p.decisions if d.worth}
    second = op.Problem(op.MIN, tuple(op.Decision(d.name, float(d.name == "Overtime"), d.low, d.high) for d in p.decisions), (*p.limits, op.Limit("Margin to keep", margin, op.AT_LEAST, share * first.total)), "Overtime")
    return first, op.solve(second)


LESSONS = [
    ("1 · Decisions, goal and limits", r"""
A linear program has three parts:
- **Decisions**: what you can choose, here the number of chairs $x$ and tables $y$.
- **Goal**: what should be as high or low as possible. Each chair gives 300 and each table 500.
- **Limits**: what you have to keep to. Here the hours on three machines.

$$\max\ 300x + 500y \quad\text{subject to}\quad x \le 4,\quad 2y \le 12,\quad 3x + 2y \le 18,\quad x, y \ge 0$$

*Linear* means that twice as much uses twice as much and gives twice as much. No discount and no start-up cost.

The coloured area below holds every plan that keeps all the limits. Each dashed line joins plans with the same margin. Push it outwards until it only touches the area: that is the best plan, and it is in a **corner**.""", workshop),
    ("2 · Standard form, slack and corners", r"""
A solver writes every limit as an equation by adding **slack**, what is left of each resource:

$$x + s_1 = 4,\qquad 2y + s_2 = 12,\qquad 3x + 2y + s_3 = 18,\qquad x, y, s_i \ge 0$$

In general: $\max c^\top x$ with $Ax \le b$ and $x \ge 0$.

**Why a corner?** From a point inside the area you can always move in a direction that gives more, until a limit stops you. Then you follow that limit until the next one stops you. You are then in a corner. If two corners are equally good, so is everything between them.

With $n$ decisions, a corner is where $n$ limits hold at the same time. The **simplex method** walks from corner to corner as long as the goal improves. The table shows every corner of the example.""", workshop),
    ("3 · What one more unit is worth", r"""
Every linear program has a twin, the **dual**. It asks what the resources are worth:

$$\min\ 4w_1 + 12w_2 + 18w_3 \quad\text{subject to}\quad w_1 + 3w_3 \ge 300,\quad 2w_2 + 2w_3 \ge 500,\quad w \ge 0$$

Both have the same best value. The answer $w$ is the **shadow price**: how much the total changes with one more unit of a limit.

- A resource with something left has shadow price 0. More of it changes nothing.
- A resource with a shadow price above 0 is a **bottleneck**. Do not pay more than the shadow price for one more unit.
- The **reduced cost** of a decision is what the total would change by if you forced in one unit of something the plan leaves out.

The shadow price only holds for a stretch. The next lesson shows how far.""", workshop),
    ("4 · How sure is the plan?", r"""
The numbers in a model are estimates. **Sensitivity** says how wrong they can be before the answer changes. Each number is moved alone.

- **What a decision is worth** can move within a range while the plan stays the same. The total changes, but not what you do.
- **The amount of a limit** can move within a range while the shadow price stays the same. Outside it, another limit takes over.

A narrow range means: check that number before you act. A wide range means: a rough estimate is good enough.""", workshop),
    ("5 · Whole numbers and yes or no", r"""
You cannot hire 2.4 people or start half a project. Then $x$ must be a whole number, or 0 and 1 for no and yes. With yes and no you can also write rules:

| Rule | As a limit |
|---|---|
| At most one of A and B | $a + b \le 1$ |
| A needs B | $a \le b$ |
| A fixed cost $F$ if anything is made | goal: $-F\,z$, limit: $x \le M z$ |

**Rounding can be wrong.** Without whole numbers the best plan here is 3.75 large and 2.25 small jobs. Rounded to 4 and 2, it needs more hours than there are. Rounded down to 3 and 2, it gives too little. The best whole plan is somewhere else.

The solver splits the problem in two again and again (**branch and bound**), and throws away the parts that cannot be best. The **gap** is how far the best plan so far can be from the best possible. Shadow prices do not exist here. The app finds the value of a limit by solving again with one unit more.""", rounding),
    ("6 · When there is no answer", r"""
- **Not possible:** the limits contradict each other. Here 1,000 hours are needed, there are 600 own hours, and the money does not cover the rest. To find out what must give way, each limit gets a slack that costs something, and the solver makes the sum of the slacks as small as possible:

$$\min \sum_i \frac{s_i}{|b_i|} \quad\text{subject to}\quad Ax - s \le b,\quad s \ge 0$$

- **No limit:** the goal can grow for ever. In practice a limit has been forgotten, such as how much you can sell.
- **Several best plans:** two plans give the same total. Choose the one that is easiest to carry out.""", impossible),
    ("7 · Several goals", r"""
You want a high margin **and** little overtime. There are two honest ways:

- **Weights:** put a price $w$ on overtime, and use one goal: $\max\ \text{margin} - w \cdot \text{overtime}$. The choice of $w$ is a judgement, so show what happens with several.
- **One at a time:** find the highest margin $z^*$ first. Then make overtime as small as possible, with at least a share $\alpha$ of the margin kept: $\text{margin} \ge \alpha z^*$.

The second is often easier to explain: “we give up 5% of the margin to save this much overtime”.""", lambda: two_goals(50)),
    ("8 · From words to a model", r"""
*“A team sells visits and reports. A visit earns 40 and takes 2 hours in the field and 1 at the desk. A report earns 30 and takes 1 hour in the field and 2 at the desk. There are 100 field hours and 80 desk hours. What should the team sell?”*

Ask three questions, in this order:

1. **What can we choose?** The number of visits $v$ and reports $r$.
2. **What is best?** The highest margin: $40v + 30r$.
3. **What stops us?** Field: $2v + r \le 100$. Desk: $v + 2r \le 80$. And no negative numbers.

**Check the answer by hand.** Both limits are used up where the two lines meet: $2v + r = 100$ and $v + 2r = 80$. Then read the worth of one more hour: that is the most the team should pay for an extra hour of each kind.

**The usual mistakes:** a limit that everybody knows but nobody writes down, hours in one place and minutes in another, and a cost counted as income.""", two_services),
]


def corners(p: op.Problem, room: float | None = None) -> pd.DataFrame:
    """Every corner of the area for a model with two decisions, with the total. `room` closes an area that never ends."""
    if len(p.decisions) != 2:
        raise ValueError("Only a model with two decisions can be drawn.")
    a, b = p.decisions
    lines = [(x.terms.get(a.name, 0.0), x.terms.get(b.name, 0.0), x.amount) for x in p.limits]
    for d, way in ((a, (1.0, 0.0)), (b, (0.0, 1.0))):
        low, high = op._bounds(d)
        lines += [(*way, v) for v in (low, high) if np.isfinite(v)] + ([(*way, room)] if room is not None else [])

    def keeps(x, y) -> bool:
        for d, v in ((a, x), (b, y)):
            low, high = op._bounds(d)
            if v < low - 1e-7 or v > high + 1e-7 or room is not None and v > room + 1e-7:
                return False
        return all((u <= i.amount + 1e-6 or i.sense == op.AT_LEAST) and (u >= i.amount - 1e-6 or i.sense == op.AT_MOST) for i in p.limits for u in [i.terms.get(a.name, 0.0) * x + i.terms.get(b.name, 0.0) * y])
    found = {}
    for (a1, b1, c1), (a2, b2, c2) in itertools.combinations(lines, 2):
        det = a1 * b2 - a2 * b1
        if abs(det) > 1e-12:
            x, y = (c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det
            if keeps(x, y):
                found[round(x, 6) + 0.0, round(y, 6) + 0.0] = a.worth * x + b.worth * y
    t = pd.DataFrame([(x, y, v) for (x, y), v in found.items()], columns=[a.name, b.name, p.measure])
    if len(t) > 2:
        t = t.iloc[np.argsort(np.arctan2(t.iloc[:, 1] - t.iloc[:, 1].mean(), t.iloc[:, 0] - t.iloc[:, 0].mean()))]
    return t.reset_index(drop=True)
