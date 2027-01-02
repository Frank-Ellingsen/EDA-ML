"""
Optimization: the best plan within the limits, what each limit is worth, and what happens when a limit changes.

A model is named decisions, what one unit of each is worth, and named limits. HiGHS solves it, through SciPy. Every answer is checked
against its own limits before it is given out.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

MAX, MIN = "Highest", "Lowest"
NUMBER, WHOLE, YES_NO = "Any number", "Whole number", "Yes or no"
BEST, STOPPED, IMPOSSIBLE, UNLIMITED = "best", "stopped", "impossible", "unlimited"
AT_MOST, AT_LEAST, EXACTLY = "at most", "at least", "exactly"
TOLERANCE = 1e-6
AUTO, SIMPLEX, INTERIOR = "Choose for me", "Simplex", "Interior point"
ENGINES = {AUTO: "highs", SIMPLEX: "highs-ds", INTERIOR: "highs-ipm"}      # for models without whole numbers; the others are split in branches


@dataclass(frozen=True)
class Decision:
    name: str
    worth: float                    # what one unit adds to the goal
    low: float = 0.0
    high: float | None = None
    kind: str = NUMBER


@dataclass(frozen=True)
class Limit:
    name: str
    terms: dict                     # decision -> how much one unit uses
    sense: str
    amount: float
    firm: bool = False              # a rule of the model, such as “B comes after A”, and not an amount that someone can change


@dataclass(frozen=True)
class Problem:
    goal: str
    decisions: tuple
    limits: tuple
    measure: str = "Total"          # what is made as high or low as possible

    @property
    def whole(self) -> bool:
        return any(d.kind != NUMBER for d in self.decisions)

    def with_amounts(self, amounts: dict) -> "Problem":
        unknown = set(amounts) - {x.name for x in self.limits}
        if unknown:
            raise ValueError(f"There is no limit called {', '.join(sorted(unknown))}.")
        return replace(self, limits=tuple(replace(x, amount=float(amounts.get(x.name, x.amount))) for x in self.limits))


@dataclass
class Solution:
    status: str
    problem: Problem
    total: float | None = None
    plan: pd.Series | None = None           # decision -> amount
    limits: pd.DataFrame | None = None      # Limit, Rule, Available, Used, Left, Worth of one more, Bottleneck
    change: pd.Series | None = None         # decision -> what one forced unit would do to the total (reduced cost)
    gap: float = 0.0                        # how far the plan can be from the best possible, as a share
    conflict: pd.DataFrame | None = None    # what must give way when no plan is possible

    @property
    def solved(self) -> bool:
        return self.plan is not None


# ---- Checks -------------------------------------------------------------------
def check(p: Problem) -> None:
    """Stops on missing and impossible numbers. Nothing is filled in silently."""
    if not p.decisions:
        raise ValueError("Add at least one decision.")
    if p.goal not in (MAX, MIN):
        raise ValueError(f"The goal must be {MAX} or {MIN}.")
    for what, names in (("decisions", [d.name for d in p.decisions]), ("limits", [x.name for x in p.limits])):
        if any(not str(n).strip() for n in names):
            raise ValueError(f"One of the {what} has no name.")
        if twice := sorted({str(n) for n in names if names.count(n) > 1}):
            raise ValueError(f"These {what} are there twice: {', '.join(twice)}.")
    for d in p.decisions:
        if not np.isfinite(d.worth):
            raise ValueError(f"{d.name} lacks a value for what one unit is worth.")
        if not np.isfinite(d.low) or d.high is not None and not np.isfinite(d.high):
            raise ValueError(f"The lowest and highest amounts for {d.name} must be numbers.")
        if d.high is not None and d.low > d.high:
            raise ValueError(f"{d.name} has a lowest amount ({d.low:g}) above its highest ({d.high:g}).")
    known = {d.name for d in p.decisions}
    for x in p.limits:
        if x.sense not in (AT_MOST, AT_LEAST, EXACTLY):
            raise ValueError(f"The rule for {x.name} must be {AT_MOST}, {AT_LEAST} or {EXACTLY}.")
        if not np.isfinite(x.amount):
            raise ValueError(f"The limit {x.name} lacks an amount.")
        if missing := set(x.terms) - known:
            raise ValueError(f"The limit {x.name} uses {', '.join(sorted(missing))}, which is not a decision.")
        if bad := [k for k, v in x.terms.items() if not np.isfinite(v)]:
            raise ValueError(f"The limit {x.name} lacks a number for {', '.join(bad)}.")


# ---- Solving ------------------------------------------------------------------
def _matrix(p: Problem):
    at = {d.name: i for i, d in enumerate(p.decisions)}
    rows, cols, values = [], [], []
    for i, x in enumerate(p.limits):
        for k, v in x.terms.items():
            if v:
                rows.append(i), cols.append(at[k]), values.append(float(v))
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(p.limits), len(p.decisions)))


def _bounds(d: Decision) -> tuple:
    return (max(0.0, d.low), min(1.0, 1.0 if d.high is None else d.high)) if d.kind == YES_NO else (d.low, np.inf if d.high is None else d.high)


def _run(p: Problem, seconds: float, gap: float, engine: str = AUTO) -> tuple:
    """(status, plan, marginals per limit, reduced costs, gap). Marginals are changes in the total per unit more of the limit."""
    sign = -1.0 if p.goal == MAX else 1.0
    c, A = sign * np.array([d.worth for d in p.decisions], float), _matrix(p)
    b, low, high = np.array([x.amount for x in p.limits], float), *np.array([_bounds(d) for d in p.decisions], float).T
    sense = np.array([x.sense for x in p.limits])
    if p.whole:
        lo, hi = np.where(sense == AT_MOST, -np.inf, b), np.where(sense == AT_LEAST, np.inf, b)
        r = milp(c, constraints=LinearConstraint(A, lo, hi) if len(b) else None, bounds=Bounds(low, high), integrality=[int(d.kind != NUMBER) for d in p.decisions], options={"time_limit": seconds, "mip_rel_gap": gap})
        status = {0: BEST, 1: STOPPED, 2: IMPOSSIBLE, 3: UNLIMITED}.get(r.status, None)
        if status is None:
            status = _which(p, seconds)
        x = r.x
        if x is not None:
            x = np.where([d.kind != NUMBER for d in p.decisions], np.round(x), x)
        return status, x, None, None, float(r.mip_gap or 0) if x is not None else 0.0
    flip = np.where(sense == AT_LEAST, -1.0, 1.0)
    loose, tight = np.flatnonzero(sense != EXACTLY), np.flatnonzero(sense == EXACTLY)
    r = linprog(c, A_ub=sparse.diags(flip[loose]) @ A[loose] if len(loose) else None, b_ub=flip[loose] * b[loose] if len(loose) else None, A_eq=A[tight] if len(tight) else None, b_eq=b[tight] if len(tight) else None,
                bounds=np.column_stack([low, high]), method=ENGINES[engine], options={"time_limit": seconds})
    status = {0: BEST, 1: STOPPED, 2: IMPOSSIBLE, 3: UNLIMITED}.get(r.status, None)
    if status is None:
        status = _which(p, seconds)
    if status != BEST:
        return status, None, None, None, 0.0
    worth = np.zeros(len(b))
    if len(loose):
        worth[loose] = sign * flip[loose] * r.ineqlin.marginals
    if len(tight):
        worth[tight] = sign * r.eqlin.marginals
    return status, r.x, worth, sign * (r.lower.marginals + r.upper.marginals), 0.0


def _which(p: Problem, seconds: float) -> str:
    """The solver sometimes only says that there is no answer. Without a goal, the model is either possible or not."""
    empty = replace(p, decisions=tuple(replace(d, worth=0.0) for d in p.decisions))
    try:
        return UNLIMITED if _run_plain(empty, seconds) else IMPOSSIBLE
    except RecursionError:
        raise RuntimeError("The solver could not finish this model.") from None


def _run_plain(p: Problem, seconds: float) -> bool:
    low, high = np.array([_bounds(d) for d in p.decisions], float).T
    b, sense = np.array([x.amount for x in p.limits], float), np.array([x.sense for x in p.limits])
    r = milp(np.zeros(len(low)), constraints=LinearConstraint(_matrix(p), np.where(sense == AT_MOST, -np.inf, b), np.where(sense == AT_LEAST, np.inf, b)) if len(b) else None, bounds=Bounds(low, high),
             integrality=[int(d.kind != NUMBER) for d in p.decisions], options={"time_limit": seconds})
    return r.x is not None


def solve(p: Problem, seconds: float = 20, gap: float = 1e-6, value_of_limits: bool = True, engine: str = AUTO) -> Solution:
    """The best plan. For whole numbers the value of a limit is found by solving again with one unit more."""
    check(p)
    status, x, worth, change, left = _run(p, seconds, gap, engine)
    if x is None:
        return Solution(status, p, conflict=_conflict(p, seconds) if status == IMPOSSIBLE else None)
    x = np.where(np.abs(x) < 1e-9, 0.0, x)
    used = _matrix(p) @ x if p.limits else np.array([])
    _verify(p, x, used)
    total = float(np.dot([d.worth for d in p.decisions], x))
    table = pd.DataFrame({"Limit": [i.name for i in p.limits], "Rule": [i.sense for i in p.limits], "Available": [float(i.amount) for i in p.limits], "Used": used})
    table["Left"] = np.where(table.Rule == AT_LEAST, table.Used - table.Available, table.Available - table.Used)
    table.loc[table.Left.abs() <= TOLERANCE * table.Available.abs().clip(lower=1), "Left"] = 0.0
    if worth is None:
        worth = np.full(len(table), np.nan)
        if value_of_limits and status == BEST:
            for i in [n for n, x in enumerate(p.limits) if not x.firm][:25]:        # also limits with something left: 11 hours may only fit 5 pieces of 2 hours
                more = _run(p.with_amounts({p.limits[i].name: p.limits[i].amount + 1}), min(seconds, 5), gap)
                if more[0] == BEST:
                    worth[i] = float(np.dot([d.worth for d in p.decisions], more[1])) - total
    table["Worth of one more"] = np.where(np.abs(worth) < 1e-9, 0.0, worth)
    table["Bottleneck"] = (table["Worth of one more"].fillna(0).abs() > 0) & ((table.Left == 0) | p.whole) & np.array([not x.firm for x in p.limits], bool)
    names = [d.name for d in p.decisions]
    return Solution(status, p, total, pd.Series(x, names, dtype=float), table, None if change is None else pd.Series(np.where(np.abs(change) < 1e-9, 0.0, change), names), left)


def _verify(p: Problem, x: np.ndarray, used: np.ndarray) -> None:
    """The answer must keep to its own limits. This never depends on what the solver says."""
    for d, v in zip(p.decisions, x):
        low, high = _bounds(d)
        room = TOLERANCE * max(1.0, abs(v)) * 10
        if v < low - room or v > high + room or d.kind != NUMBER and abs(v - round(v)) > TOLERANCE:
            raise RuntimeError(f"The answer breaks the limits for {d.name}, so it is not shown.")
    for i, u in zip(p.limits, used):
        room = TOLERANCE * max(1.0, abs(i.amount), float(sum(abs(v) for v in i.terms.values()))) * 10
        if i.sense != AT_LEAST and u > i.amount + room or i.sense != AT_MOST and u < i.amount - room:
            raise RuntimeError(f"The answer breaks the limit {i.name}, so it is not shown.")


def _conflict(p: Problem, seconds: float) -> pd.DataFrame:
    """The smallest changes in the limits that make a plan possible, measured against the size of each limit. Firm rules stay."""
    slack, limits = [], []
    for n, i in enumerate(p.limits):
        terms, size = dict(i.terms), 1 / max(1.0, abs(i.amount))
        for mark, on in ((-1.0, i.sense != AT_LEAST), (1.0, i.sense != AT_MOST)):
            if on and not i.firm:
                name = f"\0{n}{'+' if mark < 0 else '-'}"
                slack.append(Decision(name, size))
                terms[name] = mark
        limits.append(replace(i, terms=terms))
    status, x, *_ = _run(Problem(MIN, (*(replace(d, worth=0.0) for d in p.decisions), *slack), tuple(limits)), seconds, 1e-6)
    if x is None:
        return pd.DataFrame(columns=["Limit", "Rule", "Now", "Needed"])
    rows = []
    for d, v in zip(slack, x[len(p.decisions):]):
        if v > TOLERANCE * 10:
            i = p.limits[int(d.name[1:-1])]
            rows.append({"Limit": i.name, "Rule": i.sense, "Now": float(i.amount), "Needed": float(i.amount + (v if d.name.endswith("+") else -v))})
    return pd.DataFrame(rows, columns=["Limit", "Rule", "Now", "Needed"])


# ---- What if ------------------------------------------------------------------
def compare(p: Problem, scenarios: dict, seconds: float = 10) -> tuple[pd.DataFrame, dict]:
    """(one row per scenario, the solutions). `scenarios` is name -> {limit: new amount}. The model as it is comes first."""
    found = {"As it is": solve(p, seconds)}
    for name, amounts in scenarios.items():
        if name in found:
            raise ValueError(f"Two scenarios are called {name}.")
        found[name] = solve(p.with_amounts(amounts), seconds)
    base, rows = found["As it is"].total, []
    for name, s in found.items():
        rows.append({"Scenario": name, "Result": {BEST: "Best plan", STOPPED: "Best so far", IMPOSSIBLE: "Not possible", UNLIMITED: "No upper limit"}[s.status], p.measure: s.total,
                     "Change": s.total - base if s.solved and base is not None else None, "Bottlenecks": ", ".join(s.limits.Limit[s.limits.Bottleneck]) if s.solved else "", **({d.name: s.plan[d.name] for d in p.decisions} if s.solved else {})})
    return pd.DataFrame(rows), found


def sweep(p: Problem, limit: str, amounts, seconds: float = 5) -> pd.DataFrame:
    """The total for each amount of one limit. Empty where no plan is possible."""
    return pd.DataFrame([{"Amount": float(a), "Total": solve(p.with_amounts({limit: a}), seconds, value_of_limits=False).total} for a in amounts])


def open_limits(s: Solution) -> pd.DataFrame:
    """The limits without the firm rules."""
    return s.limits[np.array([not x.firm for x in s.problem.limits], bool)]


def worth_ranges(s: Solution, seconds: float = 5) -> pd.DataFrame:
    """How far what a decision is worth can move, one at a time, before another plan is better. Exact for models without whole numbers."""
    p, rows = s.problem, []
    if not s.solved:
        return pd.DataFrame(columns=["Decision", "Worth now", "From", "To"])
    sign = 1.0 if p.goal == MAX else -1.0
    worth, plan = np.array([d.worth for d in p.decisions]), s.plan.to_numpy()
    for j, d in enumerate(p.decisions):
        ends = []
        for way in (-1.0, 1.0):
            move = 1000 * max(1.0, float(np.abs(worth).max()))
            for _ in range(60):
                trial = replace(p, decisions=tuple(replace(e, worth=e.worth + way * move) if i == j else e for i, e in enumerate(p.decisions)))
                status, x, *_ = _run(trial, seconds, 1e-9)
                if x is None:                          # without an upper limit: try a smaller move
                    move /= 2
                    if move < 1e-7:
                        break
                    continue
                new = worth.copy()
                new[j] += way * move
                better = sign * float(new @ (x - plan))
                if better <= 1e-7 * max(1.0, abs(float(new @ plan))):
                    break
                shift = way * (x[j] - plan[j])          # the other plan gains this much per unit of move
                if abs(shift) < 1e-12:
                    break
                move = float(worth @ (plan - x)) / shift
                if move <= 1e-9:
                    move = 0.0
                    break
            far = move >= 999 * max(1.0, float(np.abs(worth).max()))
            ends.append(way * np.inf if far else d.worth + way * move)
        rows.append({"Decision": d.name, "Worth now": d.worth, "From": ends[0], "To": ends[1]})
    return pd.DataFrame(rows)


def limit_ranges(s: Solution, seconds: float = 5) -> pd.DataFrame:
    """How far each limit can move before one more unit is worth something else. Only for models without whole numbers."""
    rows = []
    if not s.solved or s.problem.whole:
        return pd.DataFrame(columns=["Limit", "Available", "Worth of one more", "From", "To"])
    for r in open_limits(s).itertuples(index=False):
        amount, worth, size = r.Available, r[5], max(1.0, abs(r.Available))

        def same(move) -> bool:
            got = _run(s.problem.with_amounts({r.Limit: amount + move}), seconds, 1e-9)
            if got[1] is None:
                return False
            total = float(np.dot([d.worth for d in s.problem.decisions], got[1]))
            return abs(total - s.total - worth * move) <= 1e-7 * max(1.0, abs(s.total), abs(worth * move))
        ends = []
        for way in (-1.0, 1.0):
            far = 1000 * size
            if same(way * far):
                ends.append(way * np.inf)
                continue
            near = 0.0
            for _ in range(48):
                half = (near + far) / 2
                near, far = (half, far) if same(way * half) else (near, half)
            ends.append(amount + way * near)
        rows.append({"Limit": r.Limit, "Available": amount, "Worth of one more": worth, "From": ends[0], "To": ends[1]})
    return pd.DataFrame(rows)


# ---- In words and as code -----------------------------------------------------
def _n(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:,.4g}"


def words(s: Solution) -> list:
    """What the answer says, written by rules."""
    p = s.problem
    if s.status == IMPOSSIBLE:
        out = ["No plan can keep all the limits at the same time."]
        for r in (s.conflict.itertuples(index=False) if s.conflict is not None else ()):
            out.append(f"It becomes possible if {r.Limit} goes from {_n(r.Now)} to {_n(r.Needed)}" + (", together with the other changes here." if len(s.conflict) > 1 else "."))
        return out
    if s.status == UNLIMITED:
        return [f"{p.measure} can become as {'high' if p.goal == MAX else 'low'} as you like, so a limit is missing. Look for a decision without a highest amount."]
    if not s.solved:
        return ["The time ran out before any plan was found. Give it more time, or make the model smaller."]
    out = [f"The {p.goal.lower()} {p.measure.lower()} is {_n(s.total)}."]
    if s.status == STOPPED:
        out.append(f"The time ran out. This is the best plan so far, at most {s.gap:.1%} from the best possible.")
    done = s.plan[s.plan.abs() > 1e-7].sort_values(ascending=False)
    out.append("Do: " + ", ".join(n if next(d for d in p.decisions if d.name == n).kind == YES_NO else f"{n} {_n(v)}" for n, v in done.head(12).items()) + (f", and {len(done) - 12} more." if len(done) > 12 else ".") if len(done) else "The best is to do nothing.")
    if len(none := [n for n, v in s.plan.items() if abs(v) <= 1e-7]):
        out.append(f"Leave out: {', '.join(none[:12])}" + (f", and {len(none) - 12} more." if len(none) > 12 else "."))
    holds = s.limits[s.limits.Bottleneck].assign(size=lambda d: d["Worth of one more"].abs()).sort_values("size", ascending=False)
    for r in holds.head(5).to_dict("records"):
        v = r["Worth of one more"]
        out.append(f"{r['Limit']} holds the result back. One more changes the total by {v:+,.4g}." if (v > 0) == (p.goal == MAX) else f"{r['Limit']} costs something to keep. One more changes the total by {v:+,.4g}.")
    limits = open_limits(s)
    if len(limits) and not len(holds):
        out.append("No limit holds the result back.")
    spare = limits[(limits.Left > 0) & (limits.Rule == AT_MOST)]
    if len(spare):
        out.append("Not fully used: " + ", ".join(f"{r.Limit} ({_n(r.Left)} left)" for r in spare.head(6).itertuples(index=False)) + ".")
    return out


def code(p: Problem) -> str:
    """The whole model as Python that runs on its own."""
    at = [d.name for d in p.decisions]
    rows = [[float(i.terms.get(n, 0.0)) for n in at] for i in p.limits]
    low, high = zip(*[_bounds(d) for d in p.decisions])
    inf = lambda v: "np.inf" if v == np.inf else "-np.inf" if v == -np.inf else repr(float(v))
    lo = [-np.inf if i.sense == AT_MOST else i.amount for i in p.limits]
    hi = [np.inf if i.sense == AT_LEAST else i.amount for i in p.limits]
    body = "".join(f"    {row!r},  # {' '.join(i.name.split())}: {i.sense} {i.amount:g}\n" for i, row in zip(p.limits, rows))
    return (f"import numpy as np\nfrom scipy.optimize import Bounds, LinearConstraint, milp   # HiGHS solves it\n\ndecisions = {at!r}\nworth = np.array({[float(d.worth) for d in p.decisions]!r})\n"
            + (f"uses = np.array([\n{body}])\nlimits = LinearConstraint(uses, [{', '.join(map(inf, lo))}], [{', '.join(map(inf, hi))}])\n" if p.limits else "limits = None\n")
            + f"bounds = Bounds([{', '.join(map(inf, low))}], [{', '.join(map(inf, high))}])\nwhole = {[int(d.kind != NUMBER) for d in p.decisions]!r}        # 1 = whole numbers only\n\n"
            f"# milp finds the lowest value{', so the sign is turned to find the highest' if p.goal == MAX else ''}\nanswer = milp({'-' if p.goal == MAX else ''}worth, constraints=limits, bounds=bounds, integrality=whole)\n"
            "if answer.x is None:\n    raise SystemExit(answer.message)\nplan = dict(zip(decisions, answer.x.round(6).tolist()))\ntotal = float(worth @ answer.x)\nprint(plan)\nprint('Total:', round(total, 2))\n")


# ---- Special cases --------------------------------------------------------------
def another(s: Solution, seconds: float = 3) -> pd.Series | None:
    """A different plan with the same total, or None. Only for models without whole numbers."""
    p = s.problem
    if not s.solved or p.whole or s.status != BEST or len(p.decisions) > 60:
        return None
    worth = {d.name: d.worth for d in p.decisions if d.worth}
    keep = (Limit("\0total", worth, EXACTLY, sum(v * s.plan[n] for n, v in worth.items())),) if worth else ()
    way, far = np.random.default_rng(7).uniform(0.5, 1.5, len(p.decisions)), None
    for goal in (MAX, MIN):                            # if two plans are equally good, a random direction leads to different ones
        trial = Problem(goal, tuple(replace(d, worth=float(w)) for d, w in zip(p.decisions, way)), (*p.limits, *keep))
        _, x, *_ = _run(trial, seconds, 1e-9)
        if x is None:
            continue
        gap = float(np.max(np.abs(x - s.plan.to_numpy()) / np.maximum(1.0, np.abs(s.plan.to_numpy()))))
        if gap > 1e-4 and (far is None or gap > far[0]):
            far = gap, pd.Series(np.round(x, 9) + 0.0, index=s.plan.index)
    return far[1] if far else None


def idle(p: Problem, seconds: float = 2) -> list:
    """Limits that can never stop anything, since the other limits stop it first."""
    if len(p.limits) > 20 or len(p.decisions) > 60:
        return []
    out = []
    for x in p.limits:
        if x.firm or x.sense == EXACTLY:
            continue
        rest = tuple(y for y in p.limits if y is not x and y.name not in out)
        trial = Problem(MAX if x.sense == AT_MOST else MIN, tuple(replace(d, worth=float(x.terms.get(d.name, 0.0)), kind=NUMBER if d.kind == WHOLE else d.kind) for d in p.decisions), rest)
        _, v, *_ = _run(trial, seconds, 1e-9)
        if v is None:
            continue
        far = float(np.dot([d.worth for d in trial.decisions], v))
        if far <= x.amount + 1e-7 * max(1, abs(x.amount)) if x.sense == AT_MOST else far >= x.amount - 1e-7 * max(1, abs(x.amount)):
            out.append(x.name)
    return out


def notes(s: Solution) -> list:
    """What is worth knowing about the model itself."""
    out = []
    if (other := another(s)) is not None:
        out.append("Several plans are equally good. Another one: " + ", ".join(f"{n} {_n(v)}" for n, v in other[other.abs() > 1e-7].head(8).items()) + ". Choose the one that is easiest to carry out.")
    if s.solved and (never := idle(s.problem)):
        out.append(f"{', '.join(never)} can never stop anything as long as the other limits are as they are now.")
    return out


def weigh(s: Solution, share: float = 0.1, most: int = 12) -> pd.DataFrame:
    """How much the total moves when each number is `share` lower and higher, one at a time. The ones that matter most come first."""
    p, rows = s.problem, []
    if not s.solved:
        return pd.DataFrame(columns=["Number", "Now", "Lower", "Higher", "Swing"])
    numbers = [("Worth of " + d.name, d.worth, lambda v, i=i: replace(p, decisions=tuple(replace(e, worth=v) if i == j else e for j, e in enumerate(p.decisions)))) for i, d in enumerate(p.decisions) if d.worth and abs(s.plan[d.name]) > 1e-9]
    numbers += [(x.name, x.amount, lambda v, n=x.name: p.with_amounts({n: v})) for x in p.limits if not x.firm and x.amount]
    for name, now, change in numbers[:40]:
        got = [solve(change(now * (1 + way * share)), seconds=2, value_of_limits=False) for way in (-1, 1)]
        low, high = (g.total - s.total if g.solved else np.nan for g in got)
        rows.append((name, now, low, high, np.nanmax([abs(low), abs(high), 0.0]) if not (np.isnan(low) and np.isnan(high)) else np.inf))
    t = pd.DataFrame(rows, columns=["Number", "Now", "Lower", "Higher", "Swing"])
    return t.sort_values("Swing", ascending=False, kind="stable").head(most).reset_index(drop=True)
