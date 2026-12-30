"""
Business questions on rows of events (sales, costs, visits): how did it go, what moved it, who buys, and what goes together.
The role of each column is suggested from its values, with the name as a tie-breaker, and can be changed by the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from src import infer
from src import time_profile as tp

_HINTS = {"amount": r"revenue|omset|sales|salg|bel(ø|o)p|amount|spend|inntekt|total|actual|regnskap", "quantity": r"quant|qty|antall|units|volum|stk|pcs|pieces",
          "customer": r"customer|kunde|client|klient|user|bruker|member|medlem|buyer|patient|pasient|donor",
          "order": r"order|ordre|invoice|faktura|transaction|bilag|receipt|kvittering|basket|booking",
          "product": r"product|produkt|item|vare|sku|artik|article|service|tjeneste"}
_COST = re.compile(r"cost|kost|spend|utgift|expense|forbruk|actual|regnskap|budget|budsjett")
SEGMENTS = {"Best customers": "Buy often, a lot and recently. Look after them.", "Loyal": "Come back regularly. Offer them more.", "New": "Recent first purchase. Get them to purchase number two.",
            "Slipping away": "Used to buy often, but not lately. Contact these first.", "Dormant": "Few purchases, long ago. Low priority.", "Others": "In the middle on every measure."}


@dataclass(frozen=True)
class Roles:
    date: str | None = None
    amount: str | None = None       # None: count rows
    quantity: str | None = None
    customer: str | None = None
    order: str | None = None        # None: one purchase per customer and day, or one per row
    product: str | None = None


def is_cost(column) -> bool:
    return bool(column and _COST.search(infer._name(column)))


def _named(role, column) -> bool:
    return bool(re.search(_HINTS[role], infer._name(column)))


def options(df: pd.DataFrame) -> dict:
    """What each role can be: dates, amounts, and columns that name something."""
    dates = infer.date_columns(df)
    head = df.iloc[:60_000]         # enough rows to tell an amount from an identifier
    nums = [c for c in infer.measures(head) if c not in dates and head[c].nunique() > 1 and not infer.is_identifier(head[c], head)]
    names = [c for c in df.columns if c not in dates and not pd.api.types.is_float_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and df[c].nunique() >= 3]
    return {"date": dates, "number": nums, "name": names}


def suggest_roles(df: pd.DataFrame, choices: dict | None = None) -> Roles:
    o = choices or options(df)
    date = o["date"][0] if o["date"] else None
    pick = lambda role, columns: next((c for c in columns if _named(role, c)), None)
    counts = {c: df[c].nunique() for c in o["name"]}
    orders = []
    if date:        # An order has several rows, all on one day, and there are more orders than days
        day = pd.Series(pd.factorize(infer.parse_dates(df[date]).dt.normalize())[0], index=df.index)
        one_day = lambda c: (lambda g: (g.max() == g.min()).mean())(day.groupby(pd.factorize(df[c])[0], observed=True))
        orders = [c for c, n in counts.items() if day.nunique() < n < 0.98 * len(df) and one_day(c) >= 0.99]
    # Shop size or number of children describe a shop or a person: the same on every row for it, so adding them up is wrong
    some = df.sample(min(len(df), 20_000), random_state=0)
    owners = {c: pd.factorize(some[c])[0] for c in o["name"] if 3 <= some[c].nunique() <= 0.7 * len(some)}
    describes = lambda c: any((lambda g: (g.max() == g.min()).all())(some[c].groupby(k, observed=True)) for name, k in owners.items() if name != c)
    # An amount per unit cannot be added up, so a price is the last choice. It counts as the amount when each row is one unit.
    price = lambda c: bool(re.search(r"price|pris|rate|sats|percent|prosent|pct|%", infer._name(c)))
    code = lambda c: bool(re.search(r"(^|[\W_])(id|key|nr|no)$|(?<=[a-z])(ID|Id|Key)$", str(c)))
    events = [c for c in o["number"] if df[c].nunique() > 2 and c not in orders and not code(c) and (price(c) or not describes(c))]
    quantity = pick("quantity", events)
    amount = max((c for c in events if c != quantity), default=None,
                 key=lambda c: (not price(c), _named("amount", c), pd.api.types.is_float_dtype(df[c]) or df[c].nunique() > 50))
    if amount and price(amount) and quantity:
        amount = quantity
    amount = amount or quantity
    order = customer = product = None
    if date:
        counts = {c: n for c, n in counts.items() if c not in (amount, quantity)}
        orders = [c for c in orders if c in counts]
        order = pick("order", orders) or next(iter(orders), None)
        come_back = [c for c, n in counts.items() if c != order and n >= 20 and len(df) >= 1.1 * n]
        customer = pick("customer", come_back)
        if customer is None:
            ids = [c for c in come_back if infer.is_identifier(df[c], df) and not _named("product", c)]
            customer = max(ids, key=counts.get, default=None)
        goods = [c for c, n in counts.items() if c not in (order, customer) and 3 <= n <= 0.5 * len(df)]
        named = [c for c in goods if _named("product", c)]
        product = min(named, key=lambda c: (df[c].dtype != object, bool(re.search(r"\bid|key|size|weight|categor|kategori|desc|color|style", infer._name(c))), -counts[c]), default=None)
    return Roles(date, amount, quantity if quantity != amount else None, customer, order, product)


def dimensions(df: pd.DataFrame, roles: Roles, most: int = 200) -> list:
    """Columns that split the amount into groups: text first, the fewest groups first."""
    skip = {roles.date, roles.amount, roles.quantity, roles.order}
    out = []
    for c in df.columns:
        s = df[c]
        if c in skip or pd.api.types.is_float_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        n = s.nunique()
        text = s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype)
        if 2 <= n <= (most if text else 30) and n < len(df) / 2:
            out.append((not text, n, c))
    return [c for *_, c in sorted(out, key=lambda x: x[:2])]


def frequency(t: pd.Series) -> str:
    """Months when there are at least four of them. Leaders compare months, not weeks."""
    found = tp.suggest_frequency(t)
    return "Month" if found in ("Day", "Week") and (t.max() - t.min()).days >= 120 else found


def to_flow(df: pd.DataFrame, date, amount) -> tuple[pd.Series, str]:
    """The amount per row as something that can be added up, and a note when the column was not. Running totals become what came in since the row before."""
    v = pd.to_numeric(df[amount], errors="coerce").astype(float)
    kind = infer.measure_kind(df, date, amount)
    if kind.how == "mean":
        return v, f"{amount} looks like a level or a rate. Sums of it say little, so read the numbers as pointers."
    if kind.how != "last":
        return v, ""
    t = infer.parse_dates(df[date])
    keys = [df[c] for c in infer.line_columns(df, date) if c != amount] + [t.dt.year]
    x = v[t.notna() & v.notna()]
    x = x.loc[t[x.index].sort_values(kind="stable").index]
    g = x.groupby([k.loc[x.index].rename(i) for i, k in enumerate(keys)], dropna=False, observed=True)
    return g.diff().fillna(x).reindex(df.index), f"{amount} is year to date. The numbers here are what was added in each period."


def prepare(df: pd.DataFrame, roles: Roles) -> pd.DataFrame:
    """The columns under fixed names: t, amount, quantity, customer, order, product. Rows without a date or amount are left out."""
    d = pd.DataFrame({"t": infer.parse_dates(df[roles.date]) if roles.date else pd.NaT}, index=df.index)
    d["amount"] = (to_flow(df, roles.date, roles.amount)[0] if roles.date else pd.to_numeric(df[roles.amount], errors="coerce").astype(float)) if roles.amount else 1.0
    if roles.quantity:
        d["quantity"] = pd.to_numeric(df[roles.quantity], errors="coerce").astype(float)
    for r in ("customer", "product"):
        if getattr(roles, r):
            d[r] = df[getattr(roles, r)]
    if roles.order:
        d["order"] = df[roles.order]
    elif roles.customer and roles.date:
        d["order"] = d.groupby(["customer", d.t.dt.normalize()], sort=False, observed=True).ngroup().astype(float).where(lambda x: x >= 0)
    ok = d.amount.notna() & (d.t.notna() if roles.date else True)
    return d[ok]


# ---------------------------------------------------------------- how did it go

def by_period(d: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, list]:
    """Key figures per period, and the periods that are not complete (the data starts or stops inside them)."""
    p = d.t.dt.to_period(tp.FREQUENCIES[freq][0])
    g = d.groupby(p, observed=True)
    out = pd.DataFrame({"Sum": g.amount.sum(), "Rows": g.size()})
    if "quantity" in d:
        out["Count"] = g["quantity"].sum()
    if "customer" in d:
        out["Customers"] = g.customer.nunique()
    if "order" in d:
        out["Purchases"] = g.order.nunique()
        out["Per purchase"] = out.Sum / out["Purchases"].replace(0, np.nan)
    out = out.reindex(pd.period_range(out.index.min(), out.index.max(), freq=out.index.freq))
    first, last = tp.incomplete_ends(d.t, freq)
    return out, ([out.index[0]] if first else []) + ([out.index[-1]] if last and (len(out) > 1 or not first) else [])


@dataclass(frozen=True)
class Status:
    """The last complete period next to the one before, the same one last year, and the year so far."""
    period: pd.Period
    now: pd.Series
    before: pd.Series | None
    last_year: pd.Series | None
    ytd: float
    ytd_last_year: float | None


def status(periods: pd.DataFrame, incomplete: list, at: pd.Period | None = None) -> Status | None:
    whole = periods.drop(index=incomplete)
    if whole.empty:
        return None
    at = whole.index[-1] if at is None else at
    get = lambda p: periods.loc[p] if p in whole.index and pd.notna(periods.Sum[p]) else None
    ago = pd.Period(at.start_time - pd.DateOffset(years=1) + pd.Timedelta(days=3 if at.freqstr.startswith("W") else 0), freq=at.freq)
    year = lambda y, upto: periods.Sum[(periods.index.year == y) & (periods.index <= upto)]
    this, last = year(at.year, at), year(at.year - 1, ago)
    comparable = len(last) == len(this) and not set(last.index) & set(incomplete) and last.notna().any()
    return Status(at, periods.loc[at], get(at - 1), get(ago), float(this.sum()), float(last.sum()) if comparable else None)


def change(now, before) -> tuple:
    """(difference, share). The share is None when the start is zero or negative."""
    if before is None or pd.isna(before) or pd.isna(now):
        return None, None
    return now - before, (now - before) / before if before > 0 else None


# ---------------------------------------------------------------- what moved it

def slice_period(d: pd.DataFrame, period: pd.Period) -> pd.Series:
    return (d.t >= period.start_time) & (d.t <= period.end_time)


def contributions(d: pd.DataFrame, groups: pd.Series, a: pd.Period, b: pd.Period) -> pd.DataFrame:
    """What each group added to the change from a to b. The rows add up to the whole change."""
    g = groups.reindex(d.index).astype("string").fillna("(missing)")
    sums = lambda p: (lambda m: d.amount[m].groupby(g[m], observed=True).sum())(slice_period(d, p))
    out = pd.concat([sums(a), sums(b)], axis=1, keys=["Before", "Now"]).fillna(0.0)
    out["Change"] = out["Now"] - out["Before"]
    total = out["Before"].sum()
    # What the group would have changed had it moved like everything else
    out["Beyond the average"] = out.Change - (out["Before"] / total * out.Change.sum() if total else 0)
    return out.reindex(out.Change.abs().sort_values(ascending=False).index)


def best_explanation(df: pd.DataFrame, d: pd.DataFrame, dims: list, a, b) -> list:
    """[(column, value, row)] for the groups that moved most differently from the rest, one per column."""
    keep = slice_period(d, a) | slice_period(d, b)
    d, found = d[keep], []
    for c in dims:
        t = contributions(d, df[c], a, b)
        if 2 <= len(t) and t["Beyond the average"].abs().max() > 0:
            v = t["Beyond the average"].abs().idxmax()
            found.append((c, v, t.loc[v]))
    return sorted(found, key=lambda x: -abs(x[2]["Beyond the average"]))


def driver_tree(d: pd.DataFrame, a, b) -> pd.DataFrame | None:
    """
    Sum = customers x purchases per customer x amount per purchase (or the parts that exist). The change is split exactly
    between the factors with the logarithmic mean, so nothing is left over. None when a factor is zero or negative.
    """
    def factors(p):
        x = d[slice_period(d, p)]
        total = x.amount.sum()
        if "customer" in x and "order" in x:
            known = x.customer.notna().all()
            k, n = x.customer.nunique(), x.order.nunique()
            return {"Customers": k, "Purchases per customer": n / k if k else 0, "Amount per purchase": total / n if n else 0} if known else None
        if "order" in x:
            n = x.order.nunique()
            return {"Purchases": n, "Amount per purchase": total / n if n else 0}
        if "quantity" in x:
            q = x["quantity"].sum()
            return {"Count": q, "Amount per unit": total / q if q else 0}
        return {"Rows": len(x), "Amount per row": total / len(x) if len(x) else 0}
    f0, f1 = factors(a), factors(b)
    if not f0 or not f1 or min([*f0.values(), *f1.values()]) <= 0:
        return None
    s0, s1 = np.prod(list(f0.values())), np.prod(list(f1.values()))
    mean = s0 if np.isclose(s0, s1) else (s1 - s0) / np.log(s1 / s0)
    return pd.DataFrame([{"Driver": k, "Before": f0[k], "Now": f1[k], "Change %": f1[k] / f0[k] - 1, "Contribution": mean * np.log(f1[k] / f0[k])} for k in f0])


def price_volume_mix(d: pd.DataFrame, a, b) -> pd.Series | None:
    """The change split in price, volume and mix for products sold in both periods, plus new and gone products. Adds up exactly."""
    if "quantity" not in d or "product" not in d:
        return None
    sums = lambda p: d[slice_period(d, p)].groupby("product", observed=True)[["amount", "quantity"]].sum()
    t = sums(a).join(sums(b), how="outer", lsuffix="0", rsuffix="1").fillna(0.0)
    both = t[(t.quantity0 > 0) & (t.quantity1 > 0)]
    if both.empty:
        return None
    p0, p1 = both.amount0 / both.quantity0, both.amount1 / both.quantity1
    volume = (both.quantity1.sum() - both.quantity0.sum()) * both.amount0.sum() / both.quantity0.sum()
    rest = t.drop(both.index)
    return pd.Series({"Volume": volume, "Mix": ((both.quantity1 - both.quantity0) * p0).sum() - volume, "Price": ((p1 - p0) * both.quantity1).sum(),
                      "New products": rest.amount1.sum(), "Discontinued products": -rest.amount0.sum()})


def abc(d: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Groups by size with running share. A makes up the first 80 %, B the next 15 %, C the rest."""
    s = d.amount.groupby(groups.reindex(d.index).astype("string").fillna("(missing)"), observed=True).sum().sort_values(ascending=False)
    s = s[s > 0]
    out = pd.DataFrame({"Sum": s, "Share": s / s.sum()})
    out["Running share"] = out.Share.cumsum()
    before = out["Running share"] - out.Share
    out["Class"] = np.where(before < 0.8 - 1e-9, "A", np.where(before < 0.95 - 1e-9, "B", "C"))
    return out


# ---------------------------------------------------------------- who buys

def rfm(d: pd.DataFrame) -> pd.DataFrame:
    """Per customer: days since last purchase, purchases, amount, scores 1-5 and a segment."""
    x = d.dropna(subset=["customer"])
    g = x.groupby("customer", observed=True)
    out = pd.DataFrame({"Days since last": (x.t.max().normalize() - g.t.max().dt.normalize()).dt.days, "Purchases": g.order.nunique(), "Sum": g.amount.sum(), "First purchase": g.t.min()})
    score = lambda s, up=True: np.ceil(s.rank(pct=True, ascending=up) * 5).clip(1, 5).astype(int)
    out["R"], out["F"], out["M"] = score(out["Days since last"], False), score(out["Purchases"]), score(out.Sum)
    r, f, m, once = out.R, out.F, out.M, out["Purchases"] == 1
    out["Segment"] = np.select([(r >= 4) & (f >= 4) & (m >= 4), once & (r >= 4), (f >= 4) & (r <= 2), (f >= 3) & (r >= 3), (r <= 2) & (f <= 3)],
                               ["Best customers", "New", "Slipping away", "Loyal", "Dormant"], "Others")
    return out.sort_values("Sum", ascending=False)


def cohorts(d: pd.DataFrame, freq: str = "Month") -> tuple[pd.DataFrame, pd.Series]:
    """(share of each start group that buys again n periods later, size of the groups). Periods not yet over are empty."""
    x = d.dropna(subset=["customer"])
    p = x.t.dt.to_period(tp.FREQUENCIES[freq][0])
    n = pd.Series(p.array.asi8, index=x.index)          # periods as whole numbers
    start = n.groupby(x.customer, observed=True).transform("min")
    seen = pd.DataFrame({"start": start, "age": n - start, "customer": x.customer}).drop_duplicates()
    counts = seen.groupby(["start", "age"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(columns=range(int(n.max() - n.min()) + 1), fill_value=0)
    last = n.max() - (1 if tp.incomplete_ends(x.t, freq)[1] else 0)
    size = counts[0]
    share = counts.div(size, axis=0).astype(float)
    share = share.where(np.add.outer(share.index.to_numpy(), share.columns.to_numpy()) <= last)
    names = [pd.Period(ordinal=int(i), freq=p.dt.freq) for i in counts.index]
    return share.set_axis(names).dropna(axis=1, how="all").dropna(how="all"), size.set_axis(names)


def repeat_rate(d: pd.DataFrame) -> float:
    return float((d.dropna(subset=["customer"]).groupby("customer", observed=True).order.nunique() > 1).mean())


# ---------------------------------------------------------------- what goes together

def pairs(d: pd.DataFrame, least: int = 10, most_items: int = 300) -> pd.DataFrame:
    """Products in the same purchase. Lift above 1: together more often than chance would give."""
    x = d.dropna(subset=["order", "product"])[["order", "product"]].drop_duplicates()
    baskets = x.order.nunique()
    x = x[x["product"].isin(x["product"].value_counts().index[:most_items])]
    o, _ = pd.factorize(x.order)
    i, items = pd.factorize(x["product"])
    m = sparse.csr_matrix((np.ones(len(x)), (o, i)))
    both = sparse.triu(m.T @ m, k=1).tocoo()
    n = np.asarray(m.sum(axis=0)).ravel()
    ok = both.data >= least
    a, b, c = both.row[ok], both.col[ok], both.data[ok]
    swap = n[a] > n[b]                                  # read from the rarer product: that share says most
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    out = pd.DataFrame({"Buys": items[a], "Also buys": items[b], "Bought together": c.astype(int), "Share of all purchases": c / max(baskets, 1), "Share that take both": c / n[a],
                        "Lift": c * baskets / (n[a] * n[b])})
    return out.sort_values("Lift", ascending=False).reset_index(drop=True)


def funnel(case: pd.Series, step: pd.Series, steps: list) -> pd.DataFrame:
    """How many cases reach each step, counting only those that also have every step before it."""
    left, rows = None, []
    for s in steps:
        here = set(case[step == s].dropna())
        left = here if left is None else left & here
        rows.append({"Step": str(s), "Count": len(left)})
    out = pd.DataFrame(rows)
    out["Of previous step"] = out.Count / out.Count.shift().replace(0, np.nan)
    out["Of first step"] = out.Count / (out.Count.iloc[0] or np.nan)
    return out


def suggest_steps(case: pd.Series, step: pd.Series, most: int = 6) -> list:
    """Steps in the usual order: by where in a case they first appear, then by how many reach them."""
    x = pd.DataFrame({"case": case, "step": step}).dropna()
    x["at"] = x.groupby("case", observed=True).cumcount()
    first = x.drop_duplicates(["case", "step"])
    g = first.groupby("step", observed=True)["at"].agg(["mean", "size"])
    return list(g.nlargest(most, "size").sort_values("mean").index)
