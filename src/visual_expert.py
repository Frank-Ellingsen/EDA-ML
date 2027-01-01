"""
Visual expert: from a question and the open file to the charts that answer it, best first, and a check of the chosen chart.

The groups follow the FT Visual Vocabulary (ft.com/vocabulary, CC BY-SA 4.0); the rules are written for this app. Rules choose the charts, so a
chart that does not fit the file is never suggested. A column is picked by its name only when the question names it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import chart_finder as cf
from src import scan

SHOWN = 3
# purpose -> (word stem, weight). Words that mean one thing weigh more than words that are used for many
WORDS = {
    "Deviation": (("overspen", 3), ("underspen", 3), ("budget", 2), ("varianc", 3), ("deviat", 3), ("target", 2), ("deficit", 3), ("surplus", 3), ("above", 2), ("below", 2), ("against", 1), ("off plan", 3)),
    "Correlation": (("correlat", 3), ("relat", 2), ("relationship", 2), ("depend", 2), ("affect", 2), ("influenc", 2), ("driv", 2), ("link", 2), ("together", 2), ("effect of", 2)),
    "Ranking": (("rank", 3), ("most", 1), ("least", 1), ("top", 2), ("bottom", 2), ("best", 2), ("worst", 2), ("highest", 2), ("lowest", 2), ("largest", 1), ("smallest", 1), ("biggest", 1)),
    "Distribution": (("distribut", 3), ("spread", 3), ("outlier", 3), ("typical", 2), ("range", 2), ("skew", 3), ("vary", 2), ("varies", 2), ("variation", 2), ("usual", 1)),
    "Change over time": (("over time", 3), ("trend", 3), ("month", 2), ("year", 2), ("week", 2), ("daily", 2), ("quarter", 2), ("develop", 2), ("grow", 2), ("season", 3), ("chang", 2), ("since", 1), ("histor", 2)),
    "Magnitude": (("compar", 2), ("how much", 2), ("how many", 2), ("size", 1), ("how big", 2), ("amount", 1)),
    "Part-to-whole": (("share", 3), ("proportion", 3), ("percent", 2), ("consist", 3), ("mix", 2), ("composition", 3), ("split", 2), ("made up", 3), ("part of", 2)),
    "Flow": (("flow", 3), ("move from", 3), ("moves from", 3), ("transition", 3), ("end up", 2), ("go from", 2)),
}
AVOID = {
    "Deviation": "two separate bars per group when only the gap matters: the reader has to work it out.",
    "Correlation": "two lines on two axes: where they cross depends on the scales, not on the data.",
    "Ranking": "alphabetical order, which hides the answer.",
    "Distribution": "one bar with the average: it hides the spread and the extremes.",
    "Change over time": "a pie per period, and a line between periods that are missing.",
    "Magnitude": "an axis that does not start at 0: small differences look large.",
    "Part-to-whole": "a pie with more than a few slices: angles are hard to compare.",
    "Flow": "many categories at once: the bands become a tangle.",
}


@dataclass
class Pick:
    chart: cf.Chart
    columns: dict           # role -> column
    why: str

    def says(self) -> str:
        c = self.columns
        if self.chart.name == "Correlation matrix":
            return "all the numbers"
        what = " and ".join(str(c[r]) for r in ("num", "num2", "num3") if r in c)
        by = " and ".join(str(c[r]) for r in ("cat", "cat2", "pair") if r in c)
        return (f"{what} by {by}" if what and by else what or by) + (f" over {c['date']}" if "date" in c else "")


def purposes(question: str, similar=None) -> list:
    """What the question is about, the clearest first. `similar` gives {purpose: closeness in meaning} and is only asked when no word is known."""
    q = f" {question.casefold()} "
    score = {p: sum(w for stem, w in words if re.search(rf"\b{stem}", q)) for p, words in WORDS.items()}
    found = sorted((p for p in score if score[p]), key=lambda p: -score[p])
    if not found and similar is not None and (near := similar(question)):
        best = max(near, key=near.get)
        found = [best]
    return found


def named(question: str, columns: list) -> list:
    """Columns the question mentions, in the order they are mentioned. Plurals count, so “departments” finds Department."""
    stem = lambda w: re.sub(r"(ies|es|s|y)$", "", w) if len(w) > 3 else w
    words = [stem(w) for w in re.findall(r"[^\W_]+", question.casefold())]
    at = {}
    for c in columns:
        parts = [stem(w) for w in re.findall(r"[^\W_]+", re.sub(r"(?<=[a-zæøå])(?=[A-ZÆØÅ])", " ", str(c)).casefold()) if len(w) > 2]
        hit = [words.index(p) for p in parts if p in words]
        if hit and len(hit) >= max(1, len(parts) / 2):
            at[c] = min(hit)
    return sorted(at, key=at.get)


class _Columns:
    """Picks a column for each role: the ones the question names first, then what the values show."""

    def __init__(self, df, roles, budget, question):
        self.df, self.roles, self.budget = df.sample(5000, random_state=1) if len(df) > 5000 else df, roles, budget or {}
        self.named = named(question, [*dict.fromkeys([*roles["cat"], *roles["num"], *roles["date"]])]) if question else []
        self.asked_cat = [c for c in self.named if c in roles["cat"]]
        nums = [c for c in self.named if c in roles["num"] and c not in self.asked_cat]
        first = [self.budget["actual"]] if self.budget.get("actual") in roles["num"] else []
        if nums and nums[0] == self.budget.get("budget") and first:        # "over budget" asks about the actual
            nums = first + [c for c in nums if c not in first]
        self.nums = list(dict.fromkeys([*nums, *first, *roles["num"]]))
        self.asked_nums = nums
        if question and not nums and not self.asked_cat and not first:          # nothing is named: take the number and the category that belong together most
            amounts = [c for c in self.nums if c not in roles["cat"]]
            strong = scan._differences(self.df, amounts[:10], roles["cat"][:12]) if amounts and roles["cat"] else None
            if strong and strong[0] >= 0.05:
                self.nums = [strong[1], *[c for c in self.nums if c != strong[1]]]

    def groups(self, num=None, most=50) -> list:
        """Categories, those the question names first, then the one that explains most of `num`."""
        able = [c for c in self.roles["cat"] if c != num and self.df[c].nunique() <= most]
        rest = [c for c in able if c not in self.asked_cat]
        if num is not None and len(rest) > 1 and not self.asked_cat:
            found = scan._differences(self.df, [num], rest[:10])
            if found and found[0] >= 0.02:
                rest = [found[2], *[c for c in rest if c != found[2]]]
        return [c for c in self.asked_cat if c in able] + rest

    def pick(self, chart: cf.Chart, num=None, cat=None) -> dict | None:
        out = {}
        for role in chart.needs:
            used = list(out.values())
            if role == "date":
                options = self.roles["date"]
            elif role == "num":
                options = [num] if num is not None else self.nums
            elif role == "num2":
                options = self._second(out.get("num"), chart)
            elif role == "num3":
                options = self.nums
            elif role == "pair":
                options = [c for c in [*self.asked_cat, *self.roles["pair"]] if c in self.roles["pair"]]
                used += [] if len(options) > 1 or "cat" not in out else []
            elif role == "cat":
                options = [cat] if cat is not None else self.groups(out.get("num") or num or (self.nums[0] if "num" in chart.needs and self.nums else None))
                if "pair" in chart.needs and len(self.roles["pair"]) == 1:
                    options = [c for c in options if c != self.roles["pair"][0]]
            else:
                options = sorted(self.groups(most=12), key=lambda c: (c not in self.asked_cat, self.df[c].nunique()))
            # A measure with few values can also be a category, but not both in one chart
            later = {num} if num is not None and role.startswith("cat") else set()
            options = [c for c in options if c not in used and c not in later]
            if not options:
                return None
            out[role] = options[0]
        return out

    def _second(self, num, chart) -> list:
        if len(self.asked_nums) > 1 and self.asked_nums[0] == num:
            return self.asked_nums[1:]
        if self.budget.get("actual") == num and chart.purpose != "Correlation":
            return [self.budget["budget"]]
        others = [c for c in self.nums if c != num]
        if num is None or len(others) < 2:
            return others
        tie = self.df[others[:12]].corrwith(self.df[num], method="spearman").abs().where(lambda r: r < 0.98).fillna(0)
        return list(tie.sort_values(ascending=False).index)


def _candidates(purpose: str, k: _Columns) -> list:
    """(chart, reason), best first, from what the file looks like."""
    df, budget = k.df, k.budget
    num = k.nums[0] if k.nums else None
    cats = k.groups(num)
    cat = cats[0] if cats else None
    n = df[cat].nunique() if cat is not None else 0
    long = cat is not None and df[cat].astype(str).str.len().max() > 12
    dated, few = bool(k.roles["date"]), len(df) < 200
    groups = f"{cat} has {n} groups"
    below = num is not None and bool((df[num] < 0).any())
    if purpose == "Deviation":
        target = [("Bar against a target", f"You ask about the distance from a reference. {groups}, and one bar each shows who is over and by how much."),
                  ("Bullet", f"Shows {budget.get('actual')} and {budget.get('budget')} themselves, not only the gap.")]
        line = [("Surplus / deficit line", "Shows when the gap arose.")] if dated else []
        return target + line if budget else [("Diverging bar", f"{groups}. The bars show who is above and below the average."), ("Variance to average", "Shows which periods stand out."), *line]
    if purpose == "Correlation":
        out = [("Scatterplot", "The first choice for two numbers: every row is there, so you see the shape and the exceptions.")]
        if len(k.nums) > 3:
            out.append(("Correlation matrix", f"There are {len(k.nums)} numbers. This shows all the pairs at once."))
        return out + [("XY heatmap", "Shows a pattern across two categories."), ("Bubble", "Adds a third number as size."), ("Connected scatterplot", "Shows how the relation has moved over time.")]
    if purpose == "Ranking":
        out = [("Ordered bar", f"{groups}. Sorted bars show the order at once" + (", and there is room for the long names." if long else "."))]
        out += [("Lollipop", "Lighter than bars when there are many groups.")] if n > 8 else []
        out += [("Slope", "Shows who has moved up or down from start to end."), ("Bump", "Shows who overtakes whom.")] if dated else []
        return out + [("Dot strip", "Shows every row, so an extreme value cannot hide in an average.")]
    if purpose == "Distribution":
        one = [("Histogram", "The first choice for one number: shows the shape, the peaks and the extremes."), ("Cumulative curve", "Answers how large a share is below a value.")]
        many = [("Beeswarm", "Few enough rows to show each one.")] if few else [("Boxplot", f"{groups}. Compares the middle and the spread side by side."), ("Violin", "Shows the shape too, such as two peaks.")]
        return many + one if k.asked_cat else one[:1] + many + one[1:]
    if purpose == "Change over time":
        many = [("Sparklines", f"{groups}. One small line each is easier to read than {n} lines on top of each other."), ("Share of total area", "Shows how the mix changes.")]
        one = [("Line", "The first choice for a development over time."), ("Moving average", "Shows the trend behind the noise."), ("Cycle plot", "Shows whether a month or weekday repeats itself.")]
        return many[:1] + one[:1] + many[1:] if k.asked_cat else one
    if purpose == "Magnitude":
        out = [("Column", f"{groups} with short names, so columns from 0 are easy to compare.")] if 0 < n <= 6 and not long else [("Ordered bar", f"{groups}. Lying bars have room for the names.")]
        return out + ([("Bullet", "Shows the result against its target."), ("Paired bar", "Two numbers side by side.")] if budget else [("Lollipop", "Lighter when many values are almost equal."), ("Paired bar", "Two numbers with the same unit side by side.")])
    if purpose == "Part-to-whole":
        mix = [("100 % stacked bar", "Compares the mix between groups."), ("Marimekko", "Shows the mix and how large each group is at the same time.")]
        whole = [("Waterfall", "Some parts are negative. This shows how they add up to the total.")] if below else [("Treemap", f"{groups}. Shows many parts of one total.")] if n > 6 else [("Waterfall", f"{groups}. Shows how they add up to the total.")]
        return (whole + mix) if k.asked_nums or len(cats) < 2 else (mix + whole)
    return [("Sankey", "Shows how the rows split from one category to another."), *([("Waterfall", "Shows the way from the first part to the total.")] if num is not None else [])]


def _without_question(k: _Columns) -> list:
    """(chart, number, category, reason) for what stands out most in the file."""
    out, cats = [], k.groups()[:12]
    nums = [c for c in k.nums if c not in cats][:10]         # a code with few values is a group here, not an amount
    if k.budget:
        out.append(("Bar against a target", None, None, f"{k.budget['actual']} and {k.budget['budget']} look like actual and budget. The gap is the story."))
    if k.roles["date"] and nums:
        out.append(("Line", None, None, f"{k.roles['date'][0]} is a date. Start with the development over time."))
    strong = scan._differences(k.df, nums, cats) if nums and cats else None
    if strong and strong[0] >= 0.05:
        out.append(("Boxplot" if strong[0] < 0.3 else "Ordered bar", strong[1], strong[2], f"{strong[2]} explains {strong[0]:.0%} of the variation in {strong[1]}, more than any other category."))
    link = scan._relation(k.df, nums) if len(nums) > 1 else None
    if link and link[0] >= 0.4:
        out.append(("Scatterplot", (link[1], link[2]), None, f"{link[1]} and {link[2]} follow each other (rank correlation {link[0]:.2f})."))
    if nums:
        out.append(("Histogram", nums[0], None, f"Shows what is normal for {nums[0]}, and what is extreme."))
    if len(cats) > 1:
        out.append(("100 % stacked bar", None, None, "Shows whether the groups have a different mix."))
    if cats and not nums:
        out.append(("Sankey", None, None, "Shows how the rows split between two categories."))
    return out


def suggest(df: pd.DataFrame, roles: dict, budget: dict | None, question: str = "", similar=None) -> tuple:
    """(up to three picks, what to avoid, the purposes that were read from the question). Nothing to avoid means that the picks are about the
    file in general, because there was no question or the file lacks what the answer needs."""
    catalogue = {c.name: c for c in cf.CHARTS}
    k, question = _Columns(df, roles, budget, question.strip()), question.strip()
    fits = lambda name: not cf.missing_roles(catalogue[name], roles)
    found = purposes(question, similar) if question else []
    picks: list = []

    def add(name, why, num=None, cat=None) -> None:
        if len(picks) >= SHOWN or any(p.chart.name == name for p in picks) or not fits(name):
            return
        pair = num if isinstance(num, tuple) else None
        columns = k.pick(catalogue[name], pair[0] if pair else num, cat)
        if columns is not None:
            picks.append(Pick(catalogue[name], columns | ({"num2": pair[1]} if pair else {}), why))
    if found:
        lists = [_candidates(p, k) for p in found[:2]]
        # The clearest purpose gets two places when the question has two sides, such as “overspend most”
        for name, why in lists[0][:2] if len(lists) > 1 else lists[0]:
            add(name, why)
        for some in lists[::-1]:
            for name, why in some:
                add(name, why)
    answered = bool(picks)
    if not answered:
        for name, num, cat, why in _without_question(k):
            add(name, why, num, cat)
    return picks, AVOID[found[0]] if found and answered else "", found


# ---- The check --------------------------------------------------------------
def check(chart: cf.Chart, df: pd.DataFrame, chosen: dict, how: str, kind=None, periods: int | None = None) -> list:
    """Faults that make a reader misunderstand the chart, in plain words. `kind` is what src.infer says about the measure."""
    out, cat, num = [], chosen.get("cat"), chosen.get("num")
    few_groups = {"Column": 12, "Paired bar": 10, "Treemap": 25, "Waterfall": 9, "Sankey": 7, "Sparklines": 20, "Marimekko": 8, "Ordered bar": 15, "Lollipop": 15, "Bullet": 12}
    if cat is not None:
        n = df[cat].nunique()
        if n > few_groups.get(chart.name, 20):
            out.append(f"{cat} has {n} groups, more than this chart can show clearly. Only some are drawn, or they are gathered as “Other”. Group the small ones under Data quality.")
        if num is not None and (how == "mean" and chart.combine or chart.purpose == "Distribution"):
            size = df.dropna(subset=[num]).groupby(cat, observed=True).size()
            small = size[size < 5]
            if len(small):
                out.append(f"{len(small)} of {n} groups in {cat} have fewer than 5 rows, such as {small.index[0]}. Their result can be chance.")
    if "cat2" in chosen and df[chosen["cat2"]].nunique() > 5 and chart.name in ("100 % stacked bar", "Marimekko"):
        out.append(f"{chosen['cat2']} has {df[chosen['cat2']].nunique()} parts. More than 5 colours are hard to tell apart.")
    if chart.combine and how == "sum" and kind is not None and kind.how == "mean":
        out.append(f"{num} looks like something that should not be added up ({kind.reason}). Use the mean instead.")
    if num is not None and chart.name in ("Treemap", "Area") and bool((df[num] < 0).any()):
        out.append(f"{num} has negative values, and an area cannot show them. Use a waterfall or bars.")
    if periods is not None and periods < 4 and chart.purpose == "Change over time":
        out.append(f"There are only {periods} periods. Columns are more honest than a line with so few points.")
    if num is not None and chart.name in ("Ordered bar", "Column", "Diverging bar", "Lollipop") and how == "mean" and len(v := df[num].dropna().reset_index(drop=True)) > 20 and v.std() > 0:
        far = (v - v.median()).abs().nlargest(max(1, len(v) // 100)).index
        if abs(v.mean() - v.drop(far).mean()) > 0.2 * max(abs(v.mean()), v.quantile(0.75) - v.quantile(0.25)):
            out.append(f"A few extreme values pull the average of {num}. Look at a boxplot before you conclude.")
    return out
