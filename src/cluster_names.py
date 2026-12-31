"""Names for groups of rows: made from what sets each group apart, and as a question to a language model for better ones."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.interpret import num

NOISE = "Outliers"
CLEAR, STRONG = 0.5, 1.0        # distance from the average of all rows, in standard deviations
LONGEST = 40
RULES = ("You invent short names for groups in a report. For each group you see what it has more of and less of than the others. "
         "Give each group a catchy name of 2 or 3 words about what it has more of. If it only has less, name it after what is left or after having little. "
         "Never use the words high, low, average, group or cluster, and do not repeat a name. Do not guess age, sex, origin, health or income.\n"
         "Example of the form:\n0: more bread, more cake; less meat\n1: less bread, less cake\nAnswer:\n0: Bakery Fans\n1: Light Shoppers\n"
         "Answer with one line per group and nothing else.")
EMPTY_WORDS = set("a an and the of on in high higher highest low lower lowest medium middle mid average mean typical normal end ground range level group cluster segment type "
                  "more less much many very value values number one two three first second third above below".split())


@dataclass
class Profile:
    rows: pd.Series          # group -> number of rows
    mean: pd.DataFrame       # group x column
    distance: pd.DataFrame   # the same, as standard deviations from the average of all rows
    overall: pd.Series


def profile(df: pd.DataFrame, labels) -> Profile:
    """`df` holds the columns the groups were made from, one row per label."""
    key = pd.Series(np.asarray(labels), index=df.index).astype(int)
    mean = df.groupby(key.to_numpy()).mean()
    spread = df.std(ddof=0)
    distance = ((mean - df.mean()) / spread.where(spread > 0)).fillna(0.0)
    names = mean.index.astype(str)
    return Profile(key.value_counts().sort_index().set_axis(names), mean.set_axis(names), distance.set_axis(names), df.mean())


def _words(z: pd.Series, most: int) -> str:
    clear = z[z.abs() >= CLEAR]
    if len(z) > 1 and len(clear) == len(z) and (clear > 0).nunique() == 1 and most <= 2:
        return f"{'High' if clear.iloc[0] > 0 else 'Low'} on {'both' if len(z) == 2 else f'all {len(z)}'}"
    top = clear[clear.abs().sort_values(ascending=False, kind="stable").index][:most]
    if top.empty:
        return "Close to average"
    parts = [(("very " if abs(v) >= STRONG and most > 2 else "") + ("high " if v > 0 else "low ") + str(c)) for c, v in top.items()]
    text = ", ".join(parts)
    return text[0].upper() + text[1:]


def from_numbers(p: Profile) -> dict:
    """group -> a name of its own, such as “High books, low films”. More columns are added when two groups would share a name."""
    groups = [g for g in p.distance.index if g != "-1"]
    out = {g: _words(p.distance.loc[g], 2) for g in groups}
    for most in range(3, len(p.distance.columns) + 1):
        shared = {n for n in out.values() if list(out.values()).count(n) > 1}
        out = {g: _words(p.distance.loc[g], most) if n in shared else n for g, n in out.items()}
    used = {}
    for g, n in out.items():
        used[n] = used.get(n, 0) + 1
        out[g] = n if used[n] == 1 else f"{n} ({used[n]})"
    return out | ({"-1": NOISE} if "-1" in p.distance.index else {})


def _level(z: float) -> str:
    if abs(z) < CLEAR / 2:
        return "about average"
    return f"{'much ' if abs(z) >= STRONG else ''}{'higher' if z > 0 else 'lower'} than average"


def in_words(p: Profile, group: str, most: int = 8) -> str:
    """What the numbers say about a group, the most special first."""
    z = p.distance.loc[group]
    order = z.abs().sort_values(ascending=False, kind="stable").index[:most]
    return "; ".join(f"{c} {_level(z[c])} ({num(p.mean.loc[group, c])} against {num(p.overall[c])})" for c in order)


def question(p: Profile, most: int = 4) -> str:
    """What the language model gets: what each group has more and less of, never single rows. Numbers only confuse small models."""
    lines = []
    for g in (g for g in p.rows.index if g != "-1"):
        z = p.distance.loc[g]
        z = z[z.abs().sort_values(ascending=False, kind="stable").index]
        some = z[z.abs() >= CLEAR][:most]
        if some.empty:
            some = z[:2]
        say = lambda part, word: ", ".join(f"{'much ' if abs(v) >= STRONG else ''}{word} {str(c).replace('_', ' ')}" for c, v in part.items())
        lines.append(f"{g}: " + "; ".join(x for x in (say(some[some > 0], "more"), say(some[some <= 0], "less")) if x))
    return "\n".join(lines) + "\nAnswer:"


def _says_nothing(name: str) -> bool:
    return not set(re.findall(r"[^\W\d_]+", name.casefold())) - EMPTY_WORDS


LITTLE = re.compile(r"\b(?:non|no|not|few|fewer|less|low|light|little|rare|rarely|seldom|minimal|without|skip|avoid|detract|reluctant|occasional|modest|small|sparse|against|anti)", re.I)


def _roots(text: str) -> set:
    """Words cut to the first letters, so that show, shows and showing meet."""
    return {w[:5].rstrip("s") for w in re.findall(r"[^\W\d_]+", str(text).casefold()) if len(w) > 1}


def contradicts(name: str, p: Profile, group: str) -> bool:
    """True when the name points to something the group has clearly less of: “TV Lovers” for the group that watches least."""
    if LITTLE.search(name):
        return False
    z = p.distance.loc[group]
    few = set().union(*(_roots(c) for c in z.index[z <= -CLEAR]), set())
    fine = set().union(*(_roots(c) for c in z.index[z > -CLEAR]), set())
    return bool(_roots(name) & (few - fine))


def read(answer: str, p: Profile) -> dict:
    """group -> name for the lines that can be used. Long, repeated and unknown ones are left out, and those that say
    nothing, such as “High End”, or the opposite of the numbers."""
    out = {}
    for line in answer.splitlines():
        m = re.match(r"^[\s*_#>\-]*(?:group\s*)?(\d+)[\s*_]*[:.)\-–=]+\s*(.+)$", line, re.I)
        if not m or m[1] not in p.rows.index or m[1] in out:
            continue
        name = m[2].replace("_", " ").strip(" *\"'“”`.").strip()
        if name and len(name) <= LONGEST and not _says_nothing(name) and not contradicts(name, p, m[1]) and name.casefold() not in {n.casefold() for n in out.values()}:
            out[m[1]] = name
    return out
