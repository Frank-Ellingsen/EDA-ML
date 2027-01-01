"""What a language model may say about results. It gets calculated facts, never rows, and what it adds of its own is removed."""
from __future__ import annotations

import re

import pandas as pd

RULES = ("You interpret the result of a data analysis for a business user, in plain English. Use only the facts given. Never invent numbers, columns or causes. "
         "Agree with the verdict. Write three short paragraphs, starting with “What it shows:”, “How far to trust it:” and “Do next:”. "
         "Say what the result means in practice, not how the method works. A relation is not a cause. Under “Do next”, use only the advice in the facts. At most 140 words.")
HEADINGS = r"^(What it shows|How far to trust it|Do next|What the file is about|Most promising|Start with|The case for|The case against|Ask first):"
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
PRAISE = re.compile(r"\b(?:excellent|great|very good|strong performance|performs well|works well|reliable|accurate model|highly accurate|impressive|trustworthy)\b", re.I)
CLAIM = re.compile(r"\b(?:profitab\w*|popular\w*|(?:high|strong|in|great) demand|best[- ]?sell\w*|caused by|causes|leads? to)\b", re.I)      # conclusions the numbers alone cannot give
DENIAL = re.compile(r"\b(?:not|no|never|hardly|isn't|doesn't|cannot|can't|less|without|before)\b", re.I)


def _known(text: str, facts: list) -> bool:
    x, places = float(text.replace(",", "")), len(text.partition(".")[2])
    return any(abs(round(v * by, places) - x) < 1e-9 for v in facts for by in (1, 100, 0.01))


def _claims(sentence: str, facts: str) -> bool:
    found = CLAIM.search(sentence)
    return bool(found) and found[0].lower() not in facts.lower() and not DENIAL.search(sentence)


def read(answer: str, facts: str, all_well: bool) -> tuple[str, int]:
    """The answer without sentences that have a number or a business claim the facts do not have, or praise when all is not well. Also how many were removed.
    What follows the last of the three paragraphs is left out: small models repeat themselves or their instructions there."""
    known = [float(n.replace(",", "")) for n in NUMBER.findall(facts)]
    removed, out, seen, ended = 0, [], [], False
    for line in answer.replace("**", "").splitlines():
        lead = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line)
        body, keep = line[lead.end():] if lead else line.strip(), []
        if not body:
            continue
        head = re.match(HEADINGS, body)
        if ended and not lead or head and head[1] in seen:
            break
        if head:
            seen.append(head[1])
        ended = len(seen) == 3 and (ended or not head or len(body) > head.end())
        text = body[head.end():].strip() if head else body          # the heading stays when its first sentence is removed
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z“\"])", text):
            if any(not _known(n, known) for n in NUMBER.findall(s)) or (not all_well and PRAISE.search(s) and not DENIAL.search(s)) or _claims(s, facts):
                removed += 1
            elif s.strip():
                keep.append(s)
        if keep or head and not text:
            out.append(("- " if lead else "") + " ".join(([f"**{head[1]}:**"] if head else []) + keep))
    said = "\n\n".join(out)
    return ("" if len(re.sub(r"\*\*.*?\*\*", "", said).strip()) < 20 else said), removed


def num(x: float) -> str:
    """Readable: 32,050 and 0.0123, never 3.205e+04."""
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.4g}"


# ---- Facts about models without an answer to learn from ----------------------
def trust(silhouette: float | None) -> tuple[bool, str]:
    if silhouette is None:
        return False, "The groups are areas where rows lie close. Check that they make sense to someone who knows the field."
    if silhouette >= 0.5:
        return True, f"The groups are clearly separated (silhouette {silhouette:.2f})."
    if silhouette >= 0.25:
        return False, f"The groups overlap somewhat (silhouette {silhouette:.2f}), so rows near a border could belong to either."
    return False, f"The groups hardly stand apart (silhouette {silhouette:.2f}). Treat them as a rough division, not as real types."


def clusters(method: str, profile, names: dict, silhouette: float | None, advice: str = "") -> tuple[str, bool]:
    """Facts for the language model, and whether the groups are clear enough to be praised."""
    from src.cluster_names import in_words
    good, line = trust(silhouette)
    rows = profile.rows
    lines = [f"Result: {method} divided {rows.sum():,} rows into {len(profile.distance.index.drop('-1', errors='ignore'))} groups.", f"Verdict: {line}", "Groups:"]
    lines += [f"- {names.get(g, g)}: {n / rows.sum():.0%} of the rows." + (f" {in_words(profile, g, 3)}." if g != "-1" else " They fit in no group.") for g, n in rows.items() if g in profile.distance.index or g == "-1"]
    lines.append("Advice: " + (advice or "Give each group its own treatment only if someone who knows the field recognises it. Use the groups as labels and train a classifier on other columns to see what else sets them apart."))
    return "\n".join(lines), good


def anomalies(found: dict, features: list) -> str:
    top = found["top"].head(5)
    lines = [f"Result: {found['method']} marked {found['count']:,} of {found['rows']:,} rows as unusual, using {', '.join(map(str, features[:8]))}.",
             "Verdict: These are candidates to look at, not proven errors. " + ("They lie outside every dense area. The distance setting decides how many there are." if found["method"] == "DBSCAN" else "The share was chosen by the user, so the number of them says nothing."), "What marks them, most often first:"]
    lines += [f"- {reason}: {n:,} rows" for reason, n in found["reasons"].items()]
    lines += ["The most unusual rows:"] + [f"- {w}" for w in top["Why"]]
    lines.append("Advice: Look at the top rows first and find out whether each is an error, fraud or a real special case. Correct errors at the source. Do not delete rows only because they are unusual.")
    return "\n".join(lines)


def components(features: list, needed: dict, meaning: dict, ratio) -> tuple[str, bool]:
    few = needed[0.9] <= len(features) / 2
    lines = [f"Result: PCA on {len(features)} columns. {needed[0.8]} components keep 80% of the variation, {needed[0.9]} keep 90%.",
             "Verdict: " + ("The columns repeat each other, so a few components hold most of the information." if few else "The columns measure different things, so merging them loses information."), "Components:"]
    lines += [f"- {c}: {share:.0%} of the variation. High for rows with {meaning[c]}" for (c, share) in zip(meaning, ratio)]
    lines.append("Advice: " + (f"Use {needed[0.9]} components in a model if there are many columns, and give each component a name from the columns that pull it." if few else "Keep the original columns. They are easier to explain."))
    return "\n".join(lines), few


def _origin(name: str, schema: dict) -> tuple:
    """(column in the file, category) for a column the model saw. The model gets one column per category."""
    if name in schema:
        return name, None
    made = [c for c, i in schema.items() if i["kind"] == "category" and name.startswith(f"{c}_")]
    sure = [c for c in made if name[len(str(c)) + 1:] in map(str, schema[c].get("categories", []))]
    if not made:
        return name, None
    c = max(sure or made, key=lambda c: len(str(c)))
    value = name[len(str(c)) + 1:]
    return c, "rare values" if value == "infrequent_sklearn" else value


def drivers(importance: pd.DataFrame | None, target, schema: dict | None = None, most: int = 5) -> list:
    """What a trained model leans on, in words. With a direction when the model has one. The categories of a column count as one."""
    if importance is None or len(importance) == 0 or importance.columns[0] != "Feature":
        return []
    value = importance.columns[1]
    parts = pd.DataFrame([_origin(str(f), schema or {}) for f in importance.Feature], columns=["column", "category"]).assign(v=importance[value].to_numpy(float))
    if value == "Coefficient":
        out = []
        for column in parts.v.abs().groupby(parts.column).max().sort_values(ascending=False).head(most).index:
            p = parts[(parts.column == column) & (parts.v.abs() > 1e-9)].sort_values("v", ascending=False)
            ends = p.iloc[[0, -1]] if len(p) > 1 else p
            said = [f"{'' if r.category is None else f'“{r.category}” '}{'raises' if r.v > 0 else 'lowers'} {target}" for r in ends.itertuples()]
            if said:
                out.append(f"{column}{' ' if ends.category.isna().all() else ': '}{' and '.join(said)}")
        return out
    share = parts.v.clip(lower=0).groupby(parts.column).sum().sort_values(ascending=False)
    return [f"{c} ({v / share.sum():.0%} of the importance)" for c, v in share.head(most).items() if share.sum() > 0 and v / share.sum() >= 0.01]
