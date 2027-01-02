"""
Statistics on one or more columns: description, the normal curve, confidence intervals, hypothesis tests, sample sizes
and regression. Each test returns the interval and the decision from the same calculation, so the two always agree.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.power import TTestIndPower, TTestPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint, proportion_effectsize

TAILS = {"Different from (two-sided)": "two", "Greater than": "greater", "Less than": "less"}
OK, WATCH = "✅ OK", "⚠️ Look at"


# ---------------------------------------------------------------- description

def describe(s: pd.Series) -> dict:
    v = s.dropna().astype(float)
    q1, q3 = v.quantile([0.25, 0.75])
    mode, sd, mean = v.mode(), float(v.std()), float(v.mean())
    return {"n": len(v), "missing": int(s.isna().sum()), "mean": mean, "median": float(v.median()),
            "mode": float(mode[0]) if len(mode) and len(mode) < v.nunique() else None, "modes": len(mode),
            "skew": float(v.skew()) if len(v) > 2 and sd else 0.0, "min": float(v.min()), "max": float(v.max()), "range": float(np.ptp(v)),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1), "sd": sd, "var": sd ** 2,
            "cv": sd / mean if mean > 0 and v.min() >= 0 else None,
            "outliers": int(((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).sum())}


def frequency(s: pd.Series, bins: int | None = None) -> pd.DataFrame:
    """Count, share and running share per value, or per equally wide interval when `bins` is given."""
    v = s.dropna()
    if bins:
        counts, edges = np.histogram(v.astype(float), bins)
        n = pd.Series(counts, [f"{a:,.6g} – {b:,.6g}" for a, b in zip(edges, edges[1:])])
    else:
        n = v.astype(str).value_counts()
    out = pd.DataFrame({"Value": n.index, "Count": n.to_numpy(), "Share": n.to_numpy() / max(1, n.sum())})
    return out.assign(Cumulative=out.Share.cumsum())


# ---------------------------------------------------------------- the normal curve

def normal_fit(s: pd.Series) -> dict:
    """How well a normal curve describes the column. `gap` = the largest error in a probability read from the curve."""
    v = np.sort(s.dropna().astype(float).to_numpy())
    mean, sd = v.mean(), v.std(ddof=1)
    below = stats.norm.cdf(v, mean, sd)
    n = len(v)
    first, last = np.searchsorted(v, v, "left") / n, np.searchsorted(v, v, "right") / n
    gap = float(max(np.abs(below - first).max(), np.abs(below - last).max()))
    rule = pd.DataFrame([{"Within": f"± {k} standard deviations", "From": mean - k * sd, "To": mean + k * sd,
                          "Normal distribution": 2 * stats.norm.cdf(k) - 1, "Your data": float((np.abs(v - mean) <= k * sd).mean())} for k in (1, 2, 3)])
    return {"mean": mean, "sd": sd, "n": n, "gap": gap, "rule": rule, "fits": gap < max(0.05, 1.0 / np.sqrt(n))}


def share_between(s: pd.Series, low=None, high=None) -> tuple:
    """(share by the normal curve, share actually counted) from low to high."""
    v = s.dropna().astype(float)
    low, high = -np.inf if low is None else low, np.inf if high is None else high
    curve = stats.norm(v.mean(), v.std())
    return float(max(0, curve.cdf(high) - curve.cdf(low))), float(v.between(low, high).mean())


def sample_means(s: pd.Series, size: int, times: int = 2000, seed: int = 0) -> np.ndarray:
    v = s.dropna().astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    out, left = [], times
    while left:                                  # in parts, so large samples do not fill the memory
        k = min(left, max(1, 2_000_000 // size))
        out.append(v[rng.integers(0, len(v), (k, size))].mean(axis=1))
        left -= k
    return np.concatenate(out)


# ---------------------------------------------------------------- tests

@dataclass
class Test:
    what: str                    # what the estimate is
    estimate: float
    se: float                    # under the null hypothesis
    null: float
    tail: str                    # two | greater | less
    level: float                 # confidence level
    dist: object                 # distribution of the test statistic when the null hypothesis holds
    stat: float
    name: str                    # t or z
    low: float
    high: float
    p: float
    n: str
    share: bool = False          # the estimate is a share, shown in per cent
    effect: tuple | None = None  # (name, value, word)
    checks: list = field(default_factory=list)       # (what, status, explanation)
    groups: pd.DataFrame | None = None

    @property
    def alpha(self) -> float:
        return 1 - self.level

    @property
    def found(self) -> bool:
        return self.p < self.alpha


def _p(dist, stat, tail) -> float:
    return float({"two": 2 * dist.sf(abs(stat)), "greater": dist.sf(stat), "less": dist.cdf(stat)}[tail])


def _word(value: float, limits: tuple) -> str:
    return ["trivial", "small", "medium", "large"][int(np.searchsorted(limits, abs(value), "right"))]


def _t(what, estimate, se, df, null, tail, level, n, **more) -> Test:
    if not se > 0:
        raise ValueError("All the values are equal, so there is no uncertainty to calculate.")
    dist = stats.t(df)
    stat = (estimate - null) / se
    reach = dist.ppf(1 - (1 - level) / (2 if tail == "two" else 1)) * se
    return Test(what, estimate, se, null, tail, level, dist, stat, "t", -np.inf if tail == "less" else estimate - reach,
                np.inf if tail == "greater" else estimate + reach, _p(dist, stat, tail), n, **more)


def _sample_checks(samples: dict, second=None) -> list:
    """What the t test needs: enough rows for the shape, and rows that do not depend on each other."""
    out = []
    for name, v in samples.items():
        v = np.asarray(v, float)
        skew = float(stats.skew(v)) if len(v) > 2 and np.ptp(v) else 0.0
        need = max(30 if len(v) < 30 and abs(skew) > 0.5 else 0, 25 * skew ** 2)        # Cochran's rule for skewed samples
        out.append((f"Enough rows: {name}", OK if len(v) >= need else WATCH,
                    f"{len(v):,} rows, skewness {skew:+.1f}." + ("" if len(v) >= need else f" Numbers this skewed need about {int(np.ceil(need)):,} rows.")))
        if len(v) >= 30 and np.ptp(v):
            near = float(np.corrcoef(v[:-1], v[1:])[0, 1]) if np.ptp(v[:-1]) and np.ptp(v[1:]) else 0.0
            if abs(near) > max(0.3, 2.6 / np.sqrt(len(v))):
                out.append((f"Independent rows: {name}", WATCH, f"Neighbouring rows resemble each other (correlation {near:.2f}). If the file is just sorted, that is fine. "
                            "If the same unit was measured several times, the uncertainty is larger than shown."))
    if second:
        label, p, alpha, same = second
        out.append((label, OK if same else WATCH, f"p = {show_p(p)}. " + ("Same conclusion without assumptions about the distribution." if same else
                    "Different conclusion from the t-test. It compares ranks, not means, so skewness or outliers may explain it.")))
    return out


def show_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


_ALT = {"two": "two-sided", "greater": "greater", "less": "less"}


def mean_test(values: pd.Series, null: float = 0.0, tail: str = "two", level: float = 0.95, what: str = "Mean") -> Test:
    v = values.dropna().astype(float)
    if len(v) < 3:
        raise ValueError("Needs at least 3 rows.")
    sd = v.std()
    t = _t(what, v.mean(), sd / np.sqrt(len(v)), len(v) - 1, null, tail, level, f"{len(v):,} rows")
    d = (v.mean() - null) / sd
    t.effect = ("Cohens d", float(d), _word(d, (0.2, 0.5, 0.8)))
    second, rest = None, v - null
    if (rest != 0).sum() >= 5:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(stats.wilcoxon(rest, alternative=_ALT[tail]).pvalue)
        second = ("Check: Wilcoxon test", p, t.alpha, (p < t.alpha) == t.found)
    t.checks = _sample_checks({what: v}, second)
    return t


def paired_test(a: pd.Series, b: pd.Series, null=0.0, tail="two", level=0.95) -> Test:
    both = pd.DataFrame({"a": a, "b": b}).dropna()
    return mean_test(both.a - both.b, null, tail, level, "Mean of the differences")


def two_means(a: pd.Series, b: pd.Series, names=("A", "B"), null=0.0, tail="two", level=0.95) -> Test:
    """Welch's test: the two groups may have different spread and size."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if min(len(a), len(b)) < 3:
        raise ValueError("Needs at least 3 rows in each group.")
    va, vb = a.var() / len(a), b.var() / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb else 1
    t = _t(f"Mean {names[0]} − mean {names[1]}", a.mean() - b.mean(), np.sqrt(va + vb), df, null, tail, level, f"{len(a):,} and {len(b):,} rows")
    d = (a.mean() - b.mean() - null) / np.sqrt((a.var() + b.var()) / 2)
    t.effect = ("Cohens d", float(d), _word(d, (0.2, 0.5, 0.8)))
    p = float(stats.mannwhitneyu(a - null, b, alternative=_ALT[tail]).pvalue)
    t.checks = _sample_checks({names[0]: a, names[1]: b}, ("Check: Mann-Whitney test", p, t.alpha, (p < t.alpha) == t.found))
    t.groups = group_table({names[0]: a, names[1]: b}, level)
    return t


def share_test(hits: int, n: int, null: float = 0.5, tail="two", level=0.95) -> Test:
    if not 0 < null < 1:
        raise ValueError("The share you compare with must be between 0 and 100%.")
    if n < 1:
        raise ValueError("No rows.")
    se, share = np.sqrt(null * (1 - null) / n), hits / n
    low, high = proportion_confint(hits, n, (1 - level) * (1 if tail == "two" else 2), "wilson")
    few = min(n * null, n * (1 - null)) < 10
    stat = (share - null) / se
    p = float(stats.binomtest(hits, n, null, _ALT[tail]).pvalue) if few else _p(stats.norm, stat, tail)
    h = proportion_effectsize(share, null)
    return Test("Share", share, se, null, tail, level, stats.norm(), stat, "z", 0.0 if tail == "less" else float(low),
                1.0 if tail == "greater" else float(high), p, f"{hits:,} of {n:,} rows", True, ("Cohens h", float(h), _word(h, (0.2, 0.5, 0.8))),
                [("Enough rows", WATCH if few else OK, "Few expected hits, so the p-value is calculated exactly (binomial)." if few else
                  "At least 10 expected hits and 10 misses.")])


def two_shares(k1: int, n1: int, k2: int, n2: int, names=("A", "B"), tail="two", level=0.95) -> Test:
    if min(n1, n2) < 1:
        raise ValueError("Both groups must have rows.")
    p1, p2, pool = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if not se > 0:
        raise ValueError("All rows in both groups have the same answer, so there is no difference to test.")
    alpha = (1 - level) * (1 if tail == "two" else 2)
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            low, high = confint_proportions_2indep(k1, n1, k2, n2, method="score", compare="diff", alpha=alpha, correction=False)
    except (ValueError, RuntimeError):
        low, high = np.nan, np.nan
    if not (np.isfinite(low) and np.isfinite(high)):
        low, high = confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff", alpha=alpha)
    few = min(n1, n2) * min(pool, 1 - pool) < 5
    stat = (p1 - p2) / se
    p = float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], _ALT[tail])[1]) if few else _p(stats.norm, stat, tail)
    h = proportion_effectsize(p1, p2)
    rows = []
    for name, k, n in ((names[0], k1, n1), (names[1], k2, n2)):
        a, b = proportion_confint(k, n, 1 - level, "wilson")
        rows.append({"Group": name, "Rows": n, "Mean": k / n, "From": a, "To": b})
    return Test(f"Share {names[0]} − share {names[1]}", p1 - p2, se, 0.0, tail, level, stats.norm(), stat, "z", -1.0 if tail == "less" else float(low),
                1.0 if tail == "greater" else float(high), p, f"{n1:,} and {n2:,} rows", True, ("Cohens h", float(h), _word(h, (0.2, 0.5, 0.8))),
                [("Enough rows", WATCH if few else OK, "Few expected hits, so the p-value is calculated exactly (Fisher)." if few else
                  "At least 5 expected hits and misses in each group.")], pd.DataFrame(rows))


def group_table(samples: dict, level: float = 0.95) -> pd.DataFrame:
    """Mean with confidence interval per group."""
    rows = []
    for name, v in samples.items():
        n, sd = len(v), v.std()
        reach = stats.t.ppf(1 - (1 - level) / 2, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        rows.append({"Group": str(name), "Rows": n, "Mean": v.mean(), "Median": v.median(), "Standard deviation": sd, "From": v.mean() - reach, "To": v.mean() + reach})
    return pd.DataFrame(rows)


def many_means(d: pd.DataFrame, group, value, level: float = 0.95) -> dict:
    """Three or more groups: Welch's analysis of variance, then every pair with Holm's correction."""
    d = d[[group, value]].dropna()
    samples = {k: v.astype(float) for k, v in d.groupby(group, observed=True)[value] if len(v) >= 3 and v.nunique() > 1}
    left_out = d[group].nunique() - len(samples)
    if len(samples) < 2:
        raise ValueError("Needs at least two groups with 3 rows and different values.")
    arrays = [v.to_numpy() for v in samples.values()]
    f = anova_oneway(arrays, use_var="unequal")
    every = np.concatenate(arrays)
    between = sum(len(a) * (a.mean() - every.mean()) ** 2 for a in arrays)
    eta = float(between / ((every - every.mean()) ** 2).sum())
    names, pairs = list(samples), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t = stats.ttest_ind(samples[a], samples[b], equal_var=False)
            pairs.append({"Par": f"{a} − {b}", "Difference": samples[a].mean() - samples[b].mean(), "p": float(t.pvalue)})
    pairs = pd.DataFrame(pairs)
    pairs["p adjusted"] = multipletests(pairs.p, method="holm")[1]
    pairs["Stands out"] = pairs["p adjusted"] < 1 - level
    rank = float(stats.kruskal(*arrays).pvalue)
    p = float(f.pvalue)
    return {"stat": float(f.statistic), "p": p, "eta": eta, "word": _word(eta, (0.01, 0.06, 0.14)), "found": p < 1 - level, "level": level,
            "groups": group_table(samples, level).sort_values("Mean", ascending=False, ignore_index=True), "left_out": left_out,
            "pairs": pairs.sort_values("p adjusted", ignore_index=True),
            "checks": _sample_checks(samples, ("Check: Kruskal-Wallis test", rank, 1 - level, (rank < 1 - level) == (p < 1 - level)))}


def association(a: pd.Series, b: pd.Series, level: float = 0.95) -> dict:
    """Chi-square test of two category columns. `more` = cells with more or fewer rows than chance gives, in standard deviations."""
    seen = pd.crosstab(a, b)
    if min(seen.shape) < 2:
        raise ValueError("Both columns must have at least two different values in the same rows.")
    chi, p, df, expected = stats.chi2_contingency(seen, correction=False)
    n = seen.to_numpy().sum()
    v = float(np.sqrt(chi / (n * (min(seen.shape) - 1))))
    row, col = seen.sum(axis=1).to_numpy()[:, None] / n, seen.sum(axis=0).to_numpy()[None, :] / n
    more = (seen - expected) / np.sqrt(expected * (1 - row) * (1 - col))
    low = float((expected < 5).mean())
    text = f"{low:.0%} of the cells expect fewer than 5 rows."
    checks = [("Enough rows in each cell", OK if low <= 0.2 else WATCH, text + ("" if low <= 0.2 else " Merge rare values before you trust the p-value."))]
    if low > 0.2 and seen.shape == (2, 2):
        p = float(stats.fisher_exact(seen)[1])
        checks[0] = ("Enough rows in each cell", WATCH, text + " The p-value is therefore calculated exactly (Fisher).")
    k = min(seen.shape) - 1
    return {"seen": seen, "expected": pd.DataFrame(expected, seen.index, seen.columns), "more": more, "stat": float(chi), "df": int(df), "p": float(p),
            "v": v, "word": _word(v * np.sqrt(k), (0.1, 0.3, 0.5)), "found": p < 1 - level, "level": level, "checks": checks, "n": int(n)}


# ---------------------------------------------------------------- how many rows are needed

def _whole_population(n: float, population: int | None) -> int:
    """A sample that is a large part of a known population needs fewer rows."""
    if population:
        n = min(population, n / (1 + (n - 1) / population))
    return int(np.ceil(n - 1e-9))


def rows_for_margin(margin: float, level: float, sd: float | None = None, share: float | None = None, population: int | None = None) -> int:
    """Rows needed for an estimate that is at most `margin` away, for a mean (sd) or a share."""
    if not margin > 0:
        raise ValueError("The margin of error must be above 0.")
    z = stats.norm.ppf(1 - (1 - level) / 2)
    n = z ** 2 * (share * (1 - share) if sd is None else sd ** 2) / margin ** 2
    if sd is not None and 1 < n < 1000:
        for _ in range(20):                        # the t distribution is wider in small samples
            n = max(2.0, (stats.t.ppf(1 - (1 - level) / 2, max(1.0, n - 1)) * sd / margin) ** 2)
    return max(2, _whole_population(n, population))


def rows_for_difference(difference: float, sd: float, level=0.95, power=0.8, groups: int = 2) -> int:
    """Rows needed (per group) to find a difference of this size with the given chance."""
    if not (difference and sd > 0):
        raise ValueError("The difference and the standard deviation must be above 0.")
    model, d = (TTestIndPower() if groups == 2 else TTestPower()), abs(difference) / sd
    if d < 0.01:
        d_n = (stats.norm.ppf(1 - (1 - level) / 2) + stats.norm.ppf(power)) ** 2 / d ** 2
        return int(np.ceil(d_n * (2 if groups == 2 else 1)))
    call = dict(alpha=1 - level, alternative="two-sided")
    chance = lambda n: float(model.power(d, n, **call) if groups == 1 else model.power(d, n, 1 - level, ratio=1))
    low, high = 2, 2
    while chance(high) < power:
        high *= 2
    while low < high:
        mid = (low + high) // 2
        low, high = (low, mid) if chance(mid) >= power else (mid + 1, high)
    return low


def power_curve(difference: float, sd: float, rows, level=0.95, groups: int = 2) -> np.ndarray:
    d = abs(difference) / sd
    if groups == 2:
        return np.array([TTestIndPower().power(d, n, 1 - level, ratio=1) for n in rows], float)
    return np.array([TTestPower().power(d, n, 1 - level) for n in rows], float)


# ---------------------------------------------------------------- regression

def regression(df: pd.DataFrame, y, xs: list, level: float = 0.95) -> dict:
    """Least squares with intercept. Text columns become 0/1 columns against their most common value."""
    d = df[[y, *xs]].replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        raise ValueError("No row has a value in all the chosen columns, so there is nothing to fit a line to.")
    parts, base = [], {}
    for x in xs:
        s = d[x]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            parts.append(s.astype(float).rename(x))
        else:
            counts = s.astype(str).value_counts()
            base[x] = counts.index[0]
            dummy = pd.DataFrame({f"{x} = {c}": (s.astype(str) == c).astype(float) for c in counts.index[1:]}, index=d.index)
            parts.append(dummy)
    X = pd.concat(parts, axis=1)
    X = X.loc[:, X.std() > 0]
    if X.empty:
        raise ValueError("The feature has the same value in every row.")
    if len(d) < X.shape[1] + 5:
        raise ValueError(f"{len(d)} complete rows are too few for {X.shape[1]} features.")
    q = np.linalg.qr(np.column_stack([np.ones(len(X)), (X - X.mean()) / X.std()]))[1]
    same = np.abs(np.diag(q))[1:] < 1e-8 * np.sqrt(len(X))
    dropped = [c for c, s in zip(X, same) if s]
    X = X.drop(columns=dropped)
    target = d[y].astype(float)
    if not target.std() > 0:
        raise ValueError("The target has the same value in every row.")
    fit = sm.OLS(target, sm.add_constant(X, has_constant="add")).fit()
    uneven = float(stats.spearmanr(fit.fittedvalues, fit.resid.abs())[0]) if np.ptp(fit.fittedvalues) > 0 else 0.0
    robust = abs(uneven) >= 0.2 and fit.rsquared < 1 - 1e-9
    use = fit.get_robustcov_results("HC3", use_t=True) if robust else fit
    span = np.asarray(use.conf_int(1 - level))
    table = pd.DataFrame({"Term": ["Intercept", *X], "Coefficient": np.asarray(use.params), "From": span[:, 0], "To": span[:, 1],
                          "Standard error": np.asarray(use.bse), "p": np.asarray(use.pvalues)})
    h = np.clip(fit.get_influence().hat_matrix_diag, 0, 1 - 1e-9)
    r2_new = 1 - float(((fit.resid / (1 - h)) ** 2).sum() / ((target - target.mean()) ** 2).sum())
    return {"fit": fit, "X": X, "y": target, "target": y, "xs": xs, "base": base, "dropped": dropped, "table": table, "robust": robust, "level": level,
            "r2": float(fit.rsquared), "r2_adj": float(fit.rsquared_adj), "r2_new": r2_new, "error": float(np.sqrt(fit.mse_resid)),
            "f": float(np.squeeze(use.fvalue)), "p": float(np.squeeze(use.f_pvalue)), "n": len(d), "left_out": len(df) - len(d),
            "r": float(np.corrcoef(X.iloc[:, 0], target)[0, 1]) if X.shape[1] == 1 else None}


def equation(r: dict) -> str:
    b = r["fit"].params
    return f"{r['target']} = {b['const']:,.4g}" + "".join(f" {'+' if b[c] >= 0 else '−'} {abs(b[c]):,.4g} × {c}" for c in r["X"])


def predict(r: dict, values: dict) -> dict:
    """The expected mean and the interval for one new row. `outside` = columns beyond the data the line was fitted on."""
    row, outside = {}, []
    for c in r["X"]:
        x = next((x for x in r["base"] if c.startswith(f"{x} = ")), None) if c not in values else None
        row[c] = float(c == f"{x} = {values[x]}") if x is not None else float(values[c])
        if x is None and not r["X"][c].min() <= row[c] <= r["X"][c].max():
            outside.append(c)
    new = pd.DataFrame([row])
    new.insert(0, "const", 1.0)
    out = r["fit"].get_prediction(new).summary_frame(alpha=1 - r["level"]).iloc[0]
    return {"value": float(out["mean"]), "mean": (float(out["mean_ci_lower"]), float(out["mean_ci_upper"])),
            "row": (float(out["obs_ci_lower"]), float(out["obs_ci_upper"])), "outside": outside}


# ---------------------------------------------------------------- suggestions from the values

def similar_pair(df: pd.DataFrame, nums: list) -> tuple:
    """The two columns most likely to be the same thing measured twice: same size of number, and they rise and fall together."""
    best, pair = 0.0, tuple(nums[:2])
    use = df[nums[:10]].head(20000).astype(float)
    for i, a in enumerate(use):
        for b in list(use)[i + 1:]:
            d = use[[a, b]].dropna()
            if len(d) < 5 or not (d.std() > 0).all():
                continue
            size = d.abs().median().sort_values()
            near = size.iloc[0] / size.iloc[1] if size.iloc[1] else 0.0
            overlap = min(d[a].quantile(0.9), d[b].quantile(0.9)) - max(d[a].quantile(0.1), d[b].quantile(0.1))
            score = near * max(0.0, d[a].corr(d[b])) if overlap > 0 else 0.0
            if score > best:
                best, pair = score, (a, b)
    return pair
