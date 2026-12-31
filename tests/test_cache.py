"""A change anywhere in the data gives new answers, also in tables above 50,000 rows where Streamlit only compares a sample."""
import dataclasses
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ui import business_page, facts, home_page, missing_page, prepare_page, quality_page
from src.ui.cache import cache_data, table_key

N = 60_000              # row 31,000 is not in the sample that Streamlit takes of a table this long


def table(n=N):
    r = np.random.default_rng(0)
    df = pd.DataFrame({"q": r.normal(100, 9, n), "w": r.choice(["north", "south", "east"], n), "e": r.integers(0, 50, n)})
    df.loc[31_000 % n, "q"] = np.nan
    return df


def said(x) -> str:
    """An answer written out in full; str() leaves out the middle of long tables."""
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.to_csv()
    if dataclasses.is_dataclass(x):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        x = list(x.items())
    return "|".join(map(said, x)) if isinstance(x, (list, tuple)) else repr(x)


def test_every_cache_in_the_app_compares_all_the_data():
    root = Path(__file__).parents[1]
    files = [root / "app.py", *(root / "src").rglob("*.py")]
    assert len(files) > 30
    direct = [f.name for f in files if f.name != "cache.py" and re.search(r"st\.cache_(data|resource)\s*\(|@st\.cache_(data|resource)\b", f.read_text(encoding="utf-8"))]
    assert direct == []


@pytest.mark.parametrize("answer", [
    quality_page._totals, quality_page.advice, quality_page._check, home_page.suggestions,
    lambda d: quality_page._summaries(d, 3), lambda d: quality_page._details(d["q"]), lambda d: quality_page._categories(d, ["w"]),
    lambda d: prepare_page._apply(d, False, (), ())["q"].isna().sum(), lambda d: business_page._cache(lambda x: x["q"].isna().sum())(d),
], ids=["totals", "advice", "check", "home", "summaries", "details", "categories", "types", "business"])
def test_one_filled_value_is_noticed(answer):
    before = table()
    after = before.fillna({"q": 9999.0})
    after.loc[31_000, "w"] = "west"
    assert said(answer(before)) == said(answer(before.copy()))
    assert said(answer(before)) != said(answer(after))


def test_filled_in_values_reach_the_next_step():
    df = table()
    prepare_page._carry_out(df, (), False)
    more = df.copy()
    more.loc[31_000, "q"] = 5555.0
    assert prepare_page._carry_out(more, (), False)[0].loc[31_000, "q"] == 5555.0


def test_an_answer_is_still_remembered():
    ran = []

    @cache_data(show_spinner=False)
    def rows(df):
        ran.append(1)
        return len(df)
    df = table()
    assert rows(df) == rows(df.copy()) == N and len(ran) == 1


CHANGES = {
    "one number": lambda d: d.assign(q=d.q.where(d.index != 31_000, 1.5)),
    "one text": lambda d: d.assign(w=d.w.where(d.index != 31_000, "x")),
    "column name": lambda d: d.rename(columns={"q": "Q"}),
    "column order": lambda d: d[["w", "q", "e"]],
    "row order": lambda d: d.iloc[::-1],
    "row labels": lambda d: d.set_axis(range(1, N + 1)),
    "type": lambda d: d.astype({"e": float}),
    "last row gone": lambda d: d.iloc[:-1],
}


@pytest.mark.parametrize("name", CHANGES)
def test_what_counts_as_a_change(name):
    assert table_key(table()) == table_key(table())
    assert table_key(table()) != table_key(CHANGES[name](table()))


def test_columns_with_the_same_values_are_told_apart_by_name():
    a = pd.Series(["2024-01-01", "2024-02-01"], name="ordered")
    assert facts.parsed(a).name == "ordered" and facts.parsed(a.rename("paid")).name == "paid"


def test_order_of_categories_counts():
    a = pd.Series(["low", "high"], dtype=pd.CategoricalDtype(["low", "high"], ordered=True))
    assert table_key(a) != table_key(a.cat.reorder_categories(["high", "low"]))


def test_the_kinds_of_values_that_look_alike_are_told_apart():
    kinds = [["1", "2"], [1, 2], [1.0, 2.0], [True, 2], ["1", None], ["1", ""], ["12", ""], ["1", "2 "], [None, "1"]]
    kinds = [pd.Series(k, dtype=object) for k in kinds] + [pd.Series([1, 2]), pd.Series([1, None], dtype="Int64"), pd.Series([1, 2], dtype="Int64"),
             pd.to_datetime(pd.Series(["2024-01-01", "2024-01-02"])), pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))]
    assert len({table_key(k) for k in kinds}) == len(kinds)
    assert all(table_key(k) == table_key(k.copy()) for k in kinds)


def test_part_of_a_table_and_labelled_rows():
    df = table(200)
    part = df[df.e > 20]
    assert table_key(part) == table_key(part.copy()) != table_key(part.reset_index(drop=True))
    labelled = df.set_index(["w", "e"])
    assert table_key(labelled) == table_key(labelled.copy()) != table_key(df.set_index(["e", "w"]))
    assert table_key(df.set_index(df.w.astype("category"))) == table_key(df.set_index(df.w.astype("category")))
    twice = pd.concat([df, df], axis=1)
    assert table_key(twice) == table_key(twice.copy())


def test_values_pandas_cannot_compare_are_handled():
    a, b = pd.DataFrame({"x": [[1], [2]]}), pd.DataFrame({"x": [[1], [3]]})
    assert table_key(a) == table_key(a.copy()) != table_key(b)
