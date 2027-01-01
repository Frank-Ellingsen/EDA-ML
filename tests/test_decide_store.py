from datetime import date

import pytest

from src import decide as de
from src import decide_store as st


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("EDA_ML_HOME", str(tmp_path))


STORY = de.Story(de.GROUPS, "v", "One group is behind.", "", "", "", "", [])
ACTION = de.Action("Lift s", "…", de.TESTED, "…", gain=2.0, low=1.0, high=3.0)


def test_a_decision_comes_back_with_what_was_expected_and_what_happened():
    assert st.log().empty and st.due().empty
    n = st.save("a.csv", STORY, ACTION, st.ACCEPTED, follow_up=date(2026, 1, 1))
    m = st.save("a.csv", STORY, ACTION, st.REJECTED, "No people for it")
    assert (n, m) == (1, 2) and st.due(date(2026, 2, 1)).id.tolist() == [1] and st.due(date(2025, 12, 1)).empty
    st.follow_up(1, 2.5, "Went well")
    d = st.log().set_index("id")
    assert d.happened[1] == 2.5 and d.hit[1] == "As expected" and d.expected[1] == 2.0 and st.due(date(2026, 2, 1)).empty
    st.follow_up(1, 9.0)
    assert st.log().set_index("id").hit[1] == "Outside the range"


def test_a_change_or_a_no_needs_a_reason():
    for choice in (st.CHANGED, st.REJECTED):
        with pytest.raises(ValueError, match="why"):
            st.save("a.csv", STORY, ACTION, choice, "  ")
    with pytest.raises(ValueError, match="no decision"):
        st.follow_up(7, 1.0)
    with pytest.raises(ValueError):
        st.follow_up(1, None, "")
