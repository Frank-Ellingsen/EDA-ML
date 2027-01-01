"""One message per chart: the title is the finding, one colour marks it, and no legend is needed."""
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import pytest

from src import decide as de
from src import story_charts as sc
from tests.test_decide import made, story


@pytest.fixture(scope="module")
def stories():
    out = {}
    for kind, d in made().items():
        out[kind] = story(d, kind, dict(de.offered(d))[kind])
    return out


def strong(fig) -> set:
    """Colours that are not grey, among bars, lines and areas."""
    found = set()
    for ax in fig.axes:
        for c in [p.get_facecolor() for p in ax.patches] + [x.get_color() for x in ax.lines]:
            r, g, b = mc.to_rgb(c)
            if max(r, g, b) - min(r, g, b) > 0.12:
                found.add(mc.to_hex(c))
    return found


@pytest.mark.parametrize("kind", list(de.KINDS))
def test_one_message_per_chart(stories, kind):
    fig = sc.draw(stories[kind])
    assert fig._suptitle.get_text().replace("\n", " ") == stories[kind].point
    assert len(strong(fig)) == 1 and not any(ax.get_legend() for ax in fig.axes)
    assert sc.draw(stories[kind], explain=False) is not None
    plt.close("all")


def test_bars_are_sorted_and_the_reasons_behind_a_budget_are_shown(stories):
    fig = sc.reasons(stories[de.BUDGET])
    w = [p.get_width() for p in fig.axes[0].patches]
    assert w == sorted(w, reverse=True) and strong(fig) == {sc.OVER}
    assert sc.reasons(stories[de.SERIES]) is None
    w = [p.get_width() for p in sc.draw(stories[de.GROUPS]).axes[0].patches]
    assert w == sorted(w)
    plt.close("all")
