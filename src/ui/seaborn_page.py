"""Explore data: every seaborn chart on the open file."""
import io

import streamlit as st

from src import chart_finder as cf
from src import seaborn_gallery as sg
from src.glossary import tip
from src.ui import facts
from src.ui.cache import cache_data


@cache_data(show_spinner="Drawing ...", max_entries=32)
def _drawn(df, name: str, chosen: dict, hue: str | None) -> tuple:
    """(picture, code, notes). Kept as a picture, since a figure cannot be shared between browser tabs."""
    plot = next(p for p in sg.PLOTS if p.name == name)
    data, args, notes = sg.prepare(df, plot, chosen, hue)
    out = io.BytesIO()
    sg.draw(plot, data, args).savefig(out, format="png", dpi=150, bbox_inches="tight")
    return out.getvalue(), sg.code(plot, args, data, chosen), notes


def render(df) -> None:
    st.subheader("6. Seaborn charts", help=tip("H: 6. Seaborn charts"))
    roles = cf.column_roles(df)
    group = st.radio("Kind of chart", list(sg.GROUPS), horizontal=True, key="sb_group", help=tip("sb_group"))
    st.markdown(f"*{sg.GROUPS[group]}*")
    plots = [p for p in sg.PLOTS if p.group == group]
    lacks = {p.name: sg.missing(p, roles) for p in plots}
    fits = {p.name: p for p in plots if not lacks[p.name]}
    if len(fits) < len(plots):
        with st.expander(f"{len(plots) - len(fits)} of {len(plots)} charts do not fit this file"):
            for name, what in lacks.items():
                if what:
                    st.markdown(f"- **{name}** needs {' and '.join(what)}")
    if not fits:
        st.info("None of these charts fit the file. Try another kind.")
        return
    plot = fits[st.radio("Chart", list(fits), horizontal=True, key=f"sb_chart_{group}", help=tip("sb_chart"))]
    good, bad = st.columns(2)
    good.markdown(f"✅ **Use it:** {plot.use}")
    bad.markdown(f"⚠️ **Avoid it:** {plot.avoid}")
    chosen, boxes = {}, st.columns(len(plot.needs) + plot.hue)
    for box, role in zip(boxes, plot.needs):
        options = [c for c in roles[role] if c not in chosen.values()]
        if not options:
            st.info(f"No column is left for “{sg.LABEL[role]}”. Choose another column in the other fields.")
            return
        chosen[role] = box.selectbox(sg.LABEL[role], options, key=f"sb_{role}_{plot.func}", help=tip("sb_column"))
    if plot.func in ("pairplot", "clustermap"):
        chosen["nums"] = [c for c in roles["num"] if c not in chosen.values()]
    hue = boxes[-1].selectbox("Colour by", [None, *roles["cat"]], format_func=lambda c: "Nothing" if c is None else str(c), key=f"sb_hue_{plot.func}", help=tip("sb_hue")) if plot.hue else None
    if "date" in chosen:
        df = df.assign(**{chosen["date"]: facts.parsed(df[chosen["date"]])})
    used = list(dict.fromkeys([*[v for k, v in chosen.items() if k != "nums"], *chosen.get("nums", []), *([hue] if hue else [])]))
    try:
        picture, code, notes = _drawn(df[used], plot.name, chosen, hue)
    except ValueError as e:
        st.info(f"This chart cannot be drawn with these choices. {e}")
        return
    st.image(picture, width="stretch" if plot.func != "jointplot" else 620, alt=f"{plot.name} of {', '.join(map(str, used[:4]))}")
    if notes:
        st.caption("In this chart " + "; ".join(notes) + ".")
    st.download_button("Download PNG", picture, f"{plot.func}.png", "image/png", key="btn_sb_png", on_click="ignore", help=tip("btn_sb_png"))
    with st.expander("The Python code"):
        st.code(code, language="python")
        if notes:
            st.caption("The code draws all the rows and all the categories. The app has made the changes that are listed below the chart.")
