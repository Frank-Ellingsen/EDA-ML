"""Interactive time charts: the Time Profile tab in PART I and the line chart in PART II."""
import pandas as pd
import streamlit as st

from src import time_profile as tp
from src import viz_interactive as vi

AUTO = "auto"
ROLLING, EXPONENTIAL, SINGLE = "Rolling mean", "Exponential smoothing", "One value per period"
MAX_COLUMNS = 6
_METHOD_HELP = ("Year-to-date amounts (hiå., HIA, YTD) must not be added across months. "
                "'Last value' takes the last amount per account line in each period and then adds the lines up.")


@st.cache_data(show_spinner=False, max_entries=8)
def _parsed(dates: pd.Series) -> pd.Series:
    """Reading text dates takes seconds on long files, so it is done once per column."""
    return tp.parse_dates(dates)


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df, through = tp.hide_unreported(df)
    if through is not None:
        st.caption(f"Actuals and variances after {through:%d %b %Y} are not reported yet and are left out.")
    return df


def _line_picker(df: pd.DataFrame, exclude: list, key: str) -> list:
    options = [c for c in df.columns if c not in exclude]
    return st.multiselect("Columns that identify one account line", options,
                          default=[c for c in tp.guess_line_columns(df) if c in options], key=key,
                          help="Used by 'Last value': the last amount is taken per line before the lines are added up.")


def _frequency(box, dates: pd.Series, key: str) -> str:
    options = list(tp.FREQUENCIES)
    return box.selectbox("Period", options, index=options.index(tp.suggest_frequency(dates)), key=key)


def _incomplete_note(ends: tuple, freq: str):
    which = " and ".join(w for w, cut in zip(("first", "last"), ends) if cut)
    if which:
        st.caption(f"The data does not cover the whole {which} {freq.lower()}, so amounts there may be too low.")


def _table(data: pd.DataFrame, key: str):
    with st.expander("Show the numbers"):
        st.dataframe(data.rename_axis("Period"))
        st.download_button("Download CSV", data.rename_axis("Period").to_csv().encode("utf-8-sig"), "time_chart.csv",
                           "text/csv", key=key)


def render_profile(df: pd.DataFrame, num_cols: list):
    st.subheader("4. Time Profile (Trend, Gaps & Unusual Points)")
    dates = tp.date_columns(df)
    if not dates or not num_cols:
        st.info("A time profile needs a column with dates and at least one numeric column. "
                + ("No date column was found in this dataset." if not dates else "No numeric column was found."))
        return

    a, b, c, d = st.columns([1, 2, 1, 1])
    date_col = a.selectbox("Date column", dates, key="tp_date")
    values = [n for n in num_cols if n != date_col]
    if not values:
        st.info("No numeric column besides the date column.")
        return
    chosen = b.multiselect("Numeric columns", values, default=values[:1], max_selections=MAX_COLUMNS,
                           key="tp_values_" + "|".join(map(str, values)))
    parsed = _parsed(df[date_col])
    df = df.copy()
    df[date_col] = parsed
    base = tp.detect_granularity(parsed)
    options, best = tp.longer_periods(base, parsed), tp.suggest_frequency(parsed)
    period = c.selectbox("Period", options, index=options.index(best) if best in options else 0,
                         key=f"tp_freq_{date_col}_{base}",
                         help=f"The data has one step per {base.lower()}. A longer period sets the length of the smoothing.")
    how = d.selectbox("Combine rows by", [AUTO, *tp.METHODS], key="tp_how", help=_METHOD_HELP,
                      format_func=lambda m: "Automatic" if m == AUTO else tp.METHODS[m])
    mode = ROLLING
    if period != base:
        mode = st.radio("Show the longer period as", [ROLLING, EXPONENTIAL, SINGLE], horizontal=True, key="tp_mode",
                        help=f"Rolling mean keeps every {base.lower()} and adds rolling(window).mean(). "
                             "Exponential smoothing uses ewm(span=window).mean(), which gives recent values more "
                             "weight and reacts faster. "
                             "One value per period combines the rows instead.")
    freq = period if mode == SINGLE else base
    if not chosen:
        st.info("Choose at least one numeric column.")
        return
    methods = {v: tp.suggest_method(v) if how == AUTO else how for v in chosen}
    lines = _line_picker(df, [date_col, *chosen], "tp_lines") if "last" in methods.values() else []

    df = _prepare(df)
    series = {}
    for v in chosen:
        try:
            series[v] = tp.aggregate(df, date_col, v, freq, methods[v], lines=lines).iloc[:, 0]
        except ValueError as e:
            st.warning(str(e))
    if not series:
        return
    weekdays_only = next(iter(series.values())).index.freqstr == "B"
    window = tp.rolling_window(base, period, weekdays_only) if freq != period else 1
    smoother = tp.exponential_mean if mode == EXPONENTIAL else tp.rolling_mean
    rolled = smoother(pd.DataFrame(series), window) if window > 1 else None
    trend = {v: tp.local_trend(s) if rolled is None else rolled[v] for v, s in series.items()}
    odd = {v: tp.unusual_points(s, tp.day_length(freq)) for v, s in series.items()}
    gaps = {v: tp.count_gaps(s) for v, s in series.items()}

    m = st.columns([1.6, 1.6, 1, 1.1, 1.1, 1.4])
    m[5].metric("Detected granularity", base)
    m[0].metric("First date", f"{parsed.min():%d %b %Y}")
    m[1].metric("Last date", f"{parsed.max():%d %b %Y}")
    m[2].metric("Periods", f"{len(next(iter(series.values()))):,}")
    m[3].metric("Missing periods", f"{max(gaps.values()):,}",
                help="Periods without a value. With several columns: the column with the most.")
    m[4].metric("Unusual points", f"{sum(int(u.sum()) for u in odd.values()):,}",
                help="More than 3 robust standard deviations from the local trend (median of 7 periods). "
                     "Needs at least 8 periods. The first and last period cannot be judged. Data within a day is compared "
                     "with the same time on the days around it, with 5 deviations as the limit.")
    if parsed.isna().any():
        st.warning(f"{int(parsed.isna().sum()):,} rows have no valid date in '{date_col}' and are left out.")

    ends = tp.incomplete_ends(parsed, freq)
    if len(series) == 1:
        name, s = next(iter(series.items()))
        title = tp.movement(s, name, ends)
    else:
        title = f"{len(series)} columns over time, each on its own scale"
    how_text = ", ".join(dict.fromkeys(tp.METHODS[methods[v]].lower() for v in series))
    label = f"{period} {mode.lower()}" if window > 1 else None
    formula = f"ewm(span={window}).mean()" if mode == EXPONENTIAL else f"rolling({window}).mean()"
    subtitle = f"{how_text} per {freq.lower()} · " + (f"{formula} · " if window > 1 else "") + "shaded = no data"
    st.plotly_chart(vi.profile_figure(series, trend, odd, title, subtitle, freq, label),
                    theme=None, key="tp_chart")
    _incomplete_note(ends, freq)
    data = pd.DataFrame(series)
    _table(data if rolled is None else data.join(rolled.add_suffix(f" · {label}")), "tp_csv")


def render_trend(df: pd.DataFrame, group_cols: list, value: str):
    known = tp.date_columns(df)
    dates = [c for c in group_cols if c in known]
    if not dates:
        st.info("A line shows development over time, and none of the GroupBy columns contains dates. "
                + (f"Add {' or '.join(f'**{c}**' for c in known[:3])} to the GroupBy columns, or use the bar chart to "
                   "compare groups." if known else "Use the bar chart to compare groups."))
        return
    date_col, groups = dates[0], [c for c in group_cols if c != dates[0]]
    if value == date_col:
        st.info("Choose another numeric column than the date column.")
        return

    a, b, c, d = st.columns(4)
    df = df.copy()
    df[date_col] = _parsed(df[date_col])
    freq = _frequency(a, df[date_col], f"tr_freq_{date_col}")
    methods = list(tp.METHODS)
    how = b.selectbox("Combine rows by", methods, index=methods.index(tp.suggest_method(value)), key=f"tr_how_{value}",
                      format_func=tp.METHODS.get, help=_METHOD_HELP)
    view = c.selectbox("Show as", tp.VIEWS, key="tr_view")
    window = d.number_input("Rolling average (periods)", 1, 60, 1, key="tr_window", help="1 = no rolling average")
    layout = st.radio("Groups as", ["Lines in one chart", "Small panels"], horizontal=True, key="tr_layout") if groups else None
    lines = _line_picker(df, [value, date_col, *groups], "tr_lines") if how == "last" else []

    df = _prepare(df)
    try:
        wide = tp.by_size(tp.aggregate(df, date_col, value, freq, how, groups, lines), how)
    except ValueError as e:
        st.warning(str(e))
        return
    n = wide.shape[1]
    largest = wide.columns[0]
    data, skipped = tp.transform(wide, view)
    if skipped:
        st.warning(f"{len(skipped)} of {n} series cannot be shown as '{view}' because they start at or stay at zero, "
                   f"are negative or have too few periods: {', '.join(skipped[:5])}{' …' if len(skipped) > 5 else ''}")
    if data.empty or data.isna().all().all():
        return
    smooth = tp.rolling_mean(data, int(window)) if window > 1 else None

    ends = tp.incomplete_ends(df[date_col], freq)
    title = (f"{largest} is the largest group by {value}" if groups else
             tp.movement(wide.iloc[:, 0], value, ends))
    subtitle = f"{tp.METHODS[how]} per {freq.lower()}" + ("" if view == tp.VIEWS[0] else f" · {view}")
    if window > 1:
        subtitle += f" · {int(window)}-period rolling average"
    panels = layout == "Small panels"
    if groups:
        limit = vi.MAX_PANELS if panels else vi.MAX_LINES
        subtitle += f" · {min(limit, data.shape[1])} of {n} groups, largest first" + ("" if panels else ", top 3 in colour")
    draw = vi.panels_figure if panels else vi.trend_figure
    st.plotly_chart(draw(data, smooth, title, subtitle, freq, view), theme=None, key="tr_chart")
    _incomplete_note(ends, freq)
    _table(data, "tr_csv")
