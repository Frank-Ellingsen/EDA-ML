# Time-aware line charts in Part I and Part II

Status: approved 2026-12-29.

**Why:** spot trends, gaps and deviating groups early, before forecasting in Part V. Today Part I has no time
chart, and Part II plots dates as evenly spaced text with "date | group" labels in one zigzag line.

**Goals**
- Part I: "Time Profile" tab. Pick a date and one or more numeric columns; see the trend, missing periods and
  unusual points, plus first date, last date and number of gaps.
- Part II: "Line Trend Chart" uses a real time axis whenever a grouping column is a date.
  - Day, week, month, quarter or year; sum, mean or last value.
  - One line per group: top 3 in colour, the rest grey, or small panels on a shared scale.
  - Optional rolling average, index (start = 100) or % change.
- Year-to-date columns ("hiå.", "HIA", "YTD") default to last value, taken per account line before adding up.
- Missing periods are breaks in the line, never zero. Text columns that contain dates are recognised.
- Without a date column, the line option explains why and suggests bars.

**Non-goals:** Part V, existing colours and title style, bar charts, the aggregation table.

**Approaches**
1. Interactive Plotly (chosen by the user): hover, zoom, toggle lines. Looks slightly different from the other charts.
2. Static Matplotlib: consistent and easy to paste, but 250 daily points stay hard to read.

**How (builder's calls)**
- Calculation in `src/time_profile.py` (pandas only, testable), Plotly figures in `src/viz_interactive.py`, using the
  colours from `src/viz_style.py`. UI in `src/ui/time_charts.py`; `app.py` only calls it.
- Plotly is already in `requirements.txt`; no new dependency.
- Unusual point = more than 3 robust standard deviations (MAD) from a centred rolling median.
