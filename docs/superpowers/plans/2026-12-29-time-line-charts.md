# Time-aware line charts - implementation plan

**Goal:** real time axis and gap handling in Part I and Part II.
**Spec:** `docs/superpowers/specs/2026-12-29-time-line-charts-design.md`
**Environment:** `.venv` (Python 3.11, pinned versions). No new dependencies.

1. `src/time_profile.py` + `tests/test_time_profile.py`: find and parse dates, aggregate per period, transform, flag
   unusual points. Pandas only.
2. `src/viz_interactive.py`: Plotly figures in the colours of `viz_style`: `profile_figure`, `trend_figure`,
   `panels_figure`.
3. `src/ui/time_charts.py`, `app.py`: "Time Profile" tab in Part I, line option in Part II. App tests in
   `tests/test_time_charts_app.py`.
4. README and chart guide; run all tests; look at the result in a browser.

**Review focus (each has a test)**
- A group with data only in some periods: lone points must still be visible.
- Year-to-date actuals after the last reported month are stored as 0: show nothing, not a drop to zero.
- Data without weekends: weekends are not gaps.
- Percent columns: averaged, never summed.
- Index with a zero or negative start value: left out with a message.
