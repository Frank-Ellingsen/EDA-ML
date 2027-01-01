# Best Suited Analysis Implementation Plan

> **For agentic workers:** implement task by task with superpowers:executing-plans. Execution method: native, in session.

**Goal:** The start page names, ranks and explains the types of analysis that suit the open file.

**Architecture:** `src/suited.py` turns measurements into ranked fits and has no Streamlit code. It reuses what `src/scan.py` has
measured, through a new field `Step.measured`, so nothing heavy runs twice. `src/ui/suited_box.py` draws the box.

**Tech Stack:** Python, pandas, scikit-learn, statsmodels, Streamlit, pytest with AppTest.

**Spec:** docs/superpowers/specs/2027-01-01-best-suited-analysis-design.md

## Global Constraints
- Judged from values, never from column or file names. No language model.
- At most three types shown; A/B testing never above "possible"; no model for files under 50 rows (a series needs 12 periods).
- To rate a prediction, one small forest and one linear model are tested on at most 2,000 rows. Nothing is saved.
- New buttons and widgets have hover help. English on screen.

## Review Focus
- Several rows per date: they are combined before the series is judged.
- Dates scattered without a rhythm: no forecasting.
- A column that gives the answer away: left out before the rating.
- A target with gaps or very rare classes: no crash.
- Another file opened after a target was picked: the old choice is gone.

## Tasks
- [x] **1. Measurements and ranking.** `suited.rank(df, steps, targets, numbers, dates, budget, texts, target=None) -> Advice(fits, unsuited, warning, target, choices)`;
  `Fit(kind, level, why, start, page, goal)`. Tests in `tests/test_suited.py`, one generated file per type with odd column names, noise, tiny files and the review focus.
- [x] **2. The box on the start page.** `suited_box.render(df, table, steps)`, above the path; the button opens the page with the choices filled in; the
  column to predict can be changed. App tests: the box, the button, the picker, and a change of file.
- [x] **3. Check.** The sample files, the time it takes, the full test suite, README.
