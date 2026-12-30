# Friendly English UI Implementation Plan

> **For agentic workers:** implement task by task with superpowers:executing-plans. Execution method: native, in session.

**Goal:** An all-English app with a purpose-based sidebar menu, a start page, and hover explanations on menus, buttons and terms.

**Architecture:** One module, `src/ui/navigation.py`, owns the menu. `app.py` routes on its page names. Hover texts stay in
`src/glossary.py`. Text is translated with one old-to-new mapping applied to exact string constants in all files, so keys
that are shared between files (glossary terms, table columns) change together.

**Tech Stack:** Python, Streamlit 1.68, pytest with AppTest.

**Spec:** `docs/superpowers/specs/2026-12-30-friendly-english-ui-design.md`

## Global Constraints
- No change to calculations, features or stored data formats. Variance = actual - budget, overspend positive.
- Norwegian questions, column names, values, dates and number formats still work.
- No column names are hardcoded; behaviour is inferred from values.

## Review Focus
- No dataset selected: Home, AI assistant and Glossary still open, the other pages say what to do.
- Changing page and back: choices made in the page are not lost more than before.
- A question in Norwegian to the assistant finds the same pages as before.
- A dataset without numbers, or without dates: Home does not suggest forecasting or models.
- Records saved earlier with Norwegian status values in the registry can still be read.

### Task 1: English text everywhere
**Files:** all of `app.py`, `src/`, `tests/`; test: `tests/test_language.py`
- [ ] `test_no_norwegian_on_screen`: scan string constants with `ast`, fail on Norwegian words, with an explicit allow list
- [ ] Translate; keep words that are matched against data or questions; keep Norwegian names as glossary aliases
- [ ] Full suite passes

### Task 2: Menu
**Files:** create `src/ui/navigation.py`; modify `app.py`; test: `tests/test_navigation.py`
**Produces:** `MENU: dict[group, dict[page, (icon, help)]]`, `PAGES: list[str]`, `menu() -> str`, `go(page: str) -> None`; state key `page`
- [ ] Tests: each page has a hover text under 260 characters; each opens; clicking a menu button changes the page
- [ ] Replace the radio row and route on page names

### Task 3: Start page and glossary page
**Files:** create `src/ui/home_page.py`; modify `src/ui/assistant_page.py`; test: `tests/test_navigation.py`
**Produces:** `home_page.suggestions(df) -> list[(page, reason)]`, `home_page.render(df, name)`
- [ ] Tests: missing values suggest Data quality; dates and measures suggest Forecasting; no dates does not
- [ ] Home, Glossary and AI assistant open without a dataset

### Task 4: Hover and intro texts
**Files:** `src/glossary.py`, `src/ui/lazy_tabs.py`, all pages; test: `tests/test_tooltips.py`
- [ ] Extend the test to `button`, `download_button` and `form_submit_button`, and to one intro line per tab
- [ ] Column headings with glossary terms get their explanation; rarely used settings go in "More options"

### Task 5: Check in the running app
- [ ] Full suite, then screenshots of Home and several pages; README describes the new menu
