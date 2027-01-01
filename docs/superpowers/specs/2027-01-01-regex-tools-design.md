# Regex tools

**Status:** approved 2027-01-01

## Why
Text and files often need cleaning, or have parts that should be columns. Online regex testers mean sending the text to someone else.

## What
A page under Prepare. Text comes from pasting, from uploaded files (text, PDF, CSV, Excel, Parquet) or from the open file.
- **Test:** matches marked in the text, a table of matches and groups, and each part of the pattern in plain words.
- **Clean:** several steps in order (replace, keep only the matches, keep or remove lines), with before and after. Steps can be saved and used again.
- **Extract:** one row per match, or new columns next to each row. Download as CSV or Excel, or use it in the whole app.

## Rules
- Nothing leaves the machine. The user's own file is never changed.
- A pattern that would never end is stopped after five seconds, with advice.
- Text in the result is always escaped, so it cannot run as code.
- A column where nothing is found keeps its type, and empty cells stay empty.

## Approaches
1. **The `regex` library (chosen).** Same patterns as Python, and it has a time limit. Already installed through NLTK.
2. `re`: no time limit, so one bad pattern can hang the app.
3. Linking to an online tester: sends the text out.
