# Visual expert in Chart Finder

**Status:** approved 2027-01-01

## Why
Chart Finder is a catalogue. The user must already know the purpose and the chart. An expert starts from the question and the data.

## What
A box at the top of Explore data → Chart Finder.
- A question in free words gives up to three charts, best first, with purpose, columns and the reason, and what to avoid.
- Without a question it suggests the three charts that tell most about the open file.
- One click draws the chart with the columns filled in. Everything can still be changed.
- A check of the chosen chart: too many categories, too few rows, a sum that misleads.
- New charts: diverging stacked bar, column + line, Marimekko, and a diverging bar against a target (actual − budget, overspend positive).

## Constraints
- Fixed rules choose the charts. The local model only helps to read the question, and can never suggest a chart that does not fit the file.
- Columns are chosen from their values. A column is only picked by name when the question names it.
- The rules are written in our own words, with credit to the FT Visual Vocabulary (CC BY-SA 4.0). The PDF stays out of Git.

## Approaches
1. **Rules on the question and the data (chosen).** Repeatable, quick, explains itself.
2. A language model chooses. Slow here, and can suggest charts that do not fit.
3. A poster to look things up in. Does not help with the user's own data.

## Not included
Maps (no geographic data). Judging a chart uploaded as a picture (needs a vision model).
