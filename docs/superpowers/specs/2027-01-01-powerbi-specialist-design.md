# Power BI specialist

**Status:** approved 2027-01-01

## Why
Download measures, scripts, data and a data model, and go straight to making the report.

## What
A page under Deliver that makes a zip with a Power BI project (PBIP, with the model as TMDL): a fact table, one dimension per category with the columns that follow from it, a date table, relationships and measures. Also the data as Parquet (CSV if wanted), the measures as text, two Python scripts for data, and a guide with suggested visuals.

## Rules
- Everything is judged from the values, never from column names.
- Variance = actual − budget, so overspend is positive. Budget after the last reported day is left out.
- A running total is read on the last reported day, and never summed over time. Codes are not summed.
- Values that Power BI sees as the same key (case, spaces at the end) do not make a dimension.

## Approaches
1. **Parquet files and PBIP (chosen).** Keeps types, needs no driver, and works with Git.
2. DuckDB or SQLite as the source: needs a driver on every machine that refreshes.
3. CSV only: no types, and the model must be made by hand.

## Not included
Finished report pages: the guide suggests visuals. Python visuals, since Microsoft is retiring them.

## Check
The model is read with Microsoft's own TMDL parser during development. The first refresh must be tried in Power BI Desktop.
