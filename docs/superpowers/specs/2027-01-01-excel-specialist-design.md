# Excel specialist

**Status:** approved 2027-01-01

## Why
The prepared data should be easy to take on in Excel, with PivotTables, the Analysis ToolPak, Python in Excel and Copilot.

## What
A page under Deliver that makes one workbook from the prepared data: Start here, Data (one clean table), Visuals (Excel charts chosen by the visual expert), Summary (live formulas), ToolPak (numbers only, no gaps, exact ranges), Python (code to paste) and Copilot (questions).

## Rules
- Everything is judged from the values, never from column names.
- Variance = actual − budget. Overspend is positive and red.
- A running total is read on the last reported day. A month without accounts does not count as zero.
- Formulas are written with their values, so the file also reads right in viewers that do not calculate.
- Where a formula could count wrong (wildcards, names that only differ in case), values are written instead, and the sheet says so.
- Bars start at zero. An average needs five rows when there are groups that have them.

## Approaches
1. **xlsxwriter (chosen).** Native charts, tables and formulas, and no Excel needed on the server.
2. openpyxl: already installed, but weaker charts.
3. Driving Excel itself: only works where Excel is installed.

## Limits
1,048,576 rows. No PivotTables or slicers, since they must be made in Excel. Python in Excel needs a plan that has it, and the code must be pasted. Copilot needs a licence and a file in OneDrive or SharePoint. Both run in Microsoft's cloud, and the workbook says so.
