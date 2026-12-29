# Chart Finder in Part II

Status: approved 2026-12-29.

**Why:** the sidebar guide only names chart types. The user should find the right chart for their own data.

**What:** a "Chart Finder" tab in Part II. Pick a purpose, see which charts fit the dataset (the others are listed with
the reason), choose columns, and see the chart drawn on the data with when to use and avoid it. PNG download. The sidebar
guide becomes a short pointer.

**Approaches:** draw on the user's data (chosen) · illustrated reference (quicker, but does not help choose).

**Limits:** no maps (no geographic data), no dual axes (suggest links that are not there), bars instead of pie and donut.
Texts are written for this app; the FT poster and "60 Ways to Visualize Time" are not in the repository. Numbers such as
"Time 07" refer to the latter.

**How:** `src/chart_finder.py` (catalogue, column roles, drawing), `src/ui/chart_finder_page.py` (controls). Existing
builders in `viz_style` and `viz_time` are reused. Only the open tab draws the finder.
