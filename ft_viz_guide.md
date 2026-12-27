# Visual Vocabulary & Data Visualization Guide (FT-Style)

This skill provides precise rules for choosing, styling, and rendering data visualizations in Python (Matplotlib, Seaborn, Plotly) based on the Financial Times Visual Vocabulary chart selection framework.

---

## 1. Chart Selection Framework by Analytical Objective

Before writing visualization code, determine the primary analytical relationship in the data:

### A. Deviation
*Use when emphasizing positive or negative variation from a fixed baseline, benchmark, or zero line.*
- **Diverging Bar Chart**: Ideal for comparing positive and negative sentiment or financial budget variances.
- **Spine Chart**: Splits two bars per category to show balance against a central baseline.
- **Two-Point Band / Surplus-Deficit**: Highlights shaded areas between two line series when one exceeds the other.

### B. Correlation
*Use when showing relationships or associations between two or more continuous variables.*
- **Scatter Plot**: Standard method for displaying bivariate numerical distributions (e.g., predicted vs. actual values).
- **Connected Scatter Plot**: Plots two variables over time to show trajectory and loops.
- **Bubble Chart**: Adds a third numeric variable represented by marker area/size.
- **XY Heatmap / Binning Grid**: Displays density when dealing with overplotted scatter points.

### C. Ranking
*Use when ordering items by magnitude to highlight relative positions or top/bottom performers.*
- **Ordered Horizontal Bar Chart**: The primary choice for categorical rankings (ensures readable text labels).
- **Lollipop Chart**: Clean alternative to bar charts that reduces visual ink.
- **Slope Graph**: Compares rank changes between two distinct time periods or conditions.
- **Bump Chart**: Tracks ordinal rank shifts across multiple continuous time intervals.

### D. Distribution
*Use when illustrating the shape, spread, center, and skewness of numeric data.*
- **Histogram**: Binned frequency distribution for continuous numeric fields.
- **Box Plot**: Highlights summary statistics (min, Q1, median, Q3, max) and explicit outliers.
- **Violin Plot**: Combines a mirrored kernel density estimate (KDE) with box-plot range metrics.
- **Cumulative Density Curve**: Shows cumulative percentages to assess percentile thresholds.

### E. Change Over Time (Time Series)
*Use when showing trends, cycles, and temporal progression.*
- **Line Plot**: Standard plot for continuous time series data with time on the horizontal X-axis.
- **Area Chart**: Emphasizes cumulative totals over time (use stacked area with care).
- **Candlestick Plot**: Standard financial chart showing open, high, low, and close values per period.
- **Calendar Heatmap**: Shows daily/weekly recurring temporal patterns in a grid.
- **ACF / PACF Autocorrelation Bar**: Plots correlation across historical lags to detect seasonal periods.

**Budget and forecast charts (`src/viz_time.py`)**, red = overspend:

| Question | Chart |
|---|---|
| Are we on track this year? | Cumulative vs budget, fan chart for the year-end forecast |
| When and how much over budget? | Surplus/deficit band (`positive_is_good=False`), variance columns, bar-in-bar |
| Who deviates? | Connected dot plot, bump chart, slope graph |
| Overview of all units | Sparkline table, small multiples (common scale) |
| Daily or weekday pattern? | Calendar heatmap, cycle plot |

### F. Magnitude & Comparison
*Use when comparing discrete quantitative values across categories.*
- **Column / Bar Chart**: Classic choice starting at a zero baseline for honest magnitude comparisons.
- **Paired / Grouped Bar Chart**: Compares sub-groups across categorical dimensions.
- **Radar / Spider Chart**: Compares multivariate performance profiles across normalized axes.

### G. Part-to-Whole
*Use when demonstrating how individual components contribute to a total aggregate.*
- **Stacked Bar Chart**: Compares total magnitude while showing category sub-breakdowns.
- **Waterfall Chart**: Displays sequential positive and negative contributions leading to a net total.
- **Treemap**: Hierarchical nested rectangles for complex multi-level part-to-whole structures.

### H. Spatial & Flow
*Use when visualizing movement, processes, or geographic distribution.*
- **Sankey Diagram**: Shows flow quantities and transfers between multi-stage nodes.
- **Choropleth Map**: Colors spatial regions according to statistical metric values.

---

## 2. Professional Visualization Standards

1. **Zero Baseline Integrity**:
   - Column and bar charts measuring absolute magnitude MUST start at 0 to avoid distorting proportions.
   - Line charts showing trends may crop the Y-axis range, provided the axis is clearly labeled.

2. **Color Palette & Theme Rules**:
   - Use a maximum of **3 to 4 colors** per chart.
   - Use semantic coloring:
     - **Primary Data**: Navy `#1f77b4` or Teal `#008080`
     - **Positive / Pass**: Green `#5cb85c`
     - **Negative / Alert / Outlier**: Red `#d9534f`
     - **Warning / Neutral**: Yellow/Orange `#f0ad4e`
     - **Reference / Ideal Line**: Dashed Gray `#7f7f7f` or Black `#000000`

3. **Typography & Clean Layout**:
   - **Titles**: Bold, left-aligned, informative title stating the key takeaway.
   - **Subtitles**: Concise context outlining metrics, units, and date range.
   - **Gridlines**: Subtle horizontal gridlines only (`alpha=0.3`, `linestyle='--'`). Remove top and right chart spines (`sns.despine()`).
   - **Direct Labeling**: When possible, place labels directly near data lines/bars instead of using distant legends.

---

## 3. Python Implementation Snippet (Matplotlib / Seaborn)

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set professional theme
sns.set_theme(style="whitegrid", font="sans-serif")
fig, ax = plt.subplots(figsize=(8, 5))

# Plot data
sns.barplot(data=df, x="Accuracy", y="Model", color="#008080", ax=ax)

# Clean spines and gridlines
sns.despine(top=True, right=True, left=False, bottom=False)
ax.grid(True, axis='x', linestyle='--', alpha=0.5)

# Direct data annotations
for p in ax.patches:
    width = p.get_width()
    ax.annotate(f"{width:.3f}", 
                (width, p.get_y() + p.get_height() / 2.),
                ha='left', va='center', xytext=(5, 0), textcoords='offset points',
                fontsize=10, fontweight='bold')

# Hierarchy formatting
ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight='bold', pad=15, loc='left')
ax.set_xlabel("Accuracy Score", fontsize=11)
ax.set_ylabel("Classifier Algorithm", fontsize=11)
plt.tight_layout()