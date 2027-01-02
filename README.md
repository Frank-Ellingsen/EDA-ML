# ⚡ Enterprise Data Profiling & Exploratory Analysis Suite

A Streamlit app that takes a data file from quality check to finished report: exploration, business analysis, statistics, forecasting, machine learning and a local AI assistant. Rest the pointer on a menu choice, button or term to see what it means.

**[▶ Try the data profile in your browser](https://frank-ellingsen.github.io/EDA-ML/)** · [Portfolio](https://frank-ellingsen.github.io/)

[![The data profile with synthetic sample data: key figures and quality per column](docs/dataprofil.png)](https://frank-ellingsen.github.io/EDA-ML/)

The demo is a light version (`app/index.html`) for CSV files, in English with a button for Norwegian ([open it in Norwegian](https://frank-ellingsen.github.io/EDA-ML/?lang=nb)). The file is read in the browser and is not sent anywhere. Machine learning, forecasts and monitoring need the Streamlit app, which runs locally.

![Year-end forecast against budget from the Streamlit app, simulated figures](docs/arsprognose.png)

*Year-end forecast from the Streamlit app, made with simulated ERP figures.*

## 🧭 The menu

| Group | Page | What it does |
|---|---|---|
| | Home | Scans a new file at once and suggests a path to what it can tell, with what was measured. The local AI assistant can explain the path |
| Prepare | Connect files | Reads several files (CSV, Excel with several sheets, Parquet, SQLite), finds keys and links from the values, and joins them without changing the number of rows. SQL on all tables, and DAX measures with a calendar table for Power BI |
| | Data quality | A summary card per column (missing, distinct, histogram or most common values), all statistics for the column you pick, and totals for missing cells and duplicate rows. Missing values with advice on whether to delete or impute, and boxes to tick to carry it out or to fill in another way (mean, median, mode, min, max, forward, backward, interpolation, zero or your own value), every category with its count, outliers, odd spellings, one column at a time, columns against each other, and a time profile. The best data type per column, and rare categories gathered under a name you choose. Numbers turned into intervals (equal number of rows, equal width, natural breaks or your own limits) as a new column. A pivot table with the rows, columns, values and aggregations you pick, which the whole app can use. Quality report as Markdown |
| | Documents | PDF pages and images (PNG, JPG, TIFF, WebP, BMP, GIF) as pictures, with small pages to click on and the text beside the page. Find a word and see it marked on the page. Save a page as PNG, or use the text in the rest of the app, one row per page. Says which pages are scanned and have no text. Works without a file |
| | Regex tools | Find, clean and pull out text with patterns, from pasted text, files (text, PDF, CSV, Excel) or the open file. Ready-made patterns, marked matches, each part explained, cleaning in several steps that can be saved, and groups as columns. Runs on this machine |
| Explore | Dashboard | Key figures and charts chosen from the values in the open file, with filters for period and groups. Click a bar to filter the rest. Every figure and chart can be changed, added or removed, and the layout is kept for the next file with the same columns. With budget and actual it shows variance = actual − budget. Downloads as one HTML file that works offline |
| | Explore data | Grouping and totals, PyGWalker, YData Profiling and Sweetviz, budget variance, Isolation Forest, Benford's law, preparation for models, SQL with DuckDB, a chart finder, and every seaborn chart with its Python code |
| | Maps | Points from latitude and longitude or Norwegian UTM, countries from names or codes, and areas from a map file (GeoJSON, GeoPackage, KML, Shapefile) joined by code or by where the points lie. Per km², with a legend, a table and GeoJSON out. Made with GeoPandas and pydeck. No map is fetched from the internet unless you turn on the street map |
| | Business analysis | Key figures against the previous period, last year and budget. What moved the figure: by group, by driver (customers × purchases × amount) and as price, volume and mix. The parts add up exactly to the change. ABC, customer segments (RFM), repeat purchases by cohort, basket and funnel |
| | Statistics | Describe a column, probability, samples, confidence intervals and tests, sample size, and regression. You pick the question; the app picks the test, checks the assumptions and explains the answer, step by step if you want. A calculator does the same from typed numbers, and each result comes with its Excel formula |
| | A/B testing | Plan the size of a test, check that it can be trusted, and read the result with intervals, risk and a verdict. Handles several variants and measures, several rows per person, ratios and an earlier measurement (CUPED). Shows the change day by day with an interval that allows daily looks, and per segment. Also works from typed numbers |
| Model | ML workflow | Eight steps from a question to a model in use. You set the goal and what is good enough; the app follows what you do, points to the next step and fills in the choices |
| | Machine learning | Classification, regression and clustering. Neural networks in five lessons where every number can be seen, and a fair test of whether a network beats simpler models on your file. A check before training stops leaks, IDs and too few rows. Feature selection and PCA are learned inside the model. Grid search finds the best settings for every model that has any, for categories and numbers, and says whether the gain is more than chance. After training the app says how good the model is, tests improvements with cross-validation, and the local AI assistant interprets the result. It also shows where the model is wrong. K-Means, hierarchical clustering and DBSCAN are compared on your data; unusual rows are found with Isolation Forest, Local Outlier Factor or DBSCAN and judged by you; groups can be seen in 3D and used as labels for a classifier. Each cluster gets a name from its own averages; the local AI assistant can suggest better ones, and you can change them |
| | Forecasting | Year-end forecast from budget and actual. SARIMAX, Prophet and regression with trend and season are compared on the same test period and in backtesting |
| | Text analysis | Common words, mood, topics, text classification and similar texts |
| | Recommenders | Suggests items for each person from ratings or purchases, with similar items or matrix factorisation, and says whether that beats plain averages. Finds items that are alike from their text, lists and numbers |
| | Optimization | The best plan within your limits, solved with HiGHS through SciPy. A Solver workspace with the objective, variables, constraints and engine in cards, nine common problems to start from, and reports for the answer, sensitivity, what-if and simulation with uncertain numbers. Linear programming in eight lessons where you type your own decisions, goal and limits, and the mathematics and the chart follow. Simulation of a working day, waiting lines and chance. The charts answer when the pointer rests on them. Curves for the best volume and price, and how solvers work. Budgets, lowest cost and best margin. Staffing per period with overtime, hired help and a queue, which activities to speed up, and jobs placed on days or people. Projects within a capital limit, with the chance of going over the money when costs are uncertain and a plan that is safe enough, and return against risk (CVaR). Shows bottlenecks, what one more unit is worth, and scenarios. Saved in DuckDB, with Excel and Power BI files. Works without a file |
| | Financial modeling | Income statement, cash flow and balance sheet month by month, from your own assumptions about sales, costs, investments and when customers pay. Shows when the cash is lowest and why profit and cash differ, which number matters most, how much each can change, and scenarios. Saved in SQLite, or as an Excel workbook with live formulas and checks. Reads the assumptions from a workbook you have, works out ratios from a company's statements, and reviews a workbook for typed-over formulas, broken rows, hidden numbers and failed checks. Exercises for sales forecasts, payment and equipment, and nine events followed through the three statements. Works without a file |
| | Kaggle | From `train.csv` and `test.csv` to a checked submission file. Simple models first, then XGBoost and LightGBM, all tested on the same folds. Searches, downloads and submits with your own Kaggle key if you have one, tunes with Optuna, explains with SHAP, and keeps a log of what helped. Works without a key on files you add yourself |
| Deliver | Decide | From the open file to a recommended action, told as a story: the point, what happened, why, what comes, and what you can do. Who to act on first and where to stop, what a change is expected to give, what must change to end on budget, when a goal is reached, and which groups or themes to work on. Each action says what it may give, the risk, and whether it rests on a calculation, a test, a model or only a pattern. Charts with one message each. The local AI assistant can argue for and against, but cannot add actions. Decisions are logged in DuckDB and compared with what happened |
| | Report | Main message, key figures, findings and actions that you can edit. Exports to one HTML file or PowerPoint |
| | Excel specialist | One workbook from the prepared data: a clean table, native charts chosen for the file, a summary with live formulas (variance = actual − budget), ready ranges for the Analysis ToolPak, code for Python in Excel and questions for Copilot |
| | Power BI specialist | A Power BI project (PBIP with TMDL) from the prepared data: fact table, dimensions, date table, relationships and DAX measures, Parquet files, Python scripts for Power Query, and suggested visuals |
| | Monitoring | Approve models, score new files, measure drift, and read the audit trail |
| Learn | Courses | Your own course folder: read the lessons, practise with hints and comments, ask with sources, and open the course data in the app |
| Help | AI assistant | Answers questions about the open file and about your own PDFs, with page references. Runs on this machine with Ollama, or as a fast chat with Claude or Gemini when you choose one and have a key. The chat writes SQL and DuckDB calculates, so numbers never come from the model. It gets the names and types of the columns, and no values unless you turn that on |
| | Glossary | Short explanations of the terms in the app |

Settings you rarely need are under **More options** on each page.

## 🔍 Unknown data

The app needs no particular column names. `src/infer.py` reads the values and suggests

- dates, years, and code or ID columns
- whether a number should be summed, averaged or read as the latest value (year to date)
- which columns are budget and actual, which together make one line, and when the actuals end

The name is used only when the values fit several readings, such as "price" or "%". The suggestion is shown with its reason, and everything can be changed. If the values cannot settle it, the number is summed, so check the suggestion for prices and rates.

Norwegian files work as before: column names, dates and numbers such as `1 234,50` are understood. Variance = actual − budget, so an overspend is positive.

## 🤖 The assistant

Runs locally with [Ollama](https://ollama.com); nothing is sent out. Numbers are calculated by DuckDB. The model only writes the query, which is shown. Without Ollama, search and the glossary still work. You can ask in English or Norwegian, and the answers are in English.

It reads PDFs in `knowledge base/`. Add more folders with the environment variable `EDA_ML_KNOWLEDGE` (separated by `;` on Windows).

## 🎓 Courses

Point the page at a folder with one folder per course, or subjects with course folders in them. The app works out the rest from structure and content: copies are shown once, and exercises are matched with their solutions, also when the names say nothing.

- **Practise:** hints come one step at a time: where to read, a nudge in words, the functions needed, and the outline of the code. Then you can get comments on your own attempt. The solution is shown only when you ask for it.
- **Read-only:** nothing in the folder is changed, and no code is run, neither the course's nor yours. A data file is copied to `data/uploads/` before it is opened.
- **Limits:** Power BI files are only listed. Workbooks over 8 MB and data files over 200 MB must be opened in their own program. A small language model can be wrong about code.

## 🚀 Quick start

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\Activate.ps1
python src/create_test_data.py   # optional test data
streamlit run app.py
```

The app opens at `http://localhost:8501`. Run the tests with `python -m pytest`.

## 📡 Models in use

Train and save a model under **Machine learning**, approve it under **Monitoring**, and use it on new files in the app or from the command line:

```powershell
python -m src.cli train data/income_model_ready.csv --target salstat --name income
python -m src.cli approve <model-id> --by "Controller" --comment "Checked against test data"
python -m src.cli score new_data.csv --model income --key row_id --out result.csv
python -m src.cli add-actuals <run-id> actuals.csv --key row_id --value salstat
python -m src.cli monitor --model income
python -m src.cli forecast data/simulated_erp_oppvekst_2026.csv
python -m src.cli verify-audit
```

Exit codes: `0` = OK, `1` = error, `2` = warning about drift or accuracy. That makes the commands suitable for Windows Task Scheduler.

- **Same answer every time:** a row gets the same result whatever other rows are in the file. If a column is missing, the run stops.
- **Log:** each run is saved with user, time, model and a checksum of the file. The input rows are not saved, only row ID and result.
- **Audit trail:** events cannot be changed or deleted in the database without breaking the chain. Keep the latest checksum somewhere else, and events removed from the end are found too (`verify-audit --expect <checksum>`).
- **Year-end forecast:** three simple methods are tried on earlier months, and the one with the lowest error is used. The interval is a guide and does not allow for season.
- **Streamlit Cloud:** the disk is temporary, so the register and log disappear on restart. Run locally when you need the log.

## 📁 Project structure

| File | Content |
|---|---|
| `app.py`, `src/ui/` | The pages. `navigation.py` holds the menu and its hover texts, `home_page.py` the start page |
| `src/suited.py` | Which types of analysis suit the open file, best first, and why. Judged from the values, never from names |
| `src/nlp_engine.py`, `src/text_models.py`, `src/mood.py` | Text: word counts, sentiment (VADER), topics, classification, and search by mood or content |
| `src/chart_finder.py`, `src/visual_expert.py` | Charts by purpose on your own data, and the expert that chooses among them (groups from the FT Visual Vocabulary, CC BY-SA 4.0) |
| `src/glossary.py` | All explanations: terms, settings, buttons, tabs and column headings |
| `src/reader.py`, `src/sheet_tables.py`, `src/data_pipeline.py`, `src/infer.py` | Reads CSV, Excel (also `.xlsm`; macros are never run) and Parquet, and works out the encoding, separator, sheet, header row, which table to read when a sheet has several, and what the columns are |
| `src/quality.py`, `src/missing.py`, `src/prepare.py`, `src/analytics.py`, `src/automated_eda.py` | Quality checks, variance, anomalies, Benford's law and automatic reports |
| `src/docview.py` | Documents: draws PDF pages and images, marks words and reads the text |
| `src/regex_tools.py` | Patterns, cleaning, extraction and saved steps |
| `src/excel_book.py` | The Excel workbook: table, charts, formulas, ToolPak ranges and code |
| `src/powerbi_project.py` | The Power BI project: star schema, TMDL, measures and scripts |
| `src/data_model.py`, `src/business.py`, `src/report.py` | Connect files, Business analysis and Report |
| `src/stats_tests.py`, `src/stats_learn.py`, `src/model_checks.py` | Statistics and checks of model assumptions |
| `src/dashboard.py`, `src/viz_dashboard.py` | Dashboard: what to show, and the charts |
| `src/tuning.py` | Grid search: ranges that follow the data, and the comparison with standard settings |
| `src/ab_test.py`, `src/recommend.py` | A/B tests and recommenders |
| `src/forecasting.py`, `src/prophet_model.py`, `src/trend_season.py` | Forecasts |
| `src/model_pipeline.py`, `src/registry.py`, `src/monitoring.py`, `src/service.py`, `src/cli.py` | Training, model register (SQLite), monitoring and the command line |
| `src/courses.py` | Courses: finds courses, exercises and solutions, and makes the hints |
| `src/decide.py`, `src/story_charts.py`, `src/decide_store.py` | Decide: the stories and actions, charts with one message, and the decision log |
| `src/neural.py` | Neural networks: a small network for the lessons, and the comparison with simpler models |
| `src/seaborn_gallery.py` | Every seaborn chart on the open file, with the code |
| `src/geo.py`, `src/world.geojson` | Maps: finds places in the values, joins with areas, and draws. Country borders from Natural Earth (public domain) |
| `src/optimize.py`, `src/optimize_models.py`, `src/optimize_lessons.py`, `src/optimize_store.py`, `src/optimize_export.py`, `src/optimize_risk.py`, `src/optimize_assign.py`, `src/optimize_curve.py`, `src/optimize_solvers.py`, `src/optimize_cases.py`, `src/optimize_uncertain.py`, `src/simulate.py`, `src/viz_optimize.py` | Optimization: the solver, the models for budgets, projects and portfolios, the lessons, uncertain costs, jobs, curves, how solvers work, ready use cases, uncertain numbers, simulation, charts with hover, saving in DuckDB, and the Excel and Power BI files |
| `src/finmodel.py`, `src/finmodel_excel.py`, `src/finmodel_read.py`, `src/finmodel_review.py`, `src/finmodel_store.py`, `src/viz_finmodel.py` | Financial modeling: the three statements and what-if, the Excel file with formulas, reading assumptions and company statements, the review of a workbook, saving in SQLite, and the charts |
| `src/chat.py`, `src/keys.py` | The chat with Claude and Gemini, what is sent, and keys from the environment or `.env` |
| `src/eda_creditcard.py` | First analysis of a file with a rare outcome, such as fraud: quality, amounts, time, tests for every column and a fixed split, as one HTML report. Run `python -m src.eda_creditcard` |
| `src/rare_model.py` | Baseline models for a rare outcome: logistic regression, with class weights, and a random forest. The alarm limit is chosen from what the mistakes cost. Run `python -m src.rare_model` |
| `src/simulate_invoices.py` | Made-up invoices with known errors from the simulated ERP file, to test the models on text, dates and codes |
| `src/kaggle.py`, `src/kaggle_api.py`, `src/kaggle_log.py` | Kaggle: the models, tuning and explanation, the connection to kaggle.com, and the log (SQLite) |
| `src/text_models.py`, `src/assistant.py` | Text analysis and the assistant |
| `src/viz_*.py`, `src/chart_finder.py` | Charts |
| `app/index.html` | The browser demo, published to GitHub Pages on push |

Data goes in `data/` (cache in `data/cache/`), generated reports in `outputs/` and `reports/`.

## 🗂️ Data sources

- `simulated_erp_oppvekst_2026.csv`: simulated ERP extract for a children and education department.
- `creditcard.csv`: not in the repository (150 MB). Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group) and put it in `data/`. Used by `src/eda_creditcard.py` and `src/rare_model.py`.
- `credit_train_clean.csv`: prepared from the Kaggle dataset [Credit score classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (parisrohan). The columns `Name` and `SSN` are removed.

## 📐 Chart standard (FT Visual Vocabulary)

The charts follow `ft_viz_guide.md`:

| Purpose | Chart in the app | Builder |
|---|---|---|
| Deviation | Budget variance (diverging bars, waterfall), skewness and kurtosis, coefficients | `diverging_barh`, `waterfall_chart`, `severity_barh_pair` |
| Correlation | Correlation matrix, scatter/hexbin, actual against predicted | `correlation_heatmap`, `scatter_relationship`, `actual_vs_predicted` |
| Ranking | Category counts, totals, feature importance, model leaderboard | `ranked_barh` |
| Distribution | Histogram, box, violin, ECDF, grouped box/violin | `distribution_plot`, `grouped_distribution` |
| Change over time | Time series, decomposition, ACF/PACF, forecasts and backtesting | `time_series_line`, `decomposition_plot`, `autocorrelation_bars`, `dated_forecast`, `backtest_chart` |
| Change over time, interactive | Time profile, lines per group and small panels | `viz_interactive.py` |
| Budget over time | Year-end forecast, cumulative, variance per month, calendar, weekday pattern, ranking | `viz_time.py` |
| Magnitude | Benford's law (observed against expected), PCA explained variance | `column_chart` |

Rules: bars start at zero, at most four colours with fixed meanings (teal/navy = data, green = positive, red = negative/variance, orange = warning, grey dashed = reference), a bold left-aligned title that states the main point with a grey subtitle, light grid on the value axis only, and direct labels rather than legends.
