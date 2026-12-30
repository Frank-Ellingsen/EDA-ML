# Sources

Third-party material used for chart design and methods. Kept locally, not in the repository. Explanations in the app are written in our own words.

| Document | Author | Used for |
|---|---|---|
| Visual Vocabulary (poster), ft.com/vocabulary | Financial Times, CC BY-SA 4.0 | Choice of chart by purpose, fan chart, slope, bump |
| 60 Ways to Visualize Time | Andy Kriebel, andykriebel.com | Time charts in `src/viz_time.py`; numbers in the code refer to this list |
| Statistics for Data Analysis | Maven Analytics | Topics in Statistics (`src/stats_tests.py`) |
| Data Science in Python: Data Prep & EDA, Regression, Classification, Unsupervised Learning | Maven Analytics | Workflow, quality checks, model checks, trend and season regression |
| Natural Language Processing in Python | Maven Analytics | Text classification and similar texts |
| Python Foundations, Python Data Visualization, Intro to Neural Networks and Deep Learning | Maven Analytics | Background reading for the assistant |
| Power BI, DAX, Excel, SQL, data storytelling and business analysis courses, with practice datasets | Maven Analytics | Topics in Connect files, Business analysis and Report (`src/data_model.py`, `src/business.py`, `src/report.py`). The datasets were used for local testing only |

The AI assistant and the Courses page read documents from local folders. Neither the documents nor the search index built from them are in the repository.
