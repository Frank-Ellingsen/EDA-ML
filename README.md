# ⚡ Enterprise Data Profiling & Exploratory Analysis Suite

Streamlit-applikasjon for datakvalitetskontroll (QA), eksplorativ dataanalyse (EDA), variansanalyse, anomalisøk, maskinlæring, NLP og tidsserieprognoser — med fokus på finans- og økonomistyringsdata (budsjett vs. regnskap, ERP-uttrekk).

## 📁 Prosjektstruktur

```
app.py                   Entrypoint: sidebar (datasett/opplasting/cache) + valg av arbeidsfase
views/
  context.py             Cachet datainnlesing (st.cache_data) og kolonnetype-deteksjon → AppContext
  part1_qa.py            PART I   Data QA & Profiling
  part2_eda.py           PART II  Exploratory Data Analysis
  part3_ml.py            PART III Machine Learning Suite
  part4_nlp.py           PART IV  Natural Language Processing
  part5_timeseries.py    PART V   Time Series & Forecasting
src/
  data_pipeline.py       Innlesing av CSV/Excel/Parquet (auto-detekterer ; , tab og UTF-8/BOM),
                         norske tallformater, deduplisering, Parquet-cache i data/cache/
  analytics.py           Variansanalyse, Isolation Forest, Benford's Law, QA-rapport (.md / .pdf)
  automated_eda.py       YData Profiling- og Sweetviz-rapporter (med sampling på store datasett)
  feature_engineering.py Beregnede kolonner, kurvetransformasjoner, datofeatures, gruppeaggregater
  machine_learning.py    Klassifikasjon, regresjon, K-Means/DBSCAN/PCA, prediksjon, AutoML-leaderboard
  nlp_engine.py          DTM (Count/TF-IDF), leksikonbasert sentiment, NMF topic modeling
  time_series.py         ADF, sesongdekomponering, ACF/PACF, uni-/multivariat SARIMAX
  create_test_data.py    Genererer syntetiske demodata i data/
data/                    Demodatasett (versjonert) + cache/ (ignorert)
outputs/                 Genererte HTML-rapporter (ignorert)
```

## 🚀 Hurtigstart

Prosjektet krever **Python 3.11** (pandas 2.1 / numpy 1.26 har ikke wheels for 3.13+).

```powershell
conda env create -f environment.yml
conda activate eda-ml
```

Alternativt uten Conda:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Generer syntetiske testdata (valgfritt — filene ligger allerede i `data/`):

```powershell
python -m src.create_test_data
```

Start appen (åpnes på `http://localhost:8501`):

```powershell
streamlit run app.py
```

## ⚙️ Funksjoner

### PART I — Data QA & Profiling
- **Preliminary Data QA:** rader, kolonner, manglende verdier, datatyper, duplikater; nedlastbar datakvalitetsrapport og revisjonssjekkliste (.md / .pdf).
- **Univariate Profiling:** histogram med KDE, boxplot, frekvenstabeller, skjevhet/kurtose.
- **Multivariate Profiling:** korrelasjonsmatrise, grupperte box/violin-plots, scatter og pair plot.

### PART II — Exploratory Data Analysis
- **Grouping & Aggregations:** interaktiv `groupby` med flere aggregater.
- **Interactive & Automated Reports:** PyGWalker, YData Profiling og Sweetviz.
- **Modeling Prep & Feature Engineering:** variansanalyse (budsjett vs. regnskap), Isolation Forest, Benford-test, beregnede kolonner, transformasjoner, datofeatures, one-hot encoding, skalering og train/test-splitt med eksport til Parquet.
- **DuckDB SQL Workspace:** SQL direkte mot datasettet i minnet.

### PART III — Machine Learning Suite
- **Klassifikasjon:** Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes og Voting Ensemble; grid search, terskeljustering, confusion matrix, ROC, Precision-Recall, feature importance.
- **Regresjon:** OLS, Ridge, Lasso, ElasticNet med R², justert R², MAE/MSE/RMSE og residualplott.
- **Unsupervised:** K-Means (med elbow), DBSCAN, PCA.
- **Batch-prediksjon** på nye datasett med aktiv modell.
- **AutoML-leaderboard:** sammenligner sklearn-modeller (PyCaret-stil, uten PyCaret-avhengighet) og evaluerer vinnermodellen fullt ut.

### PART IV — NLP
Document-Term Matrix (Count / TF-IDF), leksikonbasert finanssentiment og NMF topic modeling.

### PART V — Time Series & Forecasting
ADF-stasjonaritetstest, sesongdekomponering, ACF/PACF, univariat SARIMAX og multivariat SARIMAX med eksogene variabler.

## 📊 Demodatasett

| Fil | Innhold |
|---|---|
| `financial_test_data.csv` | Syntetisk budsjett/regnskap/spend med plantede anomalier |
| `erp_budget_actuals_synthetic.csv` | Syntetisk ERP-faktatabell (ansvar × funksjon × konto × måned, YTD), `;`-separert |
| `Social_Network_Ads.csv` | Binær klassifikasjon |
| `Diamonds Prices2022.csv` | Regresjon |
| `income.csv`, `income_model_ready.csv` | Klassifikasjon |
| `Loan_Default.csv`, `credit_train_clean.csv` | Større kredittdatasett (~28 MB hver) |

Egne filer lagt i `data/` (eller lastet opp i appen) er **ikke** versjonert — se `.gitignore`. Ikke legg ekte økonomidata i repoet.

## ⚠️ Ytelse og minne (16 GB RAM, CPU)

- Datasett caches i minnet (maks 3) og som Parquet i `data/cache/`. Knappen **🧹 Clear Parquet Cache** tømmer begge.
- YData Profiling / Sweetviz bruker et tilfeldig utvalg på maks 50 000 rader; YData kjører `minimal`-modus over 20 000 rader.
- AutoML sampler maks 100 000 rader og stopper med en tydelig feilmelding hvis kategoriske features har > 50 nivåer (one-hot-eksplosjon).
- PyGWalker og pair plot på de store kredittdatasettene kan fortsatt bruke flere GB — filtrer eller sample først.
