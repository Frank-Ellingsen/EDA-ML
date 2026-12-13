# ⚡ Enterprise Data Profiling & Exploratory Analysis Suite

En produksjonsklar Streamlit-applikasjon for datakvalitetskontroll (QA), eksplorativ dataanalyse (EDA), variansanalyse, anomalisøk og ML-matriseforberedelse.

## 📁 Prosjektstruktur

- `app.py`: Hovedapplikasjon i Streamlit oppbygd i to faser (**PART I: Data QA & Profiling** og **PART II: Exploratory Data Analysis**).
- `data_pipeline.py`: Dynamisk innlesing av CSV/Excel/Parquet (detekterer semikolon, komma, tab, UTF-8/BOM), datatype-parsing, deduplisering og Parquet-caching.
- `analytics.py`: Variansanalyse, Isolation Forest-anomalisøk, Benford's Law-test og automatisk Markdown datakvalitetsrapport.
- `automated_eda.py`: Generering av YData Profiling og Sweetviz HTML-rapporter.
- `create_test_data.py`: Skript for generering av syntetiske finansielle testdata (`financial_test_data.csv`).
- `data/`: Mappe for rådata og cache (`data/cache/`).
- `outputs/`: Mappe for genererte HTML-rapporter.

## 🚀 Hurtigstart

### 1. Aktiver miljøet og installer avhengigheter

```powershell
pip install -r requirements.txt
```

> **Merk:** `setuptools<70` kreves for at `ydata-profiling` skal laste `pkg_resources` uten feil.

### 2. Generer testdata (valgfritt)

```powershell
python create_test_data.py
```

### 3. Start Streamlit-appen

```powershell
streamlit run app.py
```

Appen vil åpnes i nettleseren din på `http://localhost:8501`.

## ⚙️ Hovedfunksjoner

### Part I: Data QA & Profiling
1. **Preliminary Data QA**: Oversikt over rader, kolonner, manglende verdier, datatyper og generering/nedlasting av **Datakvalitetsrapport & Audit Sjekkliste (.md)**.
2. **Univariate Profiling**: Histogrammer med KDE, Boxplots, og frekvenstabeller for enkeltkolonner.
3. **Multivariate Profiling**: Korrelasjonsmatriser (Heatmaps), grupperte Box/Violin-plots og Scatter-plots.

### Part II: Exploratory Data Analysis (EDA)
1. **Data Grouping & Aggregations**: Interaktiv `.groupby()` og flerfelts-aggregasjoner.
2. **Interactive & Automated Reports**: Interaktiv drag-and-drop analyse med **PyGWalker**, samt én-klikks **YData Profiling** og **Sweetviz** HTML-rapporter.
3. **Modeling Prep & Feature Engineering**: 
   - Variansanalyse (Budsjett vs. Regnskap)
   - Isolation Forest anomalisøk & Benford's Law test
   - **One-Hot Encoding** og **Feature Scaling** (StandardScaler / MinMaxScaler)
   - **Train/Test Split** (valgfri splitt-% og seed) med direkte nedlasting av `train.parquet`, `test.parquet` og `full_ml.parquet`.
4. **DuckDB SQL Workspace**: Kjøring av direkte SQL-spørringer mot datasettet i minnet.
