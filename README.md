# ⚡ Enterprise Data Profiling & Exploratory Analysis Suite

En produksjonsklar Streamlit-applikasjon for datakvalitetskontroll (QA), eksplorativ dataanalyse (EDA), variansanalyse, anomalisøk og ML-matriseforberedelse.

## 📁 Prosjektstruktur

- `app.py`: Hovedapplikasjon i Streamlit oppbygd i to faser (**PART I: Data QA & Profiling** og **PART II: Exploratory Data Analysis**).
- `data_pipeline.py`: Dynamisk innlesing av CSV/Excel/Parquet (detekterer semikolon, komma, tab, UTF-8/BOM), datatype-parsing, deduplisering og Parquet-caching.
- `analytics.py`: Variansanalyse, Isolation Forest-anomalisøk, Benford's Law-test og automatisk Markdown datakvalitetsrapport.
- `viz_style.py`: FT Visual Vocabulary-stil – semantisk palett, tema, `style_axes()` og ferdige diagrambyggere (rangering, avvik, fordeling, korrelasjon, tidsserier, del-av-helhet). Se `ft_viz_guide.md`.
- `automated_eda.py`: Generering av YData Profiling og Sweetviz HTML-rapporter.
- `create_test_data.py`: Skript for generering av syntetiske finansielle testdata (`financial_test_data.csv`).
- `data/`: Mappe for rådata og cache (`data/cache/`).
- `outputs/`: Mappe for genererte HTML-rapporter.

## 🗂️ Datakilder

- `simulated_erp_oppvekst_2026.csv`: simulert ERP-uttrekk for oppvekstsektoren.
- `credit_train_clean.csv`: bearbeidet fra Kaggle-datasettet [Credit score classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (parisrohan). `Name` og `SSN` følger med datasettet.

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

## 📐 Visualiseringsstandard (FT Visual Vocabulary)

Alle diagrammer bygges via `src/viz_style.py` og følger `ft_viz_guide.md`:

| Analytisk formål | Diagram i appen | Bygger |
|---|---|---|
| Avvik (Deviation) | Variansanalyse (divergerende søyler / fossefall), skjevhet & kurtose, koeffisienter | `diverging_barh`, `waterfall_chart`, `severity_barh_pair` |
| Korrelasjon | Korrelasjonsmatrise (nedre trekant), scatter/hexbin, faktisk vs. predikert | `correlation_heatmap`, `scatter_relationship`, `actual_vs_predicted` |
| Rangering | Kategorifrekvenser, aggregeringer, feature importance, AutoML-ledertavle | `ranked_barh` |
| Fordeling | Histogram, boks, fiolin, ECDF, gruppert boks/fiolin | `distribution_plot`, `grouped_distribution` |
| Endring over tid | Tidsserie m/ rullende statistikk, dekomponering, ACF/PACF, SARIMAX-prognose | `time_series_line`, `decomposition_plot`, `autocorrelation_bars`, `forecast_plot` |
| Størrelse | Benford-test (observert vs. forventet), PCA forklart varians | `column_chart` |

Regler: nullbaseline på søyler, maks 4 semantiske farger (teal/navy = data, grønn = positiv, rød = negativ/avvik, oransje = advarsel, grå stiplet = referanse), venstrejustert fet tittel som sier hovedpoenget + grå undertittel, kun subtilt rutenett på verdiaksen, direkte etiketter fremfor legender. En oppslagsguide finnes i sidepanelet (**📐 Chart Guide**).
