# ⚡ Enterprise Data Profiling & Exploratory Analysis Suite

En produksjonsklar Streamlit-applikasjon for datakvalitetskontroll (QA), eksplorativ dataanalyse (EDA), variansanalyse, anomalisøk og ML-matriseforberedelse.

**[▶ Prøv dataprofilen i nettleseren](https://frank-ellingsen.github.io/EDA-ML/)** · [Portefølje](https://frank-ellingsen.github.io/datafrank.github.io/)

[![Dataprofilen med syntetiske eksempeldata: nøkkeltall og kvalitet per kolonne](docs/dataprofil.png)](https://frank-ellingsen.github.io/EDA-ML/)

Demoen er en lettversjon (`app/index.html`) for CSV-filer. Filen leses i nettleseren og sendes ikke noe sted. Maskinlæring, prognoser og overvåking krever Streamlit-appen, som kjøres lokalt.

![Årsprognose mot budsjett fra Streamlit-appen, simulerte tall](docs/arsprognose.png)

*Årsprognose fra Streamlit-appen, laget med simulerte ERP-tall.*

## 📁 Prosjektstruktur

- `app.py`: Hovedapplikasjon i Streamlit, ni deler fra datakvalitet til statistikk.
- `app/index.html`: Dataprofil som kjører i nettleseren. Publiseres til GitHub Pages ved push.
- `data_pipeline.py`: Dynamisk innlesing av CSV/Excel/Parquet (detekterer semikolon, komma, tab, UTF-8/BOM), tolking av tall og datoer lagret som tekst, og Parquet-caching. Like rader telles, men fjernes bare hvis du velger det.
- `infer.py`: Finner ut hva kolonnene er ut fra verdiene (se under).
- `analytics.py`: Variansanalyse, Isolation Forest-anomalisøk, Benford's Law-test og automatisk Markdown datakvalitetsrapport.
- `viz_style.py`: FT Visual Vocabulary-stil – semantisk palett, tema, `style_axes()` og ferdige diagrambyggere (rangering, avvik, fordeling, korrelasjon, tidsserier, del-av-helhet). Se `ft_viz_guide.md`.
- `viz_time.py`: Tidsdiagrammer for økonomistyring (årsprognose, avvik per måned, kalender, rangering m.m.).
- `model_pipeline.py`: Koding, skalering og kontroll av nye data. Læres i treningen og lagres med modellen.
- `registry.py`: Modellregister, kjøringslogg og revisjonsspor i SQLite (`mlops/`).
- `monitoring.py`: Måler om nye data ligner treningsdataene (PSI), og treffsikkerhet når fasiten er kjent.
- `service.py`, `cli.py`: Trening, prediksjon og overvåking, felles for appen og kommandolinjen.
- `chart_finder.py`: Katalog over diagrammer etter formål, tegnet på egne data.
- `prophet_model.py`: Prophet-prognoser, valgfri modell ved siden av SARIMAX i Part V.
- `trend_season.py`: Regresjon med trend og sesong, tredje prognosemodell i Part V.
- `quality.py`, `model_checks.py`: Kvalitetssjekk av kolonner, og kontroll av forutsetningene bak modellene.
- `stats_tests.py`, `viz_stats.py`: Statistikk i Part IX.
- `data_model.py`: Flere filer blir én modell (Part X).
- `business.py`, `viz_business.py`: Forretningsanalyse (Part XI).
- `report.py`: Rapport til HTML og PowerPoint (Part XII).
- `text_models.py`: Tekstklassifisering og søk etter lignende tekster.
- `kaggle.py`: Fra `train.csv` og `test.csv` til ferdig innlevering.
- `assistant.py`, `glossary.py`: Lokal assistent, og forklaringene som vises når pekeren holdes over et begrep.
- `forecasting.py`: Årsprognose fra budsjett og regnskap.
- `automated_eda.py`: Generering av YData Profiling og Sweetviz HTML-rapporter.
- `create_test_data.py`: Skript for generering av syntetiske finansielle testdata (`financial_test_data.csv`).
- `data/`: Mappe for rådata og cache (`data/cache/`).
- `outputs/`: Mappe for genererte HTML-rapporter.

## 🔍 Ukjente datasett

Appen krever ingen bestemte kolonnenavn. `src/infer.py` leser verdiene og foreslår

- datoer, år og kode- eller ID-kolonner
- om et tall skal summeres, snittes eller leses som siste verdi (akkumulert hittil i år)
- hvilke kolonner som er budsjett og regnskap, hvilke som sammen er én linje, og når regnskapet slutter

Navnet brukes bare når verdiene passer med flere tolkninger, for eksempel «pris» eller «%». Forslaget vises med begrunnelse, og alt kan endres. Kan verdiene ikke avgjøre det, summeres tallet, så kontroller forslaget for priser og rater.

## 🗂️ Datakilder

- `simulated_erp_oppvekst_2026.csv`: simulert ERP-uttrekk for oppvekstsektoren.
- `credit_train_clean.csv`: bearbeidet fra Kaggle-datasettet [Credit score classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (parisrohan). Kolonnene `Name` og `SSN` er fjernet.

## 🚀 Hurtigstart

### 1. Aktiver miljøet og installer avhengigheter

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\Activate.ps1
```

### 2. Generer testdata (valgfritt)

```powershell
python src/create_test_data.py
```

### 3. Start Streamlit-appen

```powershell
streamlit run app.py
```

Appen vil åpnes i nettleseren din på `http://localhost:8501`.

## 📡 Modeller i drift

Tren og lagre en modell i PART III, godkjenn den i PART VI, og bruk den på nye filer i appen eller fra kommandolinjen:

```powershell
python -m src.cli train data/income_model_ready.csv --target salstat --name income
python -m src.cli approve <modell-id> --by "Controller" --comment "Kontrollert mot testdata"
python -m src.cli score nye_data.csv --model income --key rad_id --out resultat.csv
python -m src.cli add-actuals <kjøring-id> fasit.csv --key rad_id --value salstat
python -m src.cli monitor --model income
python -m src.cli forecast data/simulated_erp_oppvekst_2026.csv
python -m src.cli verify-audit
```

Returkoder: `0` = OK, `1` = feil, `2` = varsel om endring i data eller treffsikkerhet. Det gjør kommandoene egnet for Windows Oppgaveplanlegging.

- **Samme svar hver gang:** en rad får samme resultat uansett hvilke andre rader som er i filen. Mangler en kolonne, stopper kjøringen.
- **Logg:** hver kjøring lagres med bruker, tid, modell og kontrollsum av filen. Radenes inndata lagres ikke, bare rad-ID og resultat.
- **Revisjonsspor:** hendelser kan ikke endres eller slettes i databasen uten at det bryter kjeden. Noter siste kontrollsum et annet sted. Da oppdages også fjernede hendelser på slutten (`verify-audit --expect <kontrollsum>`).
- **Årsprognose:** tre enkle metoder prøves på tidligere måneder, og den med lavest feil brukes. Avvik = regnskap − budsjett, så merforbruk er positivt. Intervallet er veiledende og tar ikke hensyn til sesong.
- **Streamlit Cloud:** disken er midlertidig, så register og logg forsvinner ved omstart. Kjør lokalt når loggen skal brukes.

Kjør testene med `python -m pytest`.

## ⚙️ Hovedfunksjoner

### Part I: Data QA & Profiling
1. **Preliminary Data QA**: Oversikt over rader, kolonner, manglende verdier, datatyper og generering/nedlasting av **Datakvalitetsrapport & Audit Sjekkliste (.md)**.
2. **Univariate Profiling**: Histogrammer med KDE, Boxplots, og frekvenstabeller for enkeltkolonner.
3. **Multivariate Profiling**: Korrelasjonsmatriser (Heatmaps), grupperte Box/Violin-plots og Scatter-plots.
4. **Time Profile**: Interaktiv tidsprofil per kolonne. Finner selv tidsoppløsningen (minutt, time, dag …) og legger på glidende snitt eller eksponentiell glatting per dag, uke, måned eller år. Viser også manglende perioder og uvanlige punkter.

### Part II: Exploratory Data Analysis (EDA)
1. **Data Grouping & Aggregations**: Interaktiv `.groupby()` og flerfelts-aggregasjoner. Linjediagrammet bruker ekte tidsakse med én linje per gruppe, sum/snitt/siste verdi (for akkumulerte «hiå.»-tall), glidende snitt, indeks og prosentvis endring.
2. **Interactive & Automated Reports**: Interaktiv drag-and-drop analyse med **PyGWalker**, samt én-klikks **YData Profiling** og **Sweetviz** HTML-rapporter.
3. **Modeling Prep & Feature Engineering**: 
   - Variansanalyse (Budsjett vs. Regnskap)
   - Isolation Forest anomalisøk & Benford's Law test
   - **One-Hot Encoding** og **Feature Scaling** (StandardScaler / MinMaxScaler)
   - **Train/Test Split** (valgfri splitt-% og seed) med direkte nedlasting av `train.parquet`, `test.parquet` og `full_ml.parquet`.
4. **DuckDB SQL Workspace**: Kjøring av direkte SQL-spørringer mot datasettet i minnet.
5. **Chart Finder**: Velg hva du vil vise, se hvilke diagrammer som passer datasettet, og få diagrammet tegnet på egne data med PNG-nedlasting.

### Part V: Time Series & Forecasting
SARIMAX, Prophet og regresjon med trend og sesong kan sammenlignes på samme testperiode og i backtesting. Appen foreslår periode og sesong ut fra verdiene.

### Part VII: Kaggle Competitions
Legg inn konkurransens filer, eller øv på et datasett du har. Appen finner målkolonnen ved å sammenligne filene, validerer tre modeller og snittet av dem, og kontrollerer innleveringen mot eksempelfilen. Den logger ikke inn på Kaggle.

### Part VIII: AI Assistant
Svarer på spørsmål om datasettet og om dokumenter i mappen `knowledge base/`, med sidehenvisning. Tall regnes ut av DuckDB, og modellen skriver bare spørringen, som vises. Kjører lokalt med [Ollama](https://ollama.com), og ingenting sendes ut. Uten Ollama virker søket og ordlisten fortsatt. Flere mapper kan legges til med miljøvariabelen `EDA_ML_KNOWLEDGE` (skilt med `;` i Windows).

### Part IX: Statistics
Seks steg: beskrive en kolonne, sannsynlighet og normalkurven, utvalg og snitt, konfidensintervall og hypotesetest, hvor mange rader som trengs, og regresjon med prognose. Du velger spørsmål, og appen velger test, sjekker forutsetningene og forklarer svaret.

### Part X: Data Model
Leser flere filer samtidig (CSV, Excel med flere ark, Parquet, SQLite), legger like tabeller under hverandre, finner nøkler og koblinger ut fra verdiene og viser dem som et diagram. Koblingene kan rettes. Oppslagene hektes på hendelsestabellen uten at antall rader endres, og den samlede tabellen kan brukes i resten av appen. SQL mot alle tabellene, og DAX-mål med kalendertabell til Power BI.

### Part XI: Business Analysis
Nøkkeltall mot perioden før, i fjor og budsjett. Hva som flyttet tallet: per gruppe, per driver (kunder × kjøp × beløp) og som pris, volum og miks. Delene summerer nøyaktig til endringen. ABC-analyse, kundesegmenter (RFM), gjenkjøp per kohort, produkter som kjøpes sammen, og trakt.

### Part XII: Report
Hovedbudskap, nøkkeltall og funn lages av tallene og kan redigeres. Tiltak med ansvarlig rolle og frist. Eksport til én HTML-fil eller PowerPoint.

## 📐 Visualiseringsstandard (FT Visual Vocabulary)

Alle diagrammer bygges via `src/viz_style.py` og følger `ft_viz_guide.md`:

| Analytisk formål | Diagram i appen | Bygger |
|---|---|---|
| Avvik (Deviation) | Variansanalyse (divergerende søyler / fossefall), skjevhet & kurtose, koeffisienter | `diverging_barh`, `waterfall_chart`, `severity_barh_pair` |
| Korrelasjon | Korrelasjonsmatrise (nedre trekant), scatter/hexbin, faktisk vs. predikert | `correlation_heatmap`, `scatter_relationship`, `actual_vs_predicted` |
| Rangering | Kategorifrekvenser, aggregeringer, feature importance, AutoML-ledertavle | `ranked_barh` |
| Fordeling | Histogram, boks, fiolin, ECDF, gruppert boks/fiolin | `distribution_plot`, `grouped_distribution` |
| Endring over tid | Tidsserie m/ rullende statistikk, dekomponering, ACF/PACF, SARIMAX- og Prophet-prognose og backtesting fra flere tidligere datoer | `time_series_line`, `decomposition_plot`, `autocorrelation_bars`, `dated_forecast`, `backtest_chart` |
| Endring over tid, interaktivt | Tidsprofil (Part I), linjer per gruppe og små paneler (Part II) | `viz_interactive.py` |
| Budsjett over tid | Årsprognose, akkumulert, avvik per måned, kalender, ukedagsmønster, endring, rangering, oversikt per enhet | `viz_time.py` |
| Størrelse | Benford-test (observert vs. forventet), PCA forklart varians | `column_chart` |

Regler: nullbaseline på søyler, maks 4 semantiske farger (teal/navy = data, grønn = positiv, rød = negativ/avvik, oransje = advarsel, grå stiplet = referanse), venstrejustert fet tittel som sier hovedpoenget + grå undertittel, kun subtilt rutenett på verdiaksen, direkte etiketter fremfor legender. Hjelp til å velge diagram finnes i **📐 Chart Finder** (Part II).
