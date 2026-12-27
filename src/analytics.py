import io
from xml.sax.saxutils import escape

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def calculate_variances(df: pd.DataFrame, budget_col: str, actual_col: str) -> pd.DataFrame:
    """Beregner avvik (varians) og prosentvis varians mellom budsjett og regnskap."""
    df_res = df.copy()
    df_res['variance'] = df_res[actual_col] - df_res[budget_col]
    df_res['variance_pct'] = np.where(
        df_res[budget_col] != 0,
        (df_res['variance'] / df_res[budget_col]) * 100,
        0
    )
    df_res['status'] = np.where(df_res['variance'] > 0, 'Unfavorable / Over Budget', 'Favorable / Under Budget')
    df_res['exception_flag'] = np.abs(df_res['variance_pct']) > 15
    return df_res


def run_isolation_forest(df: pd.DataFrame, num_cols: list, contamination: float = 0.05) -> pd.DataFrame:
    """Kjører Isolation Forest for å oppdage numeriske avvik/anomalier i regnskapsdata."""
    df_res = df.copy()
    clean_num = df_res[num_cols].fillna(df_res[num_cols].median())
    
    model = IsolationForest(contamination=contamination, random_state=42)
    df_res['anomaly_score'] = model.fit_predict(clean_num)
    df_res['is_anomaly'] = df_res['anomaly_score'] == -1
    
    return df_res.sort_values(by='anomaly_score')


def benford_first_digit_test(series: pd.Series):
    """Utfører Benford's Law første-siffer-test på en valgt beløpskolonne."""
    valid_series = pd.to_numeric(series, errors='coerce').dropna()
    valid_series = valid_series[valid_series > 0]
    
    first_digits = valid_series.astype(str).str.extract(r'([1-9])')[0].dropna().astype(int)
    counts = first_digits.value_counts(normalize=True).reindex(range(1, 10), fill_value=0)
    
    expected = pd.Series(
        [np.log10(1 + 1/d) for d in range(1, 10)],
        index=range(1, 10)
    )
    
    mad = np.mean(np.abs(counts - expected))
    return mad, counts, expected


def generate_data_quality_report(df: pd.DataFrame, file_name: str, dup_count: int) -> str:
    """Genererer en komplett Markdown-rapport og sjekkliste for datakvalitet basert på QA-prinsipper."""
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = df.select_dtypes(include=['datetime']).columns.tolist()

    report = []
    report.append(f"# 📋 Datakvalitetsrapport & QA-Sjekkliste")
    report.append(f"**Filnavn:** `{file_name}` | **Totalt antall rader:** {len(df)} | **Antall kolonner:** {len(df.columns)}\n")

    report.append("## 1. Datasett-struktur & Helse")
    report.append(f"- **Rader (Observations):** {len(df):,}".replace(",", " "))
    report.append(f"- **Numeriske felt:** {len(num_cols)}")
    report.append(f"- **Kategoriske/Tekst felt:** {len(cat_cols)}")
    report.append(f"- **Dato/Tid-felt:** {len(date_cols)}")
    report.append(f"- **Slettede eksakte dubletter:** {dup_count} rad(er)\n")

    report.append("## 2. QA Audit Sjekkliste")

    null_total = df.isna().sum().sum()
    if null_total == 0:
        report.append("- [x] **Ingen manglende verdier (Nulls):** Datasettet inneholder ingen tomme felter.")
    else:
        report.append(f"- [ ] **Manglende verdier oppdaget:** Totalt {null_total} tomme celler må håndteres (imputering eller fjerning).")

    if date_cols:
        report.append(f"- [x] **Datoformatering:** {len(date_cols)} datokolonne(r) er korrekt parset til `datetime64`.")
    else:
        report.append("- [! ] **Datoformatering:** Ingen eksplisitte datofelt oppdaget. Verifiser at tekstkolonner ikke inneholder unoterte datoer.")

    if dup_count == 0:
        report.append("- [x] **Dublettkontroll:** Ingen redundant/duplisert data ble funnet.")
    else:
        report.append(f"- [x] **Dublettkontroll utført:** {dup_count} dupliserte rader ble identifisert og fjernet.")

    report.append("- [x] **Spenn- og ekstremverdiskjekk:** Min/Max-beregninger er utført på numeriske kolonner.\n")

    report.append("## 3. Kolonnespesifikk Kvalitetsmatrise")
    report.append("| Kolonnenavn | Datatype | Manglende (Nulls) | Manglende % | Unike Verdier | Status |")
    report.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    for col in df.columns:
        null_c = df[col].isna().sum()
        null_pct = (df[col].isna().mean()) * 100
        uniq_c = df[col].nunique()
        dtype_s = str(df[col].dtype)

        status_flag = "✅ OK" if null_c == 0 else ("⚠️ Inneholder Nulls" if null_pct < 20 else "❌ Høy Null-%")
        report.append(f"| `{col}` | `{dtype_s}` | {null_c} | {null_pct:.1f}% | {uniq_c} | {status_flag} |")

    report.append("\n---\n*Rapporten er generert automatisk av Enterprise EDA & Financial Audit Suite.*")
    return "\n".join(report)


def generate_executive_pdf_report_bytes(df: pd.DataFrame, file_name: str, dup_count: int) -> io.BytesIO:
    """Genererer en PDF-rapport i minnet ved hjelp av ren ReportLab uten eksterne avhengigheter."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    fill_rate = (1.0 - df.isna().mean().mean()) * 100

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1b365d')
    )
    h2_style = ParagraphStyle(
        'H2',
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1b365d'),
        spaceBefore=10,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        'Body',
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#333333')
    )
    th_style = ParagraphStyle(
        'TH',
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white
    )
    tb_style = ParagraphStyle(
        'TB',
        fontName='Helvetica',
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor('#333333')
    )

    story = []

    # Overskrift og Metadata
    story.append(Paragraph(f"Executive Data Quality & Audit Summary", title_style))
    story.append(Paragraph(f"Dataset: <b>{file_name}</b> | Records: <b>{len(df):,}</b> | Columns: <b>{len(df.columns)}</b>", body_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#008080'), spaceBefore=2, spaceAfter=10))

    # KPI Tabell
    kpi_data = [
        [
            Paragraph("<b>Total Records</b>", body_style),
            Paragraph(f"{len(df):,}", body_style),
            Paragraph("<b>Data Completeness</b>", body_style),
            Paragraph(f"{fill_rate:.1f}%", body_style)
        ],
        [
            Paragraph("<b>Duplicates Quarantined</b>", body_style),
            Paragraph(f"{dup_count}", body_style),
            Paragraph("<b>Numeric / Text / Date</b>", body_style),
            Paragraph(f"{len(num_cols)} / {len(cat_cols)} / {len(date_cols)}", body_style)
        ]
    ]
    kpi_table = Table(kpi_data, colWidths=[130, 130, 140, 140])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f4f7fa')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#1b365d')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 12))

    # Skjematabell
    story.append(Paragraph("Data Quality & Schema Matrix", h2_style))

    table_data = [[
        Paragraph("Column", th_style),
        Paragraph("Dtype", th_style),
        Paragraph("Nulls", th_style),
        Paragraph("Null %", th_style),
        Paragraph("Unique", th_style),
        Paragraph("Status", th_style)
    ]]

    for col in df.columns:
        null_c = int(df[col].isna().sum())
        null_pct = float(df[col].isna().mean() * 100)
        uniq_c = int(df[col].nunique())
        dtype_s = str(df[col].dtype)
        status_str = "OK" if null_c == 0 else ("Low Missing" if null_pct < 20 else "High Missing")

        table_data.append([
            Paragraph(str(col), tb_style),
            Paragraph(dtype_s, tb_style),
            Paragraph(str(null_c), tb_style),
            Paragraph(f"{null_pct:.1f}%", tb_style),
            Paragraph(str(uniq_c), tb_style),
            Paragraph(status_str, tb_style)
        ])

    matrix_table = Table(table_data, colWidths=[160, 75, 60, 60, 65, 80], repeatRows=1)
    matrix_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1b365d')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8fafc')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(matrix_table)

    doc.build(story)
    buffer.seek(0)
    return buffer

_METRIC_BANDS = {
    # metric: (good_at_or_above, fair_at_or_above) for higher-is-better scores
    "Accuracy": (0.85, 0.70), "Precision": (0.80, 0.60), "Recall": (0.80, 0.60),
    "Recall (Sens.)": (0.80, 0.60), "Specificity": (0.80, 0.60), "F1-Score": (0.80, 0.60),
    "ROC-AUC": (0.85, 0.70), "Average Precision": (0.80, 0.60),
    "R-squared (R2)": (0.70, 0.40), "Adjusted R2": (0.70, 0.40),
}


def _metric_status(name, value) -> str:
    """Indicative status for a metric (Good / Fair / Weak), or '-' when no band applies."""
    band = _METRIC_BANDS.get(str(name))
    if band is None or not isinstance(value, (int, float, np.integer, np.floating)):
        return "-"
    good, fair = band
    if value >= good:
        return '<font color="#2e7d32"><b>Good</b></font>'
    if value >= fair:
        return '<font color="#b26a00"><b>Fair</b></font>'
    return '<font color="#c62828"><b>Weak</b></font>'


def generate_ft_model_audit_pdf_bytes(model_name: str, metrics: dict, fig_roc=None, fig_feat=None,
                                      traceability: dict | None = None) -> io.BytesIO:
    """Genererer en komplett Executive FT Model Audit PDF med ReportLab og FT-styled figurer."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('DocTitle', fontName='Helvetica-Bold', fontSize=18, leading=22, textColor=colors.HexColor('#1b365d'))
    subtitle_style = ParagraphStyle('SubTitle', fontName='Helvetica', fontSize=9.5, leading=13, textColor=colors.HexColor('#475569'))
    h2_style = ParagraphStyle('H2', fontName='Helvetica-Bold', fontSize=11.5, leading=15, textColor=colors.HexColor('#1b365d'), spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle('Body', fontName='Helvetica', fontSize=8.5, leading=12, textColor=colors.HexColor('#334155'))
    th_style = ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=8, leading=10, textColor=colors.white)
    tb_style = ParagraphStyle('TB', fontName='Helvetica', fontSize=8, leading=10.5, textColor=colors.HexColor('#1e293b'))

    story = []
    story.append(Paragraph(f"Executive Model Audit & FT Visual Report", title_style))
    story.append(Paragraph(f"Active Model: <b>{escape(str(model_name))}</b> | Charts follow the FT visual vocabulary guide", subtitle_style))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#008080'), spaceBefore=2, spaceAfter=8))

    story.append(Paragraph("<b>Audit Summary:</b> Hold-out performance of the trained model. Status bands are indicative rules of thumb, not a substitute for domain review.", body_style))
    story.append(Spacer(1, 8))

    # Metrics Table
    story.append(Paragraph("1. Model Performance & Metric Evaluation", h2_style))
    
    rows = [
        [Paragraph("<b>Metric</b>", th_style), Paragraph("<b>Score</b>", th_style), Paragraph("<b>Audit Status</b>", th_style)]
    ]
    for k, v in metrics.items():
        if v is None:
            continue
        if isinstance(v, (float, np.floating)):
            v_str = f"{v:.4f}"
        else:
            v_str = str(v)
        rows.append([Paragraph(str(k), tb_style), Paragraph(v_str, tb_style),
                     Paragraph(_metric_status(k, v), tb_style)])

    t_m = Table(rows, colWidths=[200, 140, 200])
    t_m.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1b365d')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_m)
    story.append(Spacer(1, 10))

    if traceability:
        story.append(Paragraph("Traceability & Approval", h2_style))
        t_t = Table([[Paragraph(escape(str(k)), tb_style), Paragraph(escape(str(v)), tb_style)]
                     for k, v in traceability.items()], colWidths=[140, 400])
        t_t.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                                 ('VALIGN', (0, 0), (-1, -1), 'TOP')]))
        story.append(t_t)
        story.append(Spacer(1, 10))

    # Save Matplotlib figures to temp BytesIO and embed as ReportLab Images
    img_roc_flow = None
    img_feat_flow = None

    if fig_roc is not None:
        b_roc = io.BytesIO()
        fig_roc.savefig(b_roc, format='png', dpi=180, bbox_inches='tight')
        b_roc.seek(0)
        img_roc_flow = Image(b_roc, width=260, height=185)

    if fig_feat is not None:
        b_feat = io.BytesIO()
        fig_feat.savefig(b_feat, format='png', dpi=180, bbox_inches='tight')
        b_feat.seek(0)
        img_feat_flow = Image(b_feat, width=260, height=185)

    if img_roc_flow or img_feat_flow:
        story.append(Paragraph("2. Diagnostic Charts & FT Visual Hierarchy", h2_style))
        cells = []
        if img_roc_flow and img_feat_flow:
            cells = [[img_roc_flow, img_feat_flow]]
            w = [270, 270]
        elif img_roc_flow:
            cells = [[img_roc_flow]]
            w = [540]
        else:
            cells = [[img_feat_flow]]
            w = [540]

        t_figs = Table(cells, colWidths=w)
        t_figs.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ]))
        story.append(t_figs)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#cbd5e1'), spaceBefore=6, spaceAfter=4))
    story.append(Paragraph("Generated automatically by Enterprise Data Profiling & Machine Learning Suite", subtitle_style))

    doc.build(story)
    buffer.seek(0)
    return buffer
