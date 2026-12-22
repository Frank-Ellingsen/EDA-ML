"""Automated HTML profiling reports (YData Profiling, Sweetviz).

Both tools hold several copies of the frame in memory and compute pairwise
statistics, so large inputs are sampled and YData switches to minimal mode
above ``MINIMAL_MODE_ROWS``. Tuned for a 16 GB RAM, CPU-only machine.
"""
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

# Opt out of ydata-profiling's usage telemetry (outbound call to packages.ydata.ai)
os.environ.setdefault("YDATA_PROFILING_NO_ANALYTICS", "True")

MAX_REPORT_ROWS = 50_000      # rows sampled into a report
MINIMAL_MODE_ROWS = 20_000    # above this, YData skips correlations/interactions
SAMPLE_SEED = 42


def _sample_for_report(df: pd.DataFrame, max_rows: int = MAX_REPORT_ROWS) -> tuple[pd.DataFrame, bool]:
    if len(df) <= max_rows:
        return df, False
    logger.info("Sampling %d of %d rows for profiling report", max_rows, len(df))
    return df.sample(n=max_rows, random_state=SAMPLE_SEED), True


def generate_ydata_report(df: pd.DataFrame, output_path: str = "outputs/ydata_report.html",
                          max_rows: int = MAX_REPORT_ROWS) -> str:
    """Generate a YData Profiling HTML report (sampled + minimal mode on large data)."""
    from ydata_profiling import ProfileReport  # heavy import: load only when used

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df_rep, sampled = _sample_for_report(df, max_rows)
    minimal = len(df) > MINIMAL_MODE_ROWS
    title = "YData Profiling Report"
    if sampled:
        title += f" (random sample {len(df_rep):,} of {len(df):,} rows)"
    profile = ProfileReport(df_rep, title=title, minimal=minimal, explorative=not minimal)
    profile.to_file(output_path)
    return output_path


def generate_sweetviz_report(df: pd.DataFrame, output_path: str = "outputs/sweetviz_report.html",
                             max_rows: int = MAX_REPORT_ROWS) -> str:
    """Generate a Sweetviz HTML report (sampled on large data)."""
    import sweetviz as sv  # heavy import: load only when used

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df_rep, _ = _sample_for_report(df, max_rows)
    report = sv.analyze(df_rep)
    report.show_html(filepath=output_path, open_browser=False)
    return output_path
