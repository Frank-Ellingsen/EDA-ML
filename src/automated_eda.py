import os
import pandas as pd
from ydata_profiling import ProfileReport
import sweetviz as sv


def generate_ydata_report(df: pd.DataFrame, output_path: str = "outputs/ydata_report.html"):
    """Genererer en YData Profiling HTML-rapport."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = ProfileReport(df, title="YData Profiling Report", explorative=True)
    profile.to_file(output_path)
    return output_path


def generate_sweetviz_report(df: pd.DataFrame, output_path: str = "outputs/sweetviz_report.html"):
    """Genererer en Sweetviz HTML-rapport."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    report = sv.analyze(df)
    report.show_html(filepath=output_path, open_browser=False)
    return output_path
