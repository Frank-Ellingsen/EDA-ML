"""The file to choose when the app is hosted for visitors, for example on Streamlit Community Cloud."""
import importlib
import os
import pkgutil
import runpy
import sys
from pathlib import Path

import streamlit as st

os.environ["EDA_ML_DEMO"] = "1"
for own in ("EDA_ML_HOME", "EDA_ML_KNOWLEDGE"):      # folders on your own machine
    os.environ.pop(own, None)

HERE = Path(__file__).resolve().parent
waiting = st.empty()
if "src.ui.workflow_page" not in sys.modules:      # the first visitor after a rest waits while everything loads, and should not see a blank page
    waiting.info("The app is starting. The first visit can take a minute or two.", icon=":material/hourglass_top:")
    for module in pkgutil.iter_modules([str(HERE / "src/ui")]):
        importlib.import_module(f"src.ui.{module.name}")
    waiting.empty()
runpy.run_path(str(HERE / "app.py"), run_name="__main__")
