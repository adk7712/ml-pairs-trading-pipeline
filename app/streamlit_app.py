"""Entry point: `streamlit run app/streamlit_app.py`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui import apply_theme, render_sidebar  # noqa: E402

st.set_page_config(page_title="Pairs trading dashboard", layout="wide")
apply_theme()
render_sidebar()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/strategy_lab.py", title="Strategy lab", icon=":material/tune:"),
    st.Page("views/pair_selection_page.py", title="Pair selection", icon=":material/filter_alt:"),
    st.Page("views/pair_explorer.py", title="Pair explorer", icon=":material/query_stats:"),
]
st.navigation(pages).run()
