"""Shared look-and-feel and sidebar."""
from __future__ import annotations

from typing import Optional

import streamlit as st

from app import charts, data_access

TEAL = "#0B6E6E"
ORANGE = "#B45309"
INK = "#1F2933"
MUTED = "#6B7280"
GREEN = "#15803D"
RED = "#B91C1C"
BG = "#F4F5F7"

_TONES = {"good": GREEN, "bad": RED, "warn": ORANGE, "accent": TEAL, None: INK}


def apply_theme() -> None:
    dark = bool(st.session_state.get("dark_mode", False))
    charts.set_dark(dark)
    # Streamlit's own top bar is hidden; only the sidebar open button inside it stays (phones start with the sidebar closed).
    css = f"""
<style>
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer {{ display: none !important; visibility: hidden; }}
.block-container {{ padding-top: 2rem; }}
.stApp {{ background: {BG}; color: {INK}; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E5E7EB; }}
.mp-card {{ background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 10px;
  padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
.mp-card .label {{ color: {MUTED}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; }}
.mp-card .value {{ font-size: 1.6rem; font-weight: 600; margin-top: 2px; }}
.mp-banner {{ border-radius: 8px; padding: 10px 14px; margin: 6px 0; font-size: 0.92rem; }}
.mp-banner.info {{ background: #E6F2F2; border-left: 4px solid {TEAL}; }}
.mp-banner.warn {{ background: #FDF1E3; border-left: 4px solid {ORANGE}; }}
.mp-banner.error {{ background: #FBE9E9; border-left: 4px solid {RED}; }}
</style>
"""
    if dark:
        css += """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #0E1117 !important; color: #E5E7EB !important; }
.stApp p, .stApp li, .stApp span, .stApp label, .stApp div, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] { color: #E5E7EB; }
section[data-testid="stSidebar"] { background: #161B22 !important; border-right: 1px solid #2D333B !important; }
.mp-card { background: #161B22; border-color: #2D333B; box-shadow: none; }
.mp-card .value[data-tone="none"] { color: #E5E7EB !important; }
[data-testid="stAlert"] { background: #161B22 !important; border: 1px solid #2D333B; }
[data-testid="stAlert"] * { color: #E5E7EB !important; }
.stButton > button:not([kind="primary"]), .stDownloadButton > button { color: #E5E7EB !important; background: #161B22 !important; }
.mp-card .label { color: #9CA3AF; }
.mp-banner.info { background: #12302F; }
.mp-banner.warn { background: #3A2A14; }
.mp-banner.error { background: #3A1A1A; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background: #161B22 !important; border-color: #2D333B !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { color-scheme: dark; }
.stButton > button, .stDownloadButton > button { background: #161B22; border-color: #2D333B; }
[data-baseweb="select"] div, [data-baseweb="input"] div { background-color: #161B22 !important; color: #E5E7EB !important; }
[data-baseweb="select"] svg { fill: #E5E7EB; }
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def fmt_money(x: float, decimals: int = 0) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.{decimals}f}"


def fmt_pct(x: float, decimals: int = 1, already_pct: bool = False) -> str:
    """Format a fraction (0.123 -> '12.3%'); pass already_pct=True if x is already in percent."""
    v = x if already_pct else x * 100
    return f"{v:.{decimals}f}%"


def metric_card(label: str, value: str, help: Optional[str] = None, tone: Optional[str] = None) -> None:
    """tone: None | 'good' | 'bad' | 'warn' | 'accent'."""
    color = _TONES.get(tone, INK)
    title = f' title="{help}"' if help else ""
    st.markdown(
        f'<div class="mp-card"{title}><div class="label">{label}</div>'
        f'<div class="value" data-tone="{tone or 'none'}" style="color:{color}">{value}</div></div>',
        unsafe_allow_html=True,
    )


def banner(text: str, kind: str = "info") -> None:
    """kind: 'info' | 'warn' | 'error'."""
    kind = kind if kind in ("info", "warn", "error") else "info"
    st.markdown(f'<div class="mp-banner {kind}">{text}</div>', unsafe_allow_html=True)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Pairs trading")
        st.toggle("Dark mode", key="dark_mode")
        data_access.get_use_demo()  # ensure default
        if data_access.show_demo_toggle():
            st.toggle("Use synthetic demo data", key="use_demo")
        st.caption(f"Data source: {data_access.source_label()}")
        if not data_access.cache_exists():
            if st.session_state.get("use_demo"):
                st.info(data_access.NO_CACHE_BANNER)
            else:
                st.warning("No price cache found: real data will be downloaded from Yahoo Finance, which may fail.")
        cfg = data_access.get_config()
        st.caption(
            f"Out-of-sample window: {cfg.out_of_sample_start} to {cfg.end_date}. "
            "Results are illustrative, not investment advice."
        )
