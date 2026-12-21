"""Shared look-and-feel and sidebar."""
from __future__ import annotations

from typing import Optional

import streamlit as st

from app import data_access

TEAL = "#0B6E6E"
ORANGE = "#B45309"
INK = "#1F2933"
MUTED = "#6B7280"
GREEN = "#15803D"
RED = "#B91C1C"
BG = "#F4F5F7"

_TONES = {"good": GREEN, "bad": RED, "warn": ORANGE, "accent": TEAL, None: INK}


def apply_theme() -> None:
    st.markdown(
        f"""
<style>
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
""",
        unsafe_allow_html=True,
    )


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
        f'<div class="value" style="color:{color}">{value}</div></div>',
        unsafe_allow_html=True,
    )


def banner(text: str, kind: str = "info") -> None:
    """kind: 'info' | 'warn' | 'error'."""
    kind = kind if kind in ("info", "warn", "error") else "info"
    st.markdown(f'<div class="mp-banner {kind}">{text}</div>', unsafe_allow_html=True)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Pairs trading")
        data_access.get_use_demo()  # ensure default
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
