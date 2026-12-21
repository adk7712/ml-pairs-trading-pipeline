"""Data access + session helpers for the Streamlit app."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import StrategyConfig  # noqa: E402
from pipeline import PipelineResults, run_pipeline  # noqa: E402

CACHE_PATH = ROOT / "data" / "prices_cache.parquet"
REAL_LABEL = "Yahoo Finance (cached)"
DEMO_LABEL = "DEMO: synthetic prices, not real results"


class DataUnavailable(Exception):
    """Price data could not be loaded."""


class PipelineEmpty(Exception):
    """The pipeline produced no pairs or no trades for this configuration."""


def _read_cache() -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(CACHE_PATH)
    return df["close"].copy(), df["open"].copy()


def _write_cache(closes: pd.DataFrame, opens: pd.DataFrame) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat({"close": closes, "open": opens}, axis=1).to_parquet(CACHE_PATH)


@st.cache_data(show_spinner=False)
def get_prices(use_demo: bool) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (closes, opens, source_label)."""
    if use_demo:
        from tests.synthetic_data import make_prices

        closes, opens = make_prices()
        return closes, opens, DEMO_LABEL

    if CACHE_PATH.exists():
        closes, opens = _read_cache()
        return closes, opens, REAL_LABEL

    from data import load_prices

    cfg = StrategyConfig.default()
    try:
        closes, opens = load_prices(list(cfg.tickers), cfg.start_date, cfg.end_date)
        if closes.empty:
            raise ValueError("Yahoo Finance returned no data")
        _write_cache(closes, opens)
    except Exception as exc:  # noqa: BLE001
        raise DataUnavailable(
            "Could not download price data (no cache found and Yahoo Finance is "
            f"unreachable): {exc}"
        ) from exc
    return closes, opens, REAL_LABEL


@st.cache_data(show_spinner=False)
def _cached_results(config: StrategyConfig, use_demo: bool) -> PipelineResults:
    closes, opens, _ = get_prices(use_demo)
    try:
        return run_pipeline(config, prices=(closes, opens))
    except RuntimeError as exc:
        raise PipelineEmpty(
            f"{exc} Try relaxing the filters (e.g. a higher Hurst limit or p-value)."
        ) from exc


def get_results(
    config: StrategyConfig,
    use_demo: bool,
    progress: Optional[Callable[[str, float], None]] = None,
) -> PipelineResults:
    """Run the pipeline, cached on (config, use_demo). `progress` is only called
    on a cache miss (it is not part of the cache key)."""
    if progress is not None:
        progress("load", 0.0)
    res = _cached_results(config, use_demo)
    if progress is not None:
        progress("done", 1.0)
    return res


# ---- session helpers -------------------------------------------------------

def get_config() -> StrategyConfig:
    return st.session_state.setdefault("config", StrategyConfig.default())


def set_config(config: StrategyConfig) -> None:
    st.session_state["config"] = config


def get_use_demo() -> bool:
    return bool(st.session_state.setdefault("use_demo", False))


def source_label() -> str:
    try:
        return get_prices(get_use_demo())[2]
    except DataUnavailable:
        return "No data available"


def load_results_or_stop(progress: Optional[Callable[[str, float], None]] = None) -> PipelineResults:
    """Results for the current session config/source, or a friendly message + st.stop()."""
    try:
        return get_results(get_config(), get_use_demo(), progress)
    except DataUnavailable as exc:
        st.error(str(exc))
        st.info("Switch on 'Use synthetic demo data' in the sidebar to explore the app offline.")
        st.stop()
    except PipelineEmpty as exc:
        st.warning(str(exc))
        st.info("Adjust the strategy parameters in the Strategy lab, or switch on demo data in the sidebar.")
        st.stop()
