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
from pipeline import NoPriceDataError, PipelineResults, run_pipeline  # noqa: E402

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


def _write_cache(closes: pd.DataFrame, opens: pd.DataFrame, path: Optional[Path] = None) -> None:
    path = Path(path) if path is not None else CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat({"close": closes, "open": opens}, axis=1).to_parquet(path)


NO_CACHE_BANNER = (
    "No price cache found, showing synthetic demo data. Run scripts/build_price_cache.py "
    "and commit data/prices_cache.parquet for real data."
)
NOT_CACHED_LABEL = "Yahoo Finance (no cache, downloads on demand)"
FAILURE_TTL = 600  # seconds a failed download is remembered


def cache_exists() -> bool:
    return CACHE_PATH.exists()


def show_demo_toggle() -> bool:
    """The synthetic-data switch is for development: hidden on the public app unless the price cache
    is missing (demo is then the only data) or the page is opened with ?dev=1."""
    return (not cache_exists()) or st.query_params.get("dev") == "1"


@st.cache_data(show_spinner=False)
def _demo_prices() -> Tuple[pd.DataFrame, pd.DataFrame]:
    from demo_data import make_prices

    return make_prices()


@st.cache_data(show_spinner=False)
def _file_prices(path: str, mtime: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return _read_cache()


@st.cache_data(show_spinner=False, ttl=FAILURE_TTL)
def _download_prices():
    """Download once per TTL. Returns (closes, opens, error); failures are cached as
    a value so reruns do not retry the download."""
    from data import load_prices

    cfg = StrategyConfig.default()
    try:
        closes, opens = load_prices(list(cfg.tickers), cfg.start_date, cfg.end_date)
        if closes.empty:
            raise ValueError("Yahoo Finance returned no data")
        _write_cache(closes, opens)
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)
    return closes, opens, None


def get_prices(use_demo: bool) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (closes, opens, source_label). Raises DataUnavailable."""
    if use_demo:
        closes, opens = _demo_prices()
        return closes.copy(), opens.copy(), DEMO_LABEL

    if CACHE_PATH.exists():
        closes, opens = _file_prices(str(CACHE_PATH), CACHE_PATH.stat().st_mtime)
        return closes.copy(), opens.copy(), REAL_LABEL

    closes, opens, err = _download_prices()
    if err is not None:
        raise DataUnavailable(
            f"Could not download price data (no cache found and Yahoo Finance is unreachable): {err}"
        )
    return closes, opens, REAL_LABEL


def _clear_price_caches() -> None:
    _demo_prices.clear()
    _file_prices.clear()
    _download_prices.clear()


get_prices.clear = _clear_price_caches  # type: ignore[attr-defined]


@st.cache_data(show_spinner=False, max_entries=20, ttl=3600)
def _cached_results(config: StrategyConfig, use_demo: bool) -> PipelineResults:
    closes, opens, _ = get_prices(use_demo)
    try:
        return run_pipeline(config, prices=(closes, opens))
    except NoPriceDataError as exc:
        # must come before the RuntimeError branch: NoPriceDataError is a RuntimeError
        raise DataUnavailable(str(exc)) from exc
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
    # With no price cache, default to demo data so a fresh deployment never tries Yahoo.
    use_demo = bool(st.session_state.setdefault("use_demo", not cache_exists()))
    return use_demo and show_demo_toggle()  # a hidden toggle can never leave demo data switched on


def source_label() -> str:
    """Label for the current source. Never downloads."""
    if get_use_demo():
        return DEMO_LABEL
    return REAL_LABEL if cache_exists() else NOT_CACHED_LABEL


def show_unexpected_error(exc: BaseException) -> None:
    st.error("Something went wrong while computing the results. Try again, or switch data source in the sidebar.")
    with st.expander("Error details"):
        st.code(f"{type(exc).__name__}: {exc}")


def load_results_or_stop(progress: Optional[Callable[[str, float], None]] = None) -> PipelineResults:
    """Results for the current session config/source, or a friendly message + st.stop()."""
    try:
        return get_results(get_config(), get_use_demo(), progress)
    except DataUnavailable as exc:
        st.error(str(exc))
        if show_demo_toggle():
            st.info("Switch on 'Use synthetic demo data' in the sidebar to explore the app offline.")
        st.stop()
    except PipelineEmpty as exc:
        st.warning(str(exc))
        st.info("Adjust the strategy parameters in the Strategy lab.")
        st.stop()
    except Exception as exc:  # noqa: BLE001 - safety net: never show a raw traceback
        show_unexpected_error(exc)
        st.stop()
