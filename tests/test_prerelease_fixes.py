"""Regression tests for the pre-release fixes: empty price data, CLI error exit,
data-layer mapping of NoPriceDataError, and repo-relative default cache path."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main as main_mod  # noqa: E402
import pipeline  # noqa: E402
from app import data_access  # noqa: E402
from config import StrategyConfig  # noqa: E402
from pipeline import NoPriceDataError, run_pipeline  # noqa: E402


def test_run_pipeline_empty_prices_raises_no_price_data():
    with pytest.raises(NoPriceDataError, match="No price data available"):
        run_pipeline(StrategyConfig.default(), prices=(pd.DataFrame(), pd.DataFrame()))


def test_no_price_data_error_is_runtime_error():
    assert issubclass(NoPriceDataError, RuntimeError)


def test_main_exits_1_with_error_line_and_no_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "load_prices", lambda *a, **k: (pd.DataFrame(), pd.DataFrame()))
    with pytest.raises(SystemExit) as exc:
        main_mod.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "ERROR: No price data available" in captured.err
    assert "Traceback" not in captured.err
    assert list(tmp_path.iterdir()) == []  # no output files written


def test_data_layer_maps_no_price_data_to_data_unavailable(monkeypatch):
    def _raise(*a, **k):
        raise NoPriceDataError("No price data available. test")

    monkeypatch.setattr(data_access, "run_pipeline", _raise)
    monkeypatch.setattr(data_access, "get_prices", lambda use_demo: (pd.DataFrame(), pd.DataFrame(), "x"))
    # st.cache_data wraps the function; call the undecorated original when available
    fn = getattr(data_access._cached_results, "__wrapped__", data_access._cached_results)
    with pytest.raises(data_access.DataUnavailable, match="No price data available"):
        fn(StrategyConfig.default(), False)


def test_compare_strategies_default_cache_is_repo_relative():
    from scripts import compare_strategies as cs

    cache = Path(cs.DEFAULT_CACHE)
    assert cache.is_absolute()
    assert ROOT in cache.parents
    assert not str(cache).startswith("/tmp")  # scratch dirs are not repo-relative


def test_no_machine_specific_paths_in_tracked_files():
    out = subprocess.run(
        ["git", "grep", "-n", "-e", "/tmp/claude-0", "-e", "/home/user", "--", ".",
         ":(exclude)tests/test_prerelease_fixes.py"],
        cwd=ROOT, capture_output=True, text=True,
    )
    # git grep exits 1 when nothing matches
    assert out.returncode in (0, 1), out.stderr
    assert out.stdout == ""
