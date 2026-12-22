"""Equivalence tests: the refactored pipeline must reproduce the original outputs.

Golden files in tests/golden/ now pin the post-Hurst-fix pipeline (regenerate with
tests/regenerate_golden.py). They were originally produced by the ORIGINAL main.main() (commit
c6524fb, buggy Hurst) via tests/make_golden.py.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
GOLDEN_DIR = TESTS_DIR / "golden"

# Make the sibling fixture importable regardless of pytest's rootdir/import mode.
sys.path.insert(0, str(TESTS_DIR))
from synthetic_data import make_prices  # noqa: E402

EXPECTED_STAGES = ["load", "cluster", "pairs", "backtest", "done"]
METRIC_KEYS = ["sharpe", "max_drawdown_pct", "total_pnl", "active_days"]
# Tolerances are deliberately a little loose: last-digit floating point differences
# (~1e-12 dollars) appear between CPUs / BLAS builds (seen on GitHub Actions runners).
# A real behaviour change moves PnL by far more than 1e-8 dollars.
FRAME_TOL = dict(rtol=1e-6, atol=1e-8)
METRIC_REL_TOL = 1e-6


def _read_golden_csv(name: str, index_col=None) -> pd.DataFrame:
    df = pd.read_csv(GOLDEN_DIR / name, index_col=index_col)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip-equivalent form: parse dates and drop index labels."""
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="module")
def run_result():
    from pipeline import run_pipeline
    from config import StrategyConfig

    return run_pipeline(StrategyConfig.default(), prices=make_prices())


@pytest.fixture(scope="module")
def golden_metrics():
    with open(GOLDEN_DIR / "metrics.json") as fh:
        return json.load(fh)


def test_trade_log_matches_golden(run_result):
    expected = _read_golden_csv("trade_log.csv")
    actual = _normalise(run_result.trade_log).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_index_type=False,
        check_exact=False,
        **FRAME_TOL,
    )


def test_funnel_matches_golden(run_result):
    expected = _read_golden_csv("trade_funnel.csv")
    actual = _normalise(run_result.funnel).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual,
        expected.reset_index(drop=True),
        check_dtype=False,
        check_index_type=False,
        check_exact=False,
        **FRAME_TOL,
    )


def test_pair_summary_matches_golden(run_result):
    # pair_summary is indexed by the "pair" column, sorted by total_pnl desc.
    expected = _read_golden_csv("pair_summary.csv", index_col=0)
    actual = run_result.pair_summary
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_index_type=False,
        check_exact=False,
        check_names=False,
        **FRAME_TOL,
    )


def test_metrics_match_golden(run_result, golden_metrics):
    assert set(golden_metrics) == set(METRIC_KEYS)
    for key in METRIC_KEYS:
        assert run_result.metrics[key] == pytest.approx(
            golden_metrics[key], rel=METRIC_REL_TOL
        ), key


def test_run_pipeline_writes_no_files(tmp_path, monkeypatch):
    from pipeline import run_pipeline
    from config import StrategyConfig

    monkeypatch.chdir(tmp_path)
    run_pipeline(StrategyConfig.default(), prices=make_prices())
    assert list(tmp_path.iterdir()) == []


def test_progress_reports_stages_in_order():
    from pipeline import run_pipeline
    from config import StrategyConfig

    stages = []

    def progress(stage, *args, **kwargs):
        stages.append(stage)

    run_pipeline(StrategyConfig.default(), prices=make_prices(), progress=progress)

    # collapse consecutive repeats (a stage may report several updates)
    collapsed = [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s]
    assert collapsed == EXPECTED_STAGES


def test_default_config_is_hashable():
    from config import StrategyConfig

    cfg = StrategyConfig.default()
    assert isinstance(hash(cfg), int)
    assert hash(cfg) == hash(StrategyConfig.default())
