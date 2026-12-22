import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import charts, data_access  # noqa: E402
from config import StrategyConfig  # noqa: E402


@pytest.fixture(scope="module")
def res():
    return data_access.get_results(StrategyConfig.default(), True)


def test_get_results_cached(res):
    again = data_access.get_results(StrategyConfig.default(), True)
    assert again is res or again.metrics == res.metrics
    assert data_access.get_prices(True)[2].startswith("DEMO")


def test_pipeline_empty_is_friendly():
    cfg = StrategyConfig(pval_threshold=1e-12)
    with pytest.raises(data_access.PipelineEmpty):
        data_access.get_results(cfg, True)


FIGS = ["equity_drawdown_fig", "pnl_hist_fig", "pnl_by_pair_fig", "cluster_scatter_fig", "funnel_fig"]


@pytest.mark.parametrize("name", FIGS)
def test_figs(res, name):
    assert isinstance(getattr(charts, name)(res), go.Figure)


def test_tables_and_summary(res):
    counts = charts.funnel_counts(res)
    assert [n for _, n in counts] == sorted((n for _, n in counts), reverse=True)
    assert isinstance(charts.rejected_pairs_table(res), pd.DataFrame)
    pairs = charts.pair_list(res)
    assert len(pairs) == len(res.pair_summary)
    s = charts.summary_metrics(res)
    assert s["n_pairs"] == len(res.passed_pairs) and s["capital"] == res.config.capital


def test_pair_functions(res):
    pairs = charts.pair_list(res)
    for pair in (pairs[0], pairs[-1], pairs[len(pairs) // 2]):
        assert isinstance(charts.pair_prices_fig(res, pair), go.Figure)
        assert isinstance(charts.pair_zscore_fig(res, pair), go.Figure)
        st = charts.pair_stats(res, pair)
        assert {"half_life", "hurst", "num_trades", "active_days", "total_pnl"} <= set(st)
        t = charts.pair_trades_table(res, pair)
        assert (t["exit_date"] >= t["entry_date"]).all()
        assert t["entry_date"].is_monotonic_increasing
        assert t["pnl"].sum() == pytest.approx(
            res.trade_log.loc[res.trade_log["pair"] == pair, "pnl"].sum(), rel=1e-6, abs=1e-6
        )
        assert st["num_trades"] == len(t)


def test_trade_pnl_reconciles(res):
    pair = charts.pair_list(res)[0]
    t = charts.pair_trades_table(res, pair)
    total = res.pair_summary.loc[pair, "total_pnl"]
    # rows while flat carry no pnl, so round trips should sum to (almost) the pair total
    assert t["pnl"].sum() == pytest.approx(total, rel=1e-6, abs=1e-6)


def test_app_runs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.query_params["dev"] = "1"  # the demo switch is only available in dev mode
    at.session_state["use_demo"] = True
    at.run()
    assert not at.exception


def test_pair_zscore_threshold_labels(res):
    pair = charts.pair_list(res)[0]
    fig = charts.pair_zscore_fig(res, pair)
    texts = [a.text for a in fig.layout.annotations]
    assert "new text" not in texts
    labels = [t for t in texts if t and any(w in t for w in ("Stop", "Entry", "Exit"))]
    assert len(labels) == 6
