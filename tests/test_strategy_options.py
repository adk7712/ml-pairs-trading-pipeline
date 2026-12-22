"""Tests for the opt-in strategy switches (selection_spread, multiple_testing, warm_start)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_data import make_prices  # noqa: E402

from config import StrategyConfig  # noqa: E402
from pair_selection import benjamini_hochberg, find_pairs, find_pairs_with_pvalues  # noqa: E402
from pipeline import run_pipeline, static_residual_spread, _get_cluster_pairs  # noqa: E402
from signals import generate_signals  # noqa: E402

PRICES = make_prices()
BASE = run_pipeline(StrategyConfig.default(), prices=PRICES)


def test_defaults_unchanged():
    explicit = StrategyConfig(selection_spread="rolling", multiple_testing="none", fdr_alpha=0.05, warm_start=False)
    assert explicit == StrategyConfig.default()
    assert hash(explicit) == hash(StrategyConfig.default())
    res = run_pipeline(explicit, prices=PRICES)
    assert res.metrics == BASE.metrics
    pd.testing.assert_frame_equal(res.funnel, BASE.funnel)


@pytest.mark.parametrize("kw", [{"selection_spread": "x"}, {"multiple_testing": "holm"}])
def test_invalid_enum_values(kw):
    with pytest.raises(ValueError):
        StrategyConfig(**kw)


def test_bh_helper_known_vector():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    # sorted: .005,.01,.03,.04,.5 vs thresholds .01,.02,.03,.04,.05 -> first four rejected
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True, True, True, False]
    # step-up: 0.04 > 0.02 but 0.03 <= 0.03 at rank 3 rejects ranks 1-3
    p2 = [0.001, 0.04, 0.03, 0.9]
    assert benjamini_hochberg(p2, 0.05).tolist() == [True, False, False, False]
    p3 = [0.02, 0.025, 0.03, 0.9]  # rank 3: .03 <= .0375 -> reject first three
    assert benjamini_hochberg(p3, 0.05).tolist() == [True, True, True, False]
    assert benjamini_hochberg([], 0.05).size == 0


def test_find_pairs_matches_pvalues():
    cl = list(PRICES[0].columns[:6])
    prices_in = PRICES[0].loc[:StrategyConfig.default().in_sample_end]
    allp = find_pairs_with_pvalues(prices_in, cl)
    assert [(a, b) for a, b, p in allp if p < 0.05] == find_pairs(prices_in, cl)


def test_bh_selects_subset():
    cfg = replace(StrategyConfig.default(), multiple_testing="bh")
    res = run_pipeline(cfg, prices=PRICES)
    coint_none = BASE.funnel[BASE.funnel.step == "cointegration"].num_pairs.sum()
    coint_bh = res.funnel[res.funnel.step == "cointegration"].num_pairs.sum()
    assert coint_bh <= coint_none
    none_pairs = {p for p, _ in BASE.passed_pairs}
    assert {p for p, _ in res.passed_pairs} <= none_pairs


def _walk_pair(seed, cointegrated, n=1250):
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(0, 0.01, n))
    if cointegrated:
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = 0.97 * u[t - 1] + rng.normal(0, 0.01)
        ly, lx = 4 + f + u, 4 + f
    else:
        ly = 4 + np.cumsum(rng.normal(0, 0.01, n))
        lx = 4 + np.cumsum(rng.normal(0, 0.01, n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Y": np.exp(ly), "X": np.exp(lx)}, index=idx)


def _pass_rate(cointegrated, mode):
    cfg = replace(StrategyConfig.default(), selection_spread=mode)
    ok = 0
    for seed in range(30):
        df = _walk_pair(seed, cointegrated)
        # bypass the cointegration test: feed the pair straight into the HL/Hurst filters
        res = _get_cluster_pairs(0, ["Y", "X"], df, [], cfg, candidate_pairs=[("Y", "X")])
        ok += bool(res)
    return ok / 30


def test_static_selection_stricter_on_independent_walks():
    assert _pass_rate(False, "static") < _pass_rate(False, "rolling")


def test_static_selection_keeps_cointegrated_pair():
    assert _pass_rate(True, "static") >= 0.5


def test_static_residual_in_sample_only_shape():
    df = _walk_pair(1, True)
    r = static_residual_spread(df["Y"], df["X"])
    assert len(r) == len(df) and abs(r.mean()) < 1e-8


def test_warm_start():
    cfg = replace(StrategyConfig.default(), warm_start=True)
    res = run_pipeline(cfg, prices=PRICES)
    oos = pd.Timestamp(cfg.out_of_sample_start)
    assert (res.trade_log["date"] >= oos).all()
    assert res.portfolio_pnl.index[0] >= oos
    assert res.portfolio_pnl.index[0] == res.prices_out.index[0]
    assert res.prices_out.index[0] >= oos
    assert res.trade_log["date"].min() <= BASE.trade_log["date"].min()
    assert res.metrics["active_days"] >= BASE.metrics["active_days"]


def test_generate_signals_start_index():
    rng = np.random.default_rng(0)
    s = pd.Series(np.cumsum(rng.normal(size=400)) * 0.3 + rng.normal(size=400))
    base = generate_signals(s, 20, 1.0, 0.3)
    assert generate_signals(s, 20, 1.0, 0.3, start_index=0).equals(base)
    k = 150
    sig = generate_signals(s, 20, 1.0, 0.3, start_index=k)
    assert (sig.iloc[:k] == 0).all()
    assert (base.iloc[:k] != 0).any()
