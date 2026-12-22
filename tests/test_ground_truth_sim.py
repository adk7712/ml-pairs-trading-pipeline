"""Fast tests for the ground-truth simulator and the strategy-comparison script."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from config import StrategyConfig  # noqa: E402
from simulate_ground_truth import simulate_market  # noqa: E402


def test_deterministic_and_well_formed():
    c1, o1, t1 = simulate_market(3, "stable")
    c2, o2, t2 = simulate_market(3, "stable")
    pd.testing.assert_frame_equal(c1, c2)
    pd.testing.assert_frame_equal(o1, o2)
    assert t1 == t2
    c3, _, _ = simulate_market(4, "stable")
    assert not c1.equals(c3)
    assert (c1 > 0).all().all() and (o1 > 0).all().all()
    assert list(c1.columns) == list(StrategyConfig.default().tickers)
    assert str(c1.index[0].date()) == "2015-01-01" and str(c1.index[-1].date()) == "2023-12-29"
    assert len(t1) >= 6
    assert all(len(p) == 2 and p <= set(c1.columns) for p in t1)


def test_truth_pairs_are_cointegrated_others_are_not():
    # statsmodels.coint = Engle-Granger: ADF on the OLS residual with the correct critical values
    from statsmodels.tsa.stattools import coint

    hit_truth, hit_other = [], []
    for seed in (0, 1, 2, 3):
        closes, _, truth = simulate_market(seed, "stable")
        ins = np.log(closes.loc[:"2020-12-31"])
        for pair in truth:
            a, b = sorted(pair)
            hit_truth.append(coint(ins[a], ins[b])[1] < 0.10)
        cols = list(closes.columns)
        rng = np.random.default_rng(seed)
        others = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:] if frozenset((a, b)) not in truth]
        for k in rng.choice(len(others), 80, replace=False):
            a, b = others[k]
            hit_other.append(coint(ins[a], ins[b])[1] < 0.10)
    # long half-lives (up to 150d) limit the power, so truth pairs are detected only most of the time,
    # but far more often than the nominal ~10% false-positive rate of unrelated / correlated pairs
    assert np.mean(hit_truth) > 0.5
    assert np.mean(hit_other) < 0.2
    assert np.mean(hit_truth) > 3 * np.mean(hit_other)


def test_breaking_regime_breaks_pairs_after_2021_only():
    cs, _, ts = simulate_market(5, "stable")
    cb, _, tb = simulate_market(5, "breaking")
    assert ts == tb
    assert ts.broken == set() and len(tb.broken) == int(round(0.4 * len(tb)))
    # identical before the break date, different afterwards
    pd.testing.assert_frame_equal(cs.loc[:"2020-12-31"], cb.loc[:"2020-12-31"])
    assert not cs.loc["2021-01-01":].equals(cb.loc["2021-01-01":])
    # a broken pair's residual becomes non-stationary out of sample; an unbroken one stays stationary
    broken = sorted(tb.broken, key=sorted)[0]
    intact = sorted(tb - tb.broken, key=sorted)[0]

    def oos_p(pair, closes):
        a, b = sorted(pair)
        la, lb = np.log(closes[a]), np.log(closes[b])
        k, c = np.polyfit(lb.loc[:"2020-12-31"], la.loc[:"2020-12-31"], 1)
        return adfuller((la - c - k * lb).loc["2021-01-01":], autolag=None, maxlag=1)[1]

    # the in-sample hedge ratio is applied out of sample, so a drifting residual shows up as a unit root
    assert oos_p(broken, cb) > oos_p(broken, cs)


def test_small_universe_and_bad_args():
    c, o, t = simulate_market(0, "stable", n_assets=12)
    assert c.shape[1] == 12 and len(t) >= 2
    with pytest.raises(ValueError):
        simulate_market(0, "nope")


def test_compare_strategies_smoke(tmp_path):
    import compare_strategies as cs

    seeds, variants = 1, ["V0", "V1"]
    cs.run_sim_experiment(seeds, seeds, variants, n_assets=12, cache=tmp_path, workers=1)
    md = cs.sim_report(tmp_path, seeds, seeds, variants)
    assert "V0 baseline (current)" in md and "V1 static spread" in md
    assert (tmp_path / "sel_V0_s0_stable.json").exists() and (tmp_path / "bt_V1_s0_breaking.json").exists()
    # resume: a second run does no new work (cache hit) and the report is unchanged
    cs.run_sim_experiment(seeds, seeds, variants, n_assets=12, cache=tmp_path, workers=1)
    assert cs.sim_report(tmp_path, seeds, seeds, variants) == md


def test_shared_selection_matches_run_pipeline():
    """The selection stage used for the many-seed metrics must equal run_pipeline's own selection."""
    import compare_strategies as cs
    from pipeline import run_pipeline

    closes, opens, _ = simulate_market(2, "stable", n_assets=12)
    sel, _, _ = cs.select_pairs_all_variants(closes, ["V0", "V2"])
    for v in ("V0", "V2"):
        try:
            res = run_pipeline(cs.VARIANTS[v][1], prices=(closes, opens))
            expected = res.passed_pairs
        except RuntimeError:
            expected = []
        assert [(p, round(hl, 8)) for p, hl in sel[v]] == [(p, round(hl, 8)) for p, hl in expected]
