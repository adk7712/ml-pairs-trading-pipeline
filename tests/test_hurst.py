"""Tests for hurst.compute_hurst and the pipeline's Hurst filter."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from hurst import compute_hurst  # noqa: E402

N = 1500
IDX = pd.bdate_range("2018-01-01", periods=N)


def _ar1(phi, seed, n=N):
    e = np.random.default_rng(seed).normal(size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _dt(x):
    return pd.Series(x, index=IDX[: len(x)])


def test_random_walk_h_near_half_with_datetime_index():
    # Regression: with a DatetimeIndex the old code aligned slices by label,
    # all diffs were 0 and the result was NaN.
    hs = []
    for seed in range(10):
        h = compute_hurst(_dt(np.cumsum(np.random.default_rng(seed).normal(size=N))))
        assert isinstance(h, float) and math.isfinite(h)
        hs.append(h)
    assert abs(np.mean(hs) - 0.5) < 0.07


def test_mean_reverting_ar1_is_low():
    for phi in (0.8, 0.85, 0.9):
        h = compute_hurst(_dt(_ar1(phi, seed=1)))
        assert h is not None and h < 0.3


def test_trending_series_is_high():
    # cumulative sum of positively autocorrelated returns
    hs = [compute_hurst(_dt(np.cumsum(_ar1(0.8, seed=s)))) for s in range(5)]
    assert min(hs) > 0.55


def test_ordering_mean_reverting_lt_random_walk_lt_trending():
    rw = compute_hurst(_dt(np.cumsum(np.random.default_rng(0).normal(size=N))))
    mr = compute_hurst(_dt(_ar1(0.85, 0)))
    tr = compute_hurst(_dt(np.cumsum(_ar1(0.8, 0))))
    assert mr < rw < tr


def test_unavailable_cases_return_none():
    assert compute_hurst(_dt(np.full(N, 3.0))) is None  # constant
    assert compute_hurst(_dt(np.arange(10.0))) is None  # too short
    assert compute_hurst(pd.Series(np.full(N, np.nan), index=IDX)) is None
    assert compute_hurst(pd.Series([], dtype=float)) is None


def test_never_nan():
    cases = [_dt(_ar1(0.5, 2)), _dt(np.full(N, 1.0)), _dt(np.arange(float(N))),
             pd.Series(np.full(N, np.nan), index=IDX),
             _dt(np.r_[np.nan, np.cumsum(np.random.default_rng(5).normal(size=N - 1))])]
    for s in cases:
        h = compute_hurst(s)
        assert h is None or (isinstance(h, float) and math.isfinite(h))


def test_pipeline_rejects_pair_with_unavailable_hurst(monkeypatch):
    import pipeline
    from config import StrategyConfig
    from synthetic_data import make_prices

    cfg = StrategyConfig.default()
    base = pipeline.run_pipeline(cfg, prices=make_prices())
    assert (base.funnel["step"] == "hurst_rejected").any()  # filter is exercised
    assert (base.funnel["step"] == "passed_all_filters").sum() >= 3

    # Hurst unavailable -> every pair that reached the Hurst step is rejected.
    monkeypatch.setattr(pipeline, "compute_hurst", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="No pairs passed"):
        pipeline.run_pipeline(cfg, prices=make_prices())

    closes, _ = make_prices()
    clusters = {1: ["KO", "PEP", "MCD", "NKE"]}
    stats = []
    passed = pipeline._get_cluster_pairs(1, clusters[1], closes, stats, cfg)
    steps = [r["step"] for r in stats]
    assert passed == []
    assert "hurst_rejected" in steps and "passed_all_filters" not in steps
    assert all(r["hurst"] is None for r in stats if r["step"] == "hurst_rejected")
