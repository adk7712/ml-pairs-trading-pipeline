"""Tests for the engine review fixes: reports dir creation, stop-loss re-entry block, no-trade guard."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline
import signals
from config import StrategyConfig
from signals import generate_signals, zscore
from demo_data import make_prices


def _old_signals(spread, window, entry_z, exit_z, half_life, stop_loss_z, stop_exit_factor):
    """Reference copy of the pre-fix logic (no re-entry block)."""
    z = zscore(spread, window)
    sig = pd.Series(0, index=z.index, dtype=int)
    pos, days = 0, 0
    max_days = int(half_life * stop_exit_factor) if half_life else None
    for t in range(1, len(z)):
        if pd.isna(z.iloc[t]):
            sig.iloc[t] = pos
            days = days + 1 if pos else 0
            continue
        days = days + 1 if pos else 0
        if pos and max_days is not None and days > max_days:
            pos, days = 0, 0
            continue
        if pos and abs(z.iloc[t]) > stop_loss_z:
            pos, days = 0, 0
            continue
        if z.iloc[t] > entry_z and pos == 0:
            pos, days = -1, 0
        elif z.iloc[t] < -entry_z and pos == 0:
            pos, days = 1, 0
        elif abs(z.iloc[t]) < exit_z and pos:
            pos, days = 0, 0
        sig.iloc[t] = pos
    return sig


def test_main_creates_reports_on_fresh_cwd(tmp_path, monkeypatch):
    import main
    monkeypatch.chdir(tmp_path)
    closes, opens = make_prices()
    real_run = main.run_pipeline
    monkeypatch.setattr(main, "run_pipeline",
                        lambda cfg, progress=None: real_run(cfg, prices=(closes.copy(), opens.copy()), progress=progress))
    main.main()
    for f in ("trade_log.csv", "trade_funnel.csv", "pair_summary.csv"):
        assert (tmp_path / f).is_file()
    pngs = list((tmp_path / "reports").glob("*.png"))
    assert len(pngs) >= 7
    assert list((tmp_path / "reports" / "pair_dynamics").glob("*.png"))


def test_plot_creates_parent_dir(tmp_path):
    import visualizations as viz
    out = tmp_path / "nested" / "dir" / "eq.png"
    viz.plot_equity_curve(pd.Series(np.random.default_rng(0).normal(size=50),
                                    index=pd.date_range("2020", periods=50)), 1000.0, str(out))
    assert out.is_file()


def _blowout_spread():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 300)
    base[150:185] += 2.0 * 1.2 ** np.arange(35)  # explosive blow-out: |z| stays above the stop
    return pd.Series(base, index=pd.date_range("2020", periods=300))


def test_no_reentry_after_stop_until_exit_band():
    window, entry, exit_, stop = 60, 2.0, 0.5, 4.0
    spread = _blowout_spread()
    z = zscore(spread, window)
    new = generate_signals(spread, window, entry, exit_, half_life=None, stop_loss_z=stop)
    old = _old_signals(spread, window, entry, exit_, None, stop, 1.0)
    # the old logic produces repeated round trips; the new one strictly fewer entries
    entries = lambda s: int(((s != 0) & (s.shift(1, fill_value=0) == 0)).sum())
    assert entries(new) < entries(old)
    # invariant: after any stop (|z|>stop while in position) no entry until |z|<exit
    blocked = False
    prev = 0
    for t in range(1, len(new)):
        zt = z.iloc[t]
        if np.isnan(zt):
            prev = new.iloc[t]
            continue
        if prev != 0 and new.iloc[t] == 0 and abs(zt) > stop:
            blocked = True
        if abs(zt) < exit_:
            blocked = False
        if blocked:
            assert new.iloc[t] == 0
        prev = new.iloc[t]


def test_time_stop_blocks_reentry():
    # persistent z > entry but never inside exit band: time stop should not be followed by instant re-entry
    rng = np.random.default_rng(2)
    s = pd.Series(np.r_[rng.normal(0, 1, 40), np.linspace(0, 6, 60) + rng.normal(0, 0.05, 60)],
                  index=pd.date_range("2020", periods=100))
    sig = generate_signals(s, 20, 1.5, 0.3, half_life=3, stop_loss_z=50.0, stop_exit_factor=1.0)
    old = _old_signals(s, 20, 1.5, 0.3, 3, 50.0, 1.0)
    chg = lambda x: int((x.diff().abs() > 0).sum())
    assert chg(sig) < chg(old)


def test_signals_unchanged_without_stops():
    rng = np.random.default_rng(3)
    x = np.zeros(400)
    for i in range(1, 400):
        x[i] = 0.9 * x[i - 1] + rng.normal()
    s = pd.Series(x, index=pd.date_range("2020", periods=400))
    new = generate_signals(s, 30, 1.5, 0.3, half_life=None, stop_loss_z=1e9)
    old = _old_signals(s, 30, 1.5, 0.3, None, 1e9, 1.0)
    assert (new != 0).any()
    pd.testing.assert_series_equal(new, old)


def test_no_trades_raises_runtime_error(monkeypatch):
    closes, opens = make_prices()
    monkeypatch.setattr(pipeline, "generate_signals",
                        lambda spread, *a, **k: pd.Series(0, index=spread.index, dtype=int))
    with pytest.raises(RuntimeError, match="No trades generated during backtest."):
        pipeline.run_pipeline(StrategyConfig.default(), prices=(closes, opens))


def test_normal_run_has_finite_sharpe():
    closes, opens = make_prices()
    res = pipeline.run_pipeline(StrategyConfig.default(), prices=(closes, opens))
    assert np.isfinite(res.metrics["sharpe"])
    assert not res.trade_log.empty


def test_vol_window_is_configurable_and_default_unchanged():
    import numpy as np, pandas as pd
    from config import StrategyConfig
    from backtest import backtest

    assert StrategyConfig.default().vol_window == 60
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=200)
    y = pd.Series(100 + rng.normal(0, 1, 200).cumsum(), index=idx)
    x = pd.Series(100 + rng.normal(0, 1, 200).cumsum(), index=idx)
    beta = pd.Series(1.0, index=idx)
    sig = pd.Series(0, index=idx); sig.iloc[100:120] = 1
    a = backtest(y, x, y, x, beta, sig, 100_000.0)[0]
    b = backtest(y, x, y, x, beta, sig, 100_000.0, vol_window=60)[0]
    c = backtest(y, x, y, x, beta, sig, 100_000.0, vol_window=20)[0]
    assert a.equals(b)
    assert not a.equals(c)
