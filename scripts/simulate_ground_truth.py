"""Deterministic ground-truth market simulator for evaluating pair-selection logic.

`simulate_market(seed, regime, n_assets)` returns ``(closes, opens, truth)``:

* closes / opens: business-day DataFrames, 2015-01-01 .. 2023-12-29, columns are the real
  tickers of ``StrategyConfig.default().tickers``. All prices are positive (log-price dynamics).
* truth: set of ``frozenset({ticker_a, ticker_b})`` for pairs that are truly cointegrated
  in-sample (log y = c + b * log x + stationary OU residual). ``truth.broken`` is the subset
  that loses the relationship from 2021-01-01 onward in the 'breaking' regime (empty in
  'stable').

Market structure (tickers are randomly shuffled into roles per seed):
  * ~6 groups, each driven by a common stochastic factor (random walk in log price).
  * inside a group, a MIX of pair types with known labels:
      (a) truly cointegrated pairs: x = factor exposure + own random-walk part,
          y = c + b*x + OU residual (half-life drawn uniformly from 15..150 trading days,
          stationary residual sd 3-8% of price);
      (b) correlated but NOT cointegrated assets: factor exposure + independent
          random-walk idiosyncratic part;
  * (c) a few fully independent random walks outside any group.

Regime 'breaking': 40% of the cointegrated pairs (rounded) turn their OU residual into a
random walk (same innovation sd, phi=1) from 2021-01-01 onward. The random numbers are drawn
identically in both regimes, so prices before 2021 are bit-identical across regimes.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import FrozenSet, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import StrategyConfig  # noqa: E402

SIM_START = "2015-01-01"
SIM_END = "2023-12-29"
BREAK_DATE = "2021-01-01"

# group layouts: (n_assets_in_group, n_cointegrated_pairs_in_group). The remaining assets of
# a group are correlated-but-not-cointegrated. Remaining tickers are independent walks.
_GROUP_LAYOUT = [(6, 2), (6, 2), (6, 2), (5, 1), (5, 1), (4, 1)]

FACTOR_VOL = 0.012     # daily vol of the group factor (log)
IDIO_VOL = 0.008       # daily vol of the asset-specific random-walk part (log)
INDEP_VOL = 0.015      # daily vol of independent random walks (log)
OPEN_NOISE = 0.003     # sd of log(open / close) noise


class Truth(set):
    """Set of cointegrated pairs (frozensets of two tickers) with extra metadata."""

    broken: Set[FrozenSet[str]]
    half_lives: dict
    hedge_ratios: dict

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.broken = set()
        self.half_lives = {}
        self.hedge_ratios = {}


def _layout_for(n_assets: int):
    """Scale the group layout down for small n_assets (used by fast tests)."""
    if n_assets >= sum(g for g, _ in _GROUP_LAYOUT) + 2:
        return list(_GROUP_LAYOUT)
    layout, used = [], 0
    for g, k in _GROUP_LAYOUT:
        if used + g > n_assets:
            break
        layout.append((g, k))
        used += g
    return layout


def simulate_market(seed: int, regime: str = "stable", n_assets: int = 34) -> Tuple[pd.DataFrame, pd.DataFrame, Truth]:
    if regime not in ("stable", "breaking"):
        raise ValueError(f"regime must be 'stable' or 'breaking', got {regime!r}")
    tickers_all = list(StrategyConfig.default().tickers)
    if not 4 <= n_assets <= len(tickers_all):
        raise ValueError(f"n_assets must be in [4, {len(tickers_all)}]")

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(SIM_START, SIM_END)
    n = len(idx)
    break_pos = int(idx.searchsorted(pd.Timestamp(BREAK_DATE)))

    order = rng.permutation(len(tickers_all))[:n_assets]
    tickers = [tickers_all[i] for i in order]

    log_prices = {}
    truth = Truth()
    cursor = 0

    layout = _layout_for(n_assets)
    # decide which cointegrated pairs break (40% of all of them, rounded, chosen at random)
    n_coint_total = sum(k for _, k in layout)
    n_break = int(round(0.4 * n_coint_total))
    break_ids = set(rng.permutation(n_coint_total)[:n_break].tolist())
    coint_counter = 0

    for g_size, g_coint in layout:
        members = tickers[cursor: cursor + g_size]
        cursor += g_size
        factor = np.cumsum(rng.normal(0.0, FACTOR_VOL, n))
        pos = 0
        for _ in range(g_coint):
            tx, ty = members[pos], members[pos + 1]
            pos += 2
            # x leg: factor exposure + own random walk
            beta_x = rng.uniform(0.8, 1.2)
            x_log = rng.uniform(3.0, 5.0) + beta_x * factor + np.cumsum(rng.normal(0.0, IDIO_VOL, n))
            # y leg: hedge ratio * x + OU residual
            b = rng.uniform(0.8, 1.2)
            half_life = int(rng.integers(15, 151))
            sd_stat = rng.uniform(0.03, 0.08)
            phi = np.exp(-np.log(2.0) / half_life)
            eps = rng.normal(0.0, sd_stat * np.sqrt(1.0 - phi ** 2), n)
            c = rng.uniform(-0.5, 0.5)
            will_break = (coint_counter in break_ids) and regime == "breaking"
            u = np.zeros(n)
            u[0] = rng.normal(0.0, sd_stat)
            for t in range(1, n):
                p = 1.0 if (will_break and t >= break_pos) else phi
                u[t] = p * u[t - 1] + eps[t]
            log_prices[tx] = x_log
            log_prices[ty] = c + b * x_log + u
            pair = frozenset((tx, ty))
            truth.add(pair)
            truth.half_lives[pair] = half_life
            truth.hedge_ratios[pair] = float(b)
            if coint_counter in break_ids:
                truth.broken.add(pair)
            coint_counter += 1
        # remaining members: correlated, not cointegrated
        for tk in members[pos:]:
            beta = rng.uniform(0.8, 1.2)
            log_prices[tk] = rng.uniform(3.0, 5.0) + beta * factor + np.cumsum(rng.normal(0.0, IDIO_VOL, n))

    # (c) independent random walks
    for tk in tickers[cursor:]:
        log_prices[tk] = rng.uniform(3.0, 5.0) + np.cumsum(rng.normal(0.0002, INDEP_VOL, n))

    # in the stable regime no pair is marked broken
    if regime == "stable":
        truth.broken = set()

    # keep real-ticker column order (config order) for the chosen subset
    cols = [t for t in tickers_all if t in log_prices]
    closes = pd.DataFrame({t: np.exp(log_prices[t]) for t in cols}, index=idx)
    open_noise = np.exp(rng.normal(0.0, OPEN_NOISE, closes.shape))
    opens = closes * open_noise
    return closes, opens, truth


if __name__ == "__main__":
    c, o, t = simulate_market(0, "breaking")
    print(c.shape, len(t), "truth pairs;", len(t.broken), "break in 2021")
    for p in sorted(map(sorted, t)):
        print(p)
