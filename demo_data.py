"""Deterministic synthetic price data: demo data for the app (when no price cache exists)
and the fixture for the pipeline tests.

Tickers are grouped into clusters that share a common stochastic trend
(random walk factor). Each ticker's log price is ``beta_i * factor_g + u_i``
where ``u_i`` is an Ornstein-Uhlenbeck (mean-reverting) idiosyncratic
component. Pairs inside a group are therefore cointegrated with a stationary
spread, which lets the pipeline's cointegration / half-life / Hurst filters
accept a handful of pairs.
"""

import numpy as np
import pandas as pd

# Same 34 tickers as STOCK_TICKERS in the original config.py (commit c6524fb).
# Hard-coded so the fixture does not depend on the module under refactor.
SYNTH_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "AVGO",
    "AMD", "ADBE", "CRM", "ORCL", "V", "MA",
    "JPM", "BAC", "WFC", "C", "GS", "MS",
    "AXP", "BLK", "SCHW", "SPGI", "PGR",
    "WMT", "HD", "TGT", "PG", "KO",
    "PEP", "NKE", "MCD", "SBUX", "BABA", "DIS",
]

START = "2015-01-01"
END = "2023-12-29"

# Index-based groups of tickers that share a common trend (3-5 tickers each).
GROUPS = [
    [0, 1, 2, 3, 4],      # tech megacaps
    [6, 7, 8, 9],         # software
    [12, 13, 14, 15],     # banks
    [16, 17, 18, 19],     # brokers / exchanges
    [23, 24, 25, 26],     # staples / retail
    [27, 28, 29, 30],     # restaurants / leisure
]


def _ou_path(rng: np.random.Generator, n: int, half_life: float,
             eps_sd: float) -> np.ndarray:
    """Discrete Ornstein-Uhlenbeck path with the given half-life (in days)."""
    phi = np.exp(-np.log(2.0) / half_life)
    eps = rng.normal(0.0, eps_sd, n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + eps[t]
    return u


def make_prices(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(closes, opens)`` business-day DataFrames, all prices positive.

    Both frames share the same index (business days from START to END) and
    the same 34 columns in ``SYNTH_TICKERS`` order.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(START, END)
    n = len(idx)

    log_prices = np.zeros((n, len(SYNTH_TICKERS)))
    grouped = set()

    for g in GROUPS:
        factor = np.cumsum(rng.normal(0.0, 0.012, n))  # common stochastic trend
        for i in g:
            grouped.add(i)
            beta = rng.uniform(0.8, 1.2)
            level = rng.uniform(3.0, 5.0)  # ln(price) starting level
            u = _ou_path(rng, n, half_life=rng.uniform(25.0, 60.0), eps_sd=0.012)
            log_prices[:, i] = level + beta * factor + u

    # Remaining (ungrouped) tickers: independent random walks with drift.
    for i in range(len(SYNTH_TICKERS)):
        if i in grouped:
            continue
        steps = rng.normal(0.0002, 0.015, n)
        log_prices[:, i] = rng.uniform(3.0, 5.0) + np.cumsum(steps)

    closes = pd.DataFrame(np.exp(log_prices), index=idx, columns=SYNTH_TICKERS)

    # Opens: previous close with a small multiplicative noise (strictly positive).
    shifted = closes.shift(1).bfill()
    noise = np.exp(rng.normal(0.0, 0.002, closes.shape))
    opens = pd.DataFrame(shifted.values * noise, index=idx, columns=SYNTH_TICKERS)

    return closes, opens
