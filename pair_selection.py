import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from config import MIN_COINT_OBS, PVAL_THRESHOLD
import warnings
from typing import List, Sequence, Tuple

def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure. Returns a boolean mask of rejected hypotheses."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="mergesort")
    below = p[order] <= alpha * (np.arange(1, m + 1) / m)
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = np.nonzero(below)[0].max()
        reject[order[: k + 1]] = True
    return reject


def find_pairs_with_pvalues(prices: pd.DataFrame, tickers: List[str], min_obs: int = MIN_COINT_OBS) -> List[Tuple[str, str, float]]:
    """
    Runs the cointegration test on every pair of `tickers` and returns ALL tested pairs
    as (y, x, p-value) (pairs skipped for too few observations or a failed test are omitted).
    """
    results: List[Tuple[str, str, float]] = []

    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            s1, s2 = tickers[i], tickers[j]

            # clean and check length of series before cointegration test
            y_series: pd.Series = prices[s1].dropna()
            x_series: pd.Series = prices[s2].dropna()

            # align series to ensure they have the same index and length
            aligned_y, aligned_x = y_series.align(x_series, join='inner')

            # drop any nans that might occur due to alignment and ensure they have enough observations
            aligned_y = aligned_y.dropna()
            aligned_x = aligned_x.dropna()

            if len(aligned_y) < min_obs or len(aligned_x) < min_obs:
                warnings.warn(f"Cointegration test for {s1}-{s2} skipped: Insufficient observations after dropping NaNs.")
                continue

            try:
                _, pval, _ = coint(aligned_y, aligned_x) # Use aligned series
                results.append((s1, s2, pval))
            except ValueError as e:
                warnings.warn(f"Cointegration test for {s1}-{s2} failed due to ValueError: {e}")
                continue
            except Exception as e:
                warnings.warn(f"Cointegration test for {s1}-{s2} failed: {e}")
                continue
    return results


def find_pairs(prices: pd.DataFrame, tickers: List[str], pval_threshold: float = PVAL_THRESHOLD, min_obs: int = MIN_COINT_OBS) -> List[Tuple[str, str]]:
    """
    Returns a list of candidate pairs that pass the cointegration test.
    """
    return [(a, b) for a, b, p in find_pairs_with_pvalues(prices, tickers, min_obs=min_obs) if p < pval_threshold]
