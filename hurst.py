import numpy as np
import pandas as pd
from typing import Optional

_MIN_USABLE_LAGS = 10


def compute_hurst(series: pd.Series, max_lags: int = 100) -> Optional[float]:
    """Estimate the Hurst exponent from the scaling of lagged differences.

    Convention: tau(lag) = std(x[t+lag] - x[t]) scales as lag**H, so H is the
    slope of log(tau) against log(lag). H = 0.5 for a random walk, H < 0.5
    for a mean-reverting series, H > 0.5 for a trending series.

    Works on a plain numpy array (no pandas index alignment). Returns a float,
    or None when the estimate is unavailable (too short, constant, non-finite).
    Never returns NaN.
    """
    if not isinstance(series, pd.Series) or series.empty:
        return None

    x = np.asarray(series.dropna(), dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return None

    try:
        max_lags = min(max_lags, len(x) // 2)
        log_lags, log_tau = [], []
        for lag in range(2, max_lags):
            tau = np.std(x[lag:] - x[:-lag])
            if tau > 0 and np.isfinite(tau):
                log_lags.append(np.log(lag))
                log_tau.append(np.log(tau))

        if len(log_lags) < _MIN_USABLE_LAGS:
            return None

        h = float(np.polyfit(log_lags, log_tau, 1)[0])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None

    return h if np.isfinite(h) else None
