from dataclasses import dataclass
from typing import Tuple

# IMP DATES
START_DATE = "2015-01-01"
END_DATE   = "2024-01-01"
IN_SAMPLE_END = "2020-12-31"
OUT_OF_SAMPLE_START = "2021-01-01"

# TICKERS
STOCK_TICKERS = [
    # tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "AVGO",
    "AMD", "ADBE", "CRM", "ORCL", "V", "MA",
    # finance
    "JPM", "BAC", "WFC", "C", "GS", "MS",
    "AXP", "BLK", "SCHW", "SPGI", "PGR",
    # retail
    "WMT", "HD", "TGT", "PG", "KO",
    "PEP", "NKE", "MCD", "SBUX", "BABA", "DIS"
]

# ROLLING WINDOWS
ROLLING_BETA = 60
ZSCORE_WINDOW = 60
VOL_WINDOW = 60  # rolling window of the spread std used for position sizing

# SIGNAL THRESHOLDS
ENTRY_Z = 2.0
EXIT_Z = 0.5

# CAPITAL INFO
CAPITAL = 100_000
RISK_PER_TRADE = 0.01

# HALF LIFE FILTER INFO
MIN_HALF_LIFE = 20
MAX_HALF_LIFE = 250

# CLUSTERING
PCA_VARIANCE_THRESHOLD = 0.95

# COINTEGRATINO INFO
MIN_COINT_OBS = 30 # min observations required for coint test
PVAL_THRESHOLD = 0.05 # p-value threshold for cointegration test
MAX_HURST_EXPONENT = 0.45

# STOP LOSS
STOP_LOSS_Z_THRESHOLD = 4.0 # z-score threshold for stop loss
STOP_EXIT_FACTOR = 3.0 # exit if position held for > (3 * half_life days)

# TRANSACTION FEES
COMMISSION_BPS = 1.5 # commission in basis points (1.5 bps = 0.015%)


# STRATEGY CONFIG (immutable + hashable, so it can be used as a cache key)
@dataclass(frozen=True)
class StrategyConfig:
    start_date: str = START_DATE
    end_date: str = END_DATE
    in_sample_end: str = IN_SAMPLE_END
    out_of_sample_start: str = OUT_OF_SAMPLE_START
    tickers: Tuple[str, ...] = tuple(STOCK_TICKERS)
    rolling_beta: int = ROLLING_BETA
    zscore_window: int = ZSCORE_WINDOW
    vol_window: int = VOL_WINDOW
    entry_z: float = ENTRY_Z
    exit_z: float = EXIT_Z
    capital: float = CAPITAL
    risk_per_trade: float = RISK_PER_TRADE
    min_half_life: float = MIN_HALF_LIFE
    max_half_life: float = MAX_HALF_LIFE
    pca_variance_threshold: float = PCA_VARIANCE_THRESHOLD
    min_coint_obs: int = MIN_COINT_OBS
    pval_threshold: float = PVAL_THRESHOLD
    max_hurst_exponent: float = MAX_HURST_EXPONENT
    stop_loss_z_threshold: float = STOP_LOSS_Z_THRESHOLD
    stop_exit_factor: float = STOP_EXIT_FACTOR
    commission_bps: float = COMMISSION_BPS
    n_clusters: int = 6
    # opt-in strategy experiments; defaults reproduce the original behaviour exactly
    selection_spread: str = "rolling"  # "rolling" (current) | "static" (Engle-Granger residual)
    multiple_testing: str = "none"     # "none" (current) | "bh" (Benjamini-Hochberg across all clusters)
    fdr_alpha: float = 0.05            # FDR level used when multiple_testing == "bh"
    warm_start: bool = False           # use in-sample tail as warm-up history for out-of-sample rolling stats

    def __post_init__(self) -> None:
        if self.selection_spread not in ("rolling", "static"):
            raise ValueError(f"selection_spread must be 'rolling' or 'static', got {self.selection_spread!r}")
        if self.multiple_testing not in ("none", "bh"):
            raise ValueError(f"multiple_testing must be 'none' or 'bh', got {self.multiple_testing!r}")
        # normalise lists to tuples so the config stays hashable
        if not isinstance(self.tickers, tuple):
            object.__setattr__(self, "tickers", tuple(self.tickers))

    @classmethod
    def default(cls) -> "StrategyConfig":
        return cls()
