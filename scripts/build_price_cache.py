"""Download real prices for the default strategy config and write the cache.

Usage (from the repo root):  python scripts/build_price_cache.py
The resulting data/prices_cache.parquet can be committed for hosted deployments.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from app import data_access
    from config import StrategyConfig

    cfg = StrategyConfig.default()
    print(f"Downloading {len(cfg.tickers)} tickers ({cfg.start_date} to {cfg.end_date}) ...")
    try:
        data_access.get_prices.clear()
        closes, _opens, _label = data_access.get_prices(False)
    except data_access.DataUnavailable as exc:
        print(f"\nERROR: {exc}\n"
              "Check your internet connection (Yahoo Finance may block some networks) "
              "and try again.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: unexpected failure: {exc}", file=sys.stderr)
        return 1

    path = data_access.CACHE_PATH
    print(f"Tickers:    {closes.shape[1]}")
    print(f"Date range: {closes.index.min().date()} to {closes.index.max().date()} ({len(closes)} rows)")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
