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
    import os

    import data
    from app import data_access
    from config import StrategyConfig

    cfg = StrategyConfig.default()
    path = Path(data_access.CACHE_PATH)
    print(f"Downloading {len(cfg.tickers)} tickers ({cfg.start_date} to {cfg.end_date}) ...")
    tmp = path.with_name(path.name + ".tmp")
    try:
        closes, opens = data.load_prices(list(cfg.tickers), cfg.start_date, cfg.end_date)
        if closes.empty:
            raise ValueError("Yahoo Finance returned no data")
        data_access._write_cache(closes, opens, tmp)
        os.replace(tmp, path)  # atomic: the old cache is only replaced on success
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        print(f"\nERROR: could not refresh the price cache ({exc}). Any existing cache was left untouched.\n"
              "Check your internet connection (Yahoo Finance may block some networks) "
              "and try again.", file=sys.stderr)
        return 1

    data_access.get_prices.clear()
    print(f"Tickers:    {closes.shape[1]}")
    print(f"Date range: {closes.index.min().date()} to {closes.index.max().date()} ({len(closes)} rows)")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
