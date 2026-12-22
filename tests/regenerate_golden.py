"""Regenerate tests/golden/* from the CURRENT (post-Hurst-fix) pipeline.

Usage:  python tests/regenerate_golden.py

Runs pipeline.run_pipeline(StrategyConfig.default(), prices=make_prices()) and
writes trade_log.csv, trade_funnel.csv, pair_summary.csv and metrics.json in
the same format main.py produces. (tests/make_golden.py records the original
pre-fix behaviour and is kept for reference only.)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"
GOLDEN_DIR = TESTS_DIR / "golden"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from synthetic_data import make_prices  # noqa: E402
from config import StrategyConfig  # noqa: E402
from pipeline import run_pipeline  # noqa: E402

METRIC_KEYS = ["sharpe", "max_drawdown_pct", "total_pnl", "active_days"]


def main() -> None:
    res = run_pipeline(StrategyConfig.default(), prices=make_prices())
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    res.trade_log.to_csv(GOLDEN_DIR / "trade_log.csv", index=False)
    res.funnel.to_csv(GOLDEN_DIR / "trade_funnel.csv", index=False)
    res.pair_summary.to_csv(GOLDEN_DIR / "pair_summary.csv")
    metrics = {k: (int(res.metrics[k]) if k == "active_days" else float(res.metrics[k]))
               for k in METRIC_KEYS}
    (GOLDEN_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    steps = res.funnel["step"].value_counts().to_dict()
    print("Golden files written to", GOLDEN_DIR)
    print("funnel steps:", steps, "| trades:", len(res.trade_log))
    print("metrics:", metrics)


if __name__ == "__main__":
    main()
