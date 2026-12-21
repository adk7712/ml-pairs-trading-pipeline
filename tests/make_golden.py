"""Generate golden outputs from the ORIGINAL pipeline (main.main) on synthetic data.

NOTE: this records the ORIGINAL pre-fix behaviour (commit c6524fb, where the
Hurst filter silently passed every pair because of an index-alignment bug).
tests/golden now pins the POST-FIX behaviour; regenerate it with
tests/regenerate_golden.py instead. Running this script overwrites the goldens
with the old buggy behaviour.

Usage (from anywhere):

    git -C /home/user/ml-pairs-trading-pipeline worktree add --detach /tmp/orig_wt c6524fb
    python tests/make_golden.py /tmp/orig_wt

The first argument is a checkout of the original commit c6524fb. The original
code is imported from that checkout only; nothing is written into it. The
pipeline runs inside a temporary working directory, and the resulting
trade_log.csv, trade_funnel.csv, pair_summary.csv and metrics.json are copied
into tests/golden/.
"""

import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

TESTS_DIR = Path(__file__).resolve().parent
GOLDEN_DIR = TESTS_DIR / "golden"
GOLDEN_FILES = ["trade_log.csv", "trade_funnel.csv", "pair_summary.csv"]

# Import the synthetic fixture before the original code is put on sys.path,
# so that no name in the original checkout shadows it.
sys.path.insert(0, str(TESTS_DIR))
from synthetic_data import make_prices  # noqa: E402


def run_original(orig_repo: Path) -> dict:
    orig_repo = orig_repo.resolve()
    if not (orig_repo / "main.py").is_file():
        raise SystemExit(f"main.py not found in {orig_repo}")

    sys.path.insert(0, str(orig_repo))
    import data  # the original module, from orig_repo
    import main  # the original module, from orig_repo

    closes, opens = make_prices()

    def fake_load_prices(tickers, start, end):
        return closes.copy(), opens.copy()

    data.load_prices = fake_load_prices
    main.load_prices = fake_load_prices

    # Record the per-pair pnl series exactly as the original main() receives them,
    # so the portfolio used for metrics is the original's own series.
    recorded_pnl = []
    original_backtest = main.backtest

    def recording_backtest(*args, **kwargs):
        pnl, trades = original_backtest(*args, **kwargs)
        recorded_pnl.append(pnl)
        return pnl, trades

    main.backtest = recording_backtest

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            os.makedirs("reports", exist_ok=True)
            main.main()
            outputs = {name: Path(tmp, name).read_bytes() for name in GOLDEN_FILES}
            funnel = pd.read_csv(Path(tmp, "trade_funnel.csv"))
        finally:
            os.chdir(cwd)

    # Same metric formulas as the original main.main().
    used = [p for p in recorded_pnl if p.notna().sum() > 0]
    portfolio = pd.concat(used, axis=1).fillna(0).sum(axis=1)
    cum = portfolio.cumsum()
    equity = main.CAPITAL + cum
    running_max = equity.cummax()
    max_dd_pct = (running_max - equity).max() / running_max.max()
    sharpe = portfolio.mean() / portfolio.std() * math.sqrt(252)

    metrics = {
        "sharpe": float(sharpe),
        "max_drawdown_pct": float(max_dd_pct),
        "total_pnl": float(cum.iloc[-1]),
        "active_days": int((portfolio != 0).sum()),
    }
    info = {
        "pairs_selected": int((funnel["step"] == "passed_all_filters").sum()),
        "pairs_backtested": len(used),
        "trades": int(pd.read_csv(io.BytesIO(outputs["trade_log.csv"])).shape[0]),
    }
    return {"outputs": outputs, "metrics": metrics, "info": info}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)

    result = run_original(Path(sys.argv[1]))

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in result["outputs"].items():
        (GOLDEN_DIR / name).write_bytes(content)
    (GOLDEN_DIR / "metrics.json").write_text(
        json.dumps(result["metrics"], indent=2) + "\n"
    )

    print("Golden files written to", GOLDEN_DIR)
    print("info   :", result["info"])
    print("metrics:", json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
