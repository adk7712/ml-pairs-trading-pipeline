import os
import sys

import pandas as pd

from config import StrategyConfig
from pipeline import PipelineResults, run_pipeline
import visualizations as viz


def _print_progress(stage: str, fraction: float) -> None:
    if fraction == 0.0 and stage == "pairs":
        print("\nFINDING PAIRS")
    elif fraction == 0.0 and stage == "backtest":
        print("\nBACKTESTING")


def _write_reports(results: PipelineResults) -> None:
    cfg = results.config
    # reports/ is gitignored, so it does not exist on a fresh clone
    os.makedirs(os.path.join("reports", "pair_dynamics"), exist_ok=True)
    results.trade_log.to_csv("trade_log.csv", index=False)
    results.funnel.to_csv("trade_funnel.csv", index=False)
    results.pair_summary.to_csv("pair_summary.csv")

    viz.plot_clusters(results.pca_df, results.clusters)
    viz.plot_equity_curve(results.portfolio_pnl, cfg.capital)
    viz.plot_daily_pnl_histogram(results.portfolio_pnl)
    viz.plot_pnl_by_pair(results.pair_summary)
    viz.plot_sharpe_by_pair(results.pair_summary)
    viz.plot_pair_funnel(results.funnel)
    viz.plot_half_life_distribution(results.funnel)

    # take top 5 pairs and plot them
    top_5_pairs: pd.Index = results.pair_summary.head(5).index
    for pair in top_5_pairs:
        viz.plot_individual_pair_dynamics(pair, results.prices_out, results.trade_log, cfg.rolling_beta, cfg.zscore_window)


def main() -> None:
    config = StrategyConfig.default()
    try:
        results = run_pipeline(config, progress=_print_progress)
    except RuntimeError as exc:  # NoPriceDataError, "No pairs passed...", "No trades generated..."
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    n_pairs = len(results.passed_pairs)
    print(f"Allocated ${config.capital / n_pairs:,.2f} per pair across {n_pairs} pairs.")

    m = results.metrics
    print("\nOUTCOME")
    print(f"Sharpe       : {m['sharpe']:.2f}")
    print(f"Max Drawdown : {m['max_drawdown_pct']:.2%}")
    print(f"Total PnL    : {m['total_pnl']:,.0f}")
    print(f"Trades       : {m['active_days']}")

    _write_reports(results)
    print("Visualizations saved to 'reports/' directory.")

if __name__ == "__main__":
    main()
