from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtest import backtest
from clustering import cluster_assets, get_pca_for_visualization
from config import StrategyConfig
from data import load_prices
from half_life import compute_half_life
from hurst import compute_hurst
from pair_selection import benjamini_hochberg, find_pairs, find_pairs_with_pvalues
from signals import compute_spread, generate_signals

ProgressFn = Callable[[str, float], None]


@dataclass
class PipelineResults:
    config: StrategyConfig
    clusters: Dict[Any, List[str]]
    funnel: pd.DataFrame
    passed_pairs: List[Tuple[Tuple[str, str], Any]]
    trade_log: pd.DataFrame
    pair_summary: pd.DataFrame
    portfolio_pnl: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    metrics: Dict[str, float]
    prices_out: pd.DataFrame
    opens_out: pd.DataFrame
    pca_df: pd.DataFrame


def static_residual_spread(y: pd.Series, x: pd.Series) -> pd.Series:
    """
    Engle-Granger style static spread: residual of OLS log(y) = a + b*log(x) fitted once over the
    given (in-sample) window. Used only for the SELECTION filters when selection_spread="static";
    trading always uses the rolling-beta spread. Uses in-sample data only (no look-ahead).
    """
    ly = np.log(y).dropna()
    lx = np.log(x).dropna()
    ly, lx = ly.align(lx, join="inner")
    b, a = np.polyfit(lx.to_numpy(), ly.to_numpy(), 1)
    return ly - a - b * lx


def _get_cluster_pairs(cluster_id: Any, cluster: List[str], prices_in: pd.DataFrame, funnel_stats: List[Dict[str, Any]], config: StrategyConfig, candidate_pairs: Optional[List[Tuple[str, str]]] = None) -> List[Tuple[Tuple[str, str], Any]]:
    """
    identifies valid pairs within a cluster based on cointegration, half-life, and hurst exponent.
    Returns a list of ((y_ticker, x_ticker), half_life).
    """
    if candidate_pairs is None:
        candidate_pairs = find_pairs(prices_in, cluster, pval_threshold=config.pval_threshold, min_obs=config.min_coint_obs)
    funnel_stats.append({
        "cluster": cluster_id,
        "step": "cointegration",
        "num_pairs": len(candidate_pairs)
    })

    passed_pairs = []
    for y_tkr, x_tkr in candidate_pairs:
        y_in = prices_in[y_tkr]
        x_in = prices_in[x_tkr]

        if config.selection_spread == "static":
            spread_in = static_residual_spread(y_in, x_in)
        else:
            beta_in = (y_in.rolling(config.rolling_beta).cov(x_in) / x_in.rolling(config.rolling_beta).var()).shift(1)
            spread_in = compute_spread(y_in, x_in, beta_in)

        # half life filter
        hl = compute_half_life(spread_in)
        if hl is None or hl < config.min_half_life or hl > config.max_half_life:
            funnel_stats.append({
                "cluster": cluster_id, "pair": f"{y_tkr}-{x_tkr}",
                "step": "half_life_rejected", "half_life": hl
            })
            continue

        # hurst exponent filter
        hurst = compute_hurst(spread_in)
        # unavailable (None / non-finite) Hurst is treated conservatively as rejected
        if hurst is None or not np.isfinite(hurst) or hurst >= config.max_hurst_exponent:
            funnel_stats.append({
                "cluster": cluster_id, "pair": f"{y_tkr}-{x_tkr}",
                "step": "hurst_rejected", "hurst": hurst
            })
            continue

        # if a pair passes all filters
        funnel_stats.append({
            "cluster": cluster_id, "pair": f"{y_tkr}-{x_tkr}",
            "step": "passed_all_filters", "half_life": hl, "hurst": hurst
        })
        passed_pairs.append(((y_tkr, x_tkr), hl))

    return passed_pairs


def _run_backtests(all_passed_pairs: List[Tuple[Tuple[str, str], Any]], prices_out: pd.DataFrame, opens_out: pd.DataFrame, allocated_capital: float, config: StrategyConfig, all_pnl: List[pd.Series], all_trades: List[pd.DataFrame], closes_full: Optional[pd.DataFrame] = None, opens_full: Optional[pd.DataFrame] = None) -> None:
    """
    Runs backtest for all selected pairs using the allocated capital.
    """
    # warm_start: prepend the tail of the in-sample history (strictly before the OOS start) so that
    # rolling beta / z-score / volatility are available on the first OOS day. Warm-up bars are
    # forced flat, so they produce no trades and no PnL; results are trimmed back to OOS dates.
    warm_n = 0
    if config.warm_start and closes_full is not None and opens_full is not None and len(prices_out):
        oos_start = prices_out.index[0]
        n_pre = int((closes_full.index < oos_start).sum())
        warm_n = min(n_pre, config.rolling_beta + max(config.zscore_window, config.vol_window) + 1)
        if warm_n:
            ext_closes = closes_full.iloc[n_pre - warm_n: n_pre + len(prices_out)]
            ext_opens = opens_full.reindex(ext_closes.index)
        else:
            warm_n = 0

    for (y_tkr, x_tkr), hl in all_passed_pairs:
        if warm_n:
            y_out, x_out = ext_closes[y_tkr], ext_closes[x_tkr]
            y_out_open, x_out_open = ext_opens[y_tkr], ext_opens[x_tkr]
        else:
            # Closes for signal generation
            y_out = prices_out[y_tkr]
            x_out = prices_out[x_tkr]

            # Opens for execution
            y_out_open = opens_out[y_tkr]
            x_out_open = opens_out[x_tkr]

        beta_out = (y_out.rolling(config.rolling_beta).cov(x_out) / x_out.rolling(config.rolling_beta).var()).shift(1)
        spread_out = compute_spread(y_out, x_out, beta_out)

        # generate signals using Close prices
        signal = generate_signals(
            spread_out, config.zscore_window, config.entry_z, config.exit_z, half_life=hl,
            stop_loss_z=config.stop_loss_z_threshold, stop_exit_factor=config.stop_exit_factor,
            start_index=warm_n,
        )

        pnl, trades = backtest(
            y_out, x_out, y_out_open, x_out_open, beta_out, signal, allocated_capital,
            risk_per_trade=config.risk_per_trade, commission_bps=config.commission_bps, vol_window=config.vol_window
        )

        if warm_n:
            pnl = pnl.iloc[warm_n - 1:]  # pnl starts at bar 1 of the extended series
            if not trades.empty:
                trades = trades[trades["date"] >= prices_out.index[0]].reset_index(drop=True)

        # a pair that never traded has an empty trades frame: skip it
        if not trades.empty:
            all_pnl.append(pnl)
            trades["pair"] = f"{y_tkr}-{x_tkr}"
            trades["half_life"] = hl
            all_trades.append(trades)


class NoPriceDataError(RuntimeError):
    """The price download (or preloaded price data) is empty."""


def run_pipeline(config: StrategyConfig, prices: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None, progress: Optional[ProgressFn] = None) -> PipelineResults:
    """
    Runs the full pairs-trading pipeline. Pure computation: no printing, plotting or file output.
    `prices` is an optional preloaded (closes, opens) pair of full-history DataFrames.
    """
    def _report(stage: str, fraction: float) -> None:
        if progress is not None:
            progress(stage, fraction)

    # load historical prices and split in-sample / out-of-sample
    _report("load", 0.0)
    if prices is None:
        closes, opens = load_prices(list(config.tickers), config.start_date, config.end_date)
    else:
        closes, opens = prices
    if closes is None or closes.empty or len(closes.columns) == 0:
        raise NoPriceDataError(
            "No price data available. The download returned nothing (check your internet connection, "
            "or build a cache with scripts/build_price_cache.py)."
        )
    prices_in = closes.loc[:config.in_sample_end]
    prices_out = closes.loc[config.out_of_sample_start:]
    opens_out = opens.loc[config.out_of_sample_start:]
    _report("load", 1.0)

    # cluster stocks
    _report("cluster", 0.0)
    clusters: Dict[Any, List[str]] = cluster_assets(prices_in, n_clusters=config.n_clusters, pca_variance_threshold=config.pca_variance_threshold)
    _report("cluster", 1.0)

    # get valid pairs
    _report("pairs", 0.0)
    funnel_stats: List[Dict[str, Any]] = []
    all_passed_pairs: List[Tuple[Tuple[str, str], Any]] = []
    n_clusters_found = len(clusters)
    bh_candidates: Optional[Dict[Any, List[Tuple[str, str]]]] = None
    if config.multiple_testing == "bh":
        # run the cointegration test for every cluster first, pool the p-values across ALL
        # clusters (one family of tests), and apply Benjamini-Hochberg at level fdr_alpha
        tested = {cid: find_pairs_with_pvalues(prices_in, cl, min_obs=config.min_coint_obs) for cid, cl in clusters.items()}
        flat = [(cid, a, b, p) for cid, rows in tested.items() for a, b, p in rows]
        reject = benjamini_hochberg([r[3] for r in flat], config.fdr_alpha)
        bh_candidates = {cid: [] for cid in clusters}
        for (cid, a, b, _), keep in zip(flat, reject):
            if keep:
                bh_candidates[cid].append((a, b))
    for i, (cluster_id, cluster) in enumerate(clusters.items()):
        cand = bh_candidates[cluster_id] if bh_candidates is not None else None
        all_passed_pairs.extend(_get_cluster_pairs(cluster_id, cluster, prices_in, funnel_stats, config, candidate_pairs=cand))
        _report("pairs", (i + 1) / n_clusters_found)

    if not all_passed_pairs:
        raise RuntimeError("No pairs passed selection criteria.")

    # divide capital equally among pairs
    allocated_capital_per_pair = config.capital / len(all_passed_pairs)

    # backtesting
    _report("backtest", 0.0)
    all_pnl: List[pd.Series] = []
    all_trades: List[pd.DataFrame] = []
    _run_backtests(all_passed_pairs, prices_out, opens_out, allocated_capital_per_pair, config, all_pnl, all_trades, closes_full=closes, opens_full=opens)

    if not all_pnl:
        raise RuntimeError("No trades generated during backtest.")

    portfolio: pd.Series = pd.concat(all_pnl, axis=1).fillna(0).sum(axis=1)
    cum: pd.Series = portfolio.cumsum()

    # max drawdown calculation
    equity_curve: pd.Series = config.capital + cum
    running_max: pd.Series = equity_curve.cummax()
    drawdown: pd.Series = running_max - equity_curve
    max_drawdown_dollars: float = drawdown.max()
    # percentage drawdown is measured against the peak reached before each point
    max_drawdown_pct: float = float((drawdown / running_max.where(running_max > 0)).max()) if (running_max > 0).any() else 0.0

    trade_log: pd.DataFrame = pd.concat(all_trades).reset_index(drop=True)
    funnel_df: pd.DataFrame = pd.DataFrame(funnel_stats)

    pair_summary: pd.DataFrame = trade_log.groupby("pair").agg(
        total_pnl=("pnl", "sum"),
        num_trades=("pnl", "count"),
        avg_pnl=("pnl", "mean")
    )
    pair_summary["sharpe"] = trade_log.groupby("pair")["pnl"].mean() / trade_log.groupby("pair")["pnl"].std() * np.sqrt(252)  # annualised mean/std of daily PnL on days with a position
    pair_summary["max_drawdown"] = trade_log.groupby("pair")["pnl"].apply(lambda x: (x.cumsum().cummax() - x.cumsum()).max())
    pair_summary = pair_summary.sort_values(by="total_pnl", ascending=False)

    port_std = portfolio.std()
    sharpe = float(portfolio.mean() / port_std * np.sqrt(252)) if pd.notna(port_std) and port_std > 0 else 0.0
    metrics: Dict[str, float] = {
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown_pct,
        "total_pnl": cum.iloc[-1],
        "active_days": int((portfolio != 0).sum()),
    }
    _report("backtest", 1.0)

    pca_df = get_pca_for_visualization(closes)
    _report("done", 1.0)

    return PipelineResults(
        config=config,
        clusters=clusters,
        funnel=funnel_df,
        passed_pairs=all_passed_pairs,
        trade_log=trade_log,
        pair_summary=pair_summary,
        portfolio_pnl=portfolio,
        equity=equity_curve,
        drawdown=drawdown,
        metrics=metrics,
        prices_out=prices_out,
        opens_out=opens_out,
        pca_df=pca_df,
    )
