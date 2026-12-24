# Adaptive-Equity-StatArb: A Machine Learning & Cointegration Pipeline

[![tests](https://github.com/adk7712/ml-pairs-trading-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/adk7712/ml-pairs-trading-pipeline/actions/workflows/tests.yml)

A robust quantitative trading framework that identifies and trades mean-reverting asset pairs using Unsupervised Learning (PCA & K-Means clustering) and multi-stage statistical filtering with a solid backtesting engine for trade simulation.

## Performance Overview
![Asset Clusters](assets/asset_clusters.png)

This pipeline moves beyond traditional sector-based pairing by using machine learning to uncover latent statistical relationships between assets.

### Key Metrics (Out-of-Sample)
* **Sharpe Ratio**: 1.18
* **Max Drawdown**: -0.46%
* **Total PnL**: $1,618 (about 1.6% on $100,000 allocated across 5 pairs)

> **Interpretation:** the out-of-sample result is small relative to capital (about 1.6% over the window, across 5 pairs and 598 active trading days), and a Sharpe ratio estimated over a ~3 year window has a wide confidence interval, so it should not be read as strong evidence of an edge.

The following results represent the Out-of-Sample performance (Jan 2021 – Dec 2023; `END_DATE` 2024-01-01 is exclusive). To ensure the integrity of these metrics, the following strategy constraints were used:

| Parameter | Value |
|--- | --- |
| `PCA_VARIANCE_THRESHOLD` | 0.95 |
| `MAX_HURST_EXPONENT` |	0.45 |
| `ENTRY_Z / EXIT_Z` |	2.0 / 0.5	|
| `STOP_LOSS_Z_THRESHOLD`	| 4.0	|
| `COMMISSION_BPS` |	1.5 |

---

## Pipeline Architecture

The system utilizes a "Funnel" approach to ensure only the most robust pairs are traded, minimizing capital exposure to "random walk" or trending spreads.

### 1. Asset Segmentation (ML Layer)
* **Dimensionality Reduction**: Principal Component Analysis (PCA) is applied to the return correlation matrix, dynamically retaining components that explain **95% of total variance**.
* **Unsupervised Clustering**: K-Means clustering is performed on the PCA-transformed space to group assets with similar statistical features into 6 distinct clusters.

### 2. Statistical Selection Funnel
Within each cluster, pairs must pass a three-tier rigorous test:
* **Engle-Granger Cointegration**: Ensures a long-term equilibrium relationship (p < 0.05).
* **Ornstein-Uhlenbeck Half-Life**: Rejects pairs with mean reversion speeds that are too fast (< 20 days) or too slow (> 250 days).
* **Hurst Exponent Filter**: Strictly accepts only series with **H < 0.45** to confirm mean-reverting behavior (H = 0.5 is a random walk) and filter out "drifting" pairs.

*Note: these parameters can be tweaked.*

### 3. Backtesting Engine & Execution
The engine is designed to simulate institutional-grade execution by strictly separating **Signal Generation** from **Trade Execution**.

* **Lazy Hedging Logic**: Signals are generated based on Adjusted Close prices, but orders are filled at the **next day’s Open**. This eliminates "look-ahead bias" and accounts for overnight risk.
* **Accounting Integrity**: The engine tracks cash and share holdings explicitly, initializing each pair with its allocated capital base to provide accurate Sharpe and Drawdown metrics.
* **Dynamic Sizing**: Position sizes are scaled based on the 60-day rolling volatility of the spread to maintain a constant **1% risk per trade**.

---

## Analysis Reports

### Selection Funnel
The filtering process is highly selective, as seen in the reduction from cointegrated candidates to tradeable pairs.
![Pair Funnel](assets/pair_funnel.png)

### Pair Dynamics (Case Study: HD-ORCL)
Detailed view of entry/exit signals, Bollinger Band thresholds, and Z-score behavior.
![HD-ORCL Dynamics](assets/HD-ORCL_dynamics.png)

### Portfolio Performance
Cumulative equity curve and drawdown profile for the out-of-sample period.
![Equity Curve](assets/equity_curve.png)

All five traded pairs were profitable, led by `HD-ORCL` ($602) and `MA-ORCL` ($495); `ORCL-V` contributed least ($99):
![PnL by pair](assets/pnl_by_pair.png)

---

## Interactive Dashboard

A Streamlit app (`app/streamlit_app.py`) lets you explore the pipeline interactively:

* **Overview**: headline metrics, equity curve and drawdown for the current configuration.
* **Strategy lab**: tweak entry/exit z-scores, filters and risk parameters and re-run the pipeline.
* **Pair selection**: the selection funnel and the pairs that survive each statistical filter.
* **Pair explorer**: spread, z-score and trades for an individual pair.

**Live dashboard: https://ml-pairs-trading-pipeline-wwi5kjehrxrbdxawr7fezx.streamlit.app/**

The screenshots below show the real cached Yahoo Finance prices (out-of-sample window 2021 to 2023). Results are illustrative, not investment advice.

![Overview](assets/ui_overview.png)
*Overview page.*

![Strategy lab](assets/ui_strategy_lab.png)
*Strategy lab page.*

![Pair selection](assets/ui_pair_selection.png)
*Pair selection page.*

![Pair explorer](assets/ui_pair_explorer.png)
*Pair explorer page.*

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The repository already includes real cached prices (`data/prices_cache.parquet`, Yahoo Finance, 2015 to 2023), so the app works offline with no extra step. Run `python scripts/build_price_cache.py` only if you want to refresh the prices; it always downloads fresh data and replaces the cache only on success.

Synthetic demo data is hidden from the dashboard. It appears only when the page is opened with `?dev=1`, or when `data/prices_cache.parquet` is missing (the app then starts in demo mode and shows a banner).

### Project layout

```
main.py            # command-line entry point (downloads fresh prices)
pipeline.py        # run_pipeline(config, prices, progress)
config.py          # StrategyConfig
data.py            # price download (yfinance)
demo_data.py       # synthetic demo prices (dev mode / no cache)
clustering.py      # PCA + K-Means asset segmentation
pair_selection.py  # cointegration / Hurst / half-life funnel
hurst.py           # Hurst exponent
half_life.py       # Ornstein-Uhlenbeck half-life
signals.py         # z-score entry/exit signals
backtest.py        # backtesting engine
visualizations.py  # report charts
assets/            # report images
app/               # Streamlit dashboard (streamlit_app.py + pages)
tests/             # pytest suite and synthetic data
scripts/           # build_price_cache.py, compare_strategies.py, simulate_ground_truth.py
requirements.txt
requirements-dev.txt  # runtime + test dependencies
```

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

### Deploying

On Streamlit Community Cloud:

1. Run `python scripts/build_price_cache.py` locally and commit `data/prices_cache.parquet` first (it is explicitly un-ignored in `.gitignore`). Yahoo Finance may block shared cloud IPs, so the deployed app should not depend on downloading.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** and pick the repository `adk7712/ml-pairs-trading-pipeline` and your branch.
4. Set the main file path to `app/streamlit_app.py`.
5. Under **Advanced settings**, choose Python 3.12 or newer (the pinned pandas 3.0 needs Python >= 3.11).
6. Click **Deploy**.

The free tier puts apps to sleep when idle and has limited memory. Hugging Face Spaces (Streamlit SDK) is an alternative host.

---

## Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/adk7712/ml-pairs-trading-pipeline
   ```

2. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3. **Edit config.py to adjust tickers, risk parameters, or statistical thresholds, or use the Strategy lab in the dashboard.**

4. **Run the pipeline:**
    ```bash
    python main.py
    ```
    or
    ```bash
    python3 main.py
    ```
    Note: `main.py` always downloads fresh prices from Yahoo Finance, so it needs an internet connection and does not use the committed cache. Results can differ slightly from the figures above.

## Future Work
* **Risk-Parity Capital Allocation**: Move away from equal-weighting toward volatility-targeted allocation to improve the portfolio's overall Sharpe ratio.

---

## 📜 License

Distributed under the **MIT License**. See the `LICENSE` file for more information.

> **Disclaimer**: This software is for educational and research purposes only. It is not financial advice. The author is not responsible for any financial losses incurred from the use of this code.
