# Strategy experiment on simulated data with known ground truth

Experiment (originally on the `adk7712/strategy-experiment` branch, since merged into `master`). Purpose: give a decision input on whether to adopt the
opt-in changes (`selection_spread="static"`, `multiple_testing="bh"`, tighter Hurst limit,
`warm_start`) or keep the current strategy. Everything below is simulated; nothing here uses real prices.
Reproduce with `python scripts/compare_strategies.py --source sim --seeds 100 --bt-seeds 50`
(about 10 minutes on 4 cores; per-run results are cached as JSON so an interrupted run resumes).

## 1. Setup

**Simulator** (`scripts/simulate_ground_truth.py`, deterministic per seed). Business days
2015-01-01 to 2023-12-29 (2347 days), the 34 real tickers of `StrategyConfig.default()`, randomly shuffled into roles for each seed.
Log-price dynamics, so prices stay positive. Opens are the close times `exp(N(0, 0.003))`.

* 6 groups (sizes 6, 6, 6, 5, 5, 4 = 32 tickers), each driven by one common factor (random walk, daily vol 1.2%), plus 2 tickers that are independent random walks (daily vol 1.5%).
* Inside the groups, 9 truly cointegrated pairs (2, 2, 2, 1, 1, 1 per group): `x = level + beta*factor + own random walk (vol 0.8%)`, `log y = c + b*log x + OU residual`, with `b ~ U(0.8, 1.2)`, OU half-life uniform integer in 15..150 trading days, stationary residual sd uniform 3%..8% of price.
* The other group members (14 of the 32 grouped tickers) are correlated but not cointegrated: factor exposure plus an independent random-walk part.
* `truth` = the 9 cointegrated pairs. Regime `stable`: all 9 hold for the whole period. Regime `breaking`: 4 of the 9 (40%, rounded) become a random walk in the residual from 2021-01-01 (same innovation sd, no mean reversion). Random numbers are drawn identically in both regimes, so data before 2021 is identical and **selection results (in-sample, to 2020-12-31) are the same for both regimes**; only the out-of-sample prices and the "later break" column differ.

**Variants** (`dataclasses.replace` on `StrategyConfig.default()`; everything else at current defaults, nothing tuned):
V0 baseline (current); V1 `selection_spread="static"`; V2 `multiple_testing="bh"` (fdr_alpha 0.05, pooled over all clusters); V3 `max_hurst_exponent=0.40`; V4 `warm_start=True`; V5 static+BH; V6 static+Hurst 0.40; V7 static+BH+Hurst 0.40+warm start.

**Seeds.** Selection-only metrics: seeds 0..99 (100 seeds). Full backtests through `run_pipeline`: seeds 0..49 (50 seeds) x 2 regimes x 8 variants = 800 runs. The selection-only numbers reuse the pipeline's own clustering, cointegration test, BH helper and `_get_cluster_pairs` filters (the cluster and p-value computation is shared between variants for speed; a test checks that this equals `run_pipeline`'s `passed_pairs`). When a variant selects nothing the pipeline raises `RuntimeError`; this is recorded as a flat run (Sharpe 0, return 0, drawdown 0) and counted in "runs with no trades". Mean ± std are over seeds. "Return %" is total PnL as a percent of the 100,000 capital over 2021-2023.

## 2. Results: selection quality against ground truth

Recall is relative to all 9 cointegrated pairs. "Precision (pooled)" is total true positives over total selected pairs across all seeds; the other precision column averages per-seed precision over seeds that selected at least one pair.

Regime stable (selection is in-sample, identical to breaking):

| variant | seeds | selected | true pos. | precision (mean over seeds with >=1 selected) | precision (pooled) | recall | seeds with 0 selected |
|---|---|---|---|---|---|---|---|
| V0 baseline (current) | 100 | 6.7 ± 2.8 | 3.1 ± 1.3 | 0.50 ± 0.20 | 0.46 | 0.34 ± 0.14 | 0 |
| V1 static spread | 100 | 7.8 ± 3.1 | 3.5 ± 1.3 | 0.49 ± 0.21 | 0.45 | 0.39 ± 0.15 | 0 |
| V2 BH multiple testing | 100 | 1.6 ± 1.5 | 1.1 ± 1.0 | 0.80 ± 0.28 | 0.71 | 0.13 ± 0.11 | 29 |
| V3 Hurst < 0.40 | 100 | 2.9 ± 2.0 | 1.4 ± 1.1 | 0.53 ± 0.35 | 0.47 | 0.15 ± 0.12 | 7 |
| V4 warm start | 100 | 6.7 ± 2.8 | 3.1 ± 1.3 | 0.50 ± 0.20 | 0.46 | 0.34 ± 0.14 | 0 |
| V5 static + BH | 100 | 1.6 ± 1.7 | 1.1 ± 1.1 | 0.78 ± 0.31 | 0.68 | 0.12 ± 0.12 | 32 |
| V6 static + Hurst 0.40 | 100 | 4.9 ± 2.2 | 2.5 ± 1.3 | 0.58 ± 0.29 | 0.52 | 0.28 ± 0.14 | 0 |
| V7 all combined | 100 | 1.4 ± 1.5 | 1.0 ± 1.0 | 0.84 ± 0.28 | 0.75 | 0.11 ± 0.12 | 34 |

Regime breaking (same selections; last column counts selected pairs that are cointegrated in-sample but break in 2021):

| variant | seeds | selected | true pos. | precision (mean over seeds with >=1 selected) | precision (pooled) | recall | seeds with 0 selected | selected pairs that later break |
|---|---|---|---|---|---|---|---|---|
| V0 baseline (current) | 100 | 6.7 ± 2.8 | 3.1 ± 1.3 | 0.50 ± 0.20 | 0.46 | 0.34 ± 0.14 | 0 | 1.42 ± 0.93 |
| V1 static spread | 100 | 7.8 ± 3.1 | 3.5 ± 1.3 | 0.49 ± 0.21 | 0.45 | 0.39 ± 0.15 | 0 | 1.54 ± 0.95 |
| V2 BH multiple testing | 100 | 1.6 ± 1.5 | 1.1 ± 1.0 | 0.80 ± 0.28 | 0.71 | 0.13 ± 0.11 | 29 | 0.50 ± 0.69 |
| V3 Hurst < 0.40 | 100 | 2.9 ± 2.0 | 1.4 ± 1.1 | 0.53 ± 0.35 | 0.47 | 0.15 ± 0.12 | 7 | 0.66 ± 0.83 |
| V4 warm start | 100 | 6.7 ± 2.8 | 3.1 ± 1.3 | 0.50 ± 0.20 | 0.46 | 0.34 ± 0.14 | 0 | 1.42 ± 0.93 |
| V5 static + BH | 100 | 1.6 ± 1.7 | 1.1 ± 1.1 | 0.78 ± 0.31 | 0.68 | 0.12 ± 0.12 | 32 | 0.47 ± 0.64 |
| V6 static + Hurst 0.40 | 100 | 4.9 ± 2.2 | 2.5 ± 1.3 | 0.58 ± 0.29 | 0.52 | 0.28 ± 0.14 | 0 | 1.15 ± 0.88 |
| V7 all combined | 100 | 1.4 ± 1.5 | 1.0 ± 1.0 | 0.84 ± 0.28 | 0.75 | 0.11 ± 0.12 | 34 | 0.45 ± 0.64 |

## 3. Results: full out-of-sample backtests (50 seeds per regime)

Regime stable:

| variant | seeds | Sharpe | return % of capital | max DD % | pairs selected | pairs traded | active days | runs with no trades | Sharpe better/tied/worse than V0 (same seed) | paired ΔSharpe vs V0 (mean ± s.e.) | paired Δreturn % vs V0 (mean ± s.e.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 baseline (current) | 50 | -0.04 ± 0.53 | -0.02 ± 0.68 | 0.95 ± 0.40 | 7.1 ± 3.1 | 7.1 ± 3.1 | 617 ± 49 | 0 | - | - | - |
| V1 static spread | 50 | 0.02 ± 0.49 | 0.05 ± 0.65 | 0.88 ± 0.33 | 8.2 ± 3.4 | 8.2 ± 3.4 | 633 ± 45 | 0 | 27/1/22 | +0.064 ± 0.055 | +0.076 ± 0.084 |
| V2 BH multiple testing | 50 | 0.05 ± 0.36 | 0.12 ± 0.87 | 1.08 ± 0.88 | 1.8 ± 1.6 | 1.8 ± 1.6 | 314 ± 211 | 12 | 34/0/16 | +0.093 ± 0.058 | +0.137 ± 0.107 |
| V3 Hurst < 0.40 | 50 | -0.08 ± 0.59 | -0.08 ± 1.17 | 1.31 ± 0.74 | 3.0 ± 2.0 | 3.0 ± 2.0 | 455 ± 167 | 3 | 26/0/24 | -0.039 ± 0.062 | -0.062 ± 0.128 |
| V4 warm start | 50 | -0.07 ± 0.52 | -0.06 ± 0.79 | 1.07 ± 0.42 | 7.1 ± 3.1 | 7.1 ± 3.1 | 728 ± 59 | 0 | 23/0/27 | -0.028 ± 0.034 | -0.042 ± 0.056 |
| V5 static + BH | 50 | 0.05 ± 0.36 | 0.07 ± 0.93 | 1.20 ± 1.03 | 1.8 ± 2.0 | 1.8 ± 2.0 | 301 ± 219 | 13 | 30/0/20 | +0.094 ± 0.083 | +0.093 ± 0.152 |
| V6 static + Hurst 0.40 | 50 | 0.06 ± 0.47 | 0.09 ± 0.93 | 1.13 ± 0.68 | 5.0 ± 2.6 | 5.0 ± 2.6 | 568 ± 99 | 0 | 33/0/17 | +0.103 ± 0.070 | +0.113 ± 0.137 |
| V7 all combined | 50 | 0.01 ± 0.39 | 0.01 ± 1.17 | 1.33 ± 1.12 | 1.5 ± 1.7 | 1.5 ± 1.7 | 331 ± 253 | 14 | 29/0/21 | +0.055 ± 0.089 | +0.033 ± 0.184 |

| variant | $ PnL from truly cointegrated pairs | $ PnL from all other pairs |
|---|---|---|
| V0 baseline (current) | 22 ± 499 | -43 ± 521 |
| V1 static spread | 99 ± 430 | -45 ± 519 |
| V2 BH multiple testing | 8 ± 820 | 108 ± 361 |
| V3 Hurst < 0.40 | 86 ± 819 | -169 ± 812 |
| V4 warm start | -21 ± 579 | -42 ± 669 |
| V5 static + BH | 14 ± 860 | 58 ± 373 |
| V6 static + Hurst 0.40 | 136 ± 658 | -43 ± 666 |
| V7 all combined | -38 ± 1114 | 50 ± 381 |

Regime breaking:

| variant | seeds | Sharpe | return % of capital | max DD % | pairs selected | pairs traded | active days | runs with no trades | Sharpe better/tied/worse than V0 (same seed) | paired ΔSharpe vs V0 (mean ± s.e.) | paired Δreturn % vs V0 (mean ± s.e.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 baseline (current) | 50 | -0.03 ± 0.55 | -0.02 ± 0.76 | 0.97 ± 0.43 | 7.1 ± 3.1 | 7.1 ± 3.1 | 619 ± 54 | 0 | - | - | - |
| V1 static spread | 50 | 0.07 ± 0.51 | 0.07 ± 0.66 | 0.85 ± 0.40 | 8.2 ± 3.4 | 8.2 ± 3.4 | 632 ± 45 | 0 | 28/0/22 | +0.102 ± 0.060 | +0.082 ± 0.088 |
| V2 BH multiple testing | 50 | 0.07 ± 0.39 | 0.15 ± 0.98 | 1.14 ± 0.90 | 1.8 ± 1.6 | 1.8 ± 1.6 | 310 ± 210 | 12 | 33/0/17 | +0.097 ± 0.069 | +0.167 ± 0.135 |
| V3 Hurst < 0.40 | 50 | -0.12 ± 0.59 | -0.20 ± 1.13 | 1.36 ± 0.78 | 3.0 ± 2.0 | 3.0 ± 2.0 | 458 ± 167 | 3 | 21/0/29 | -0.090 ± 0.067 | -0.185 ± 0.127 |
| V4 warm start | 50 | -0.05 ± 0.56 | -0.04 ± 0.91 | 1.09 ± 0.46 | 7.1 ± 3.1 | 7.1 ± 3.1 | 731 ± 63 | 0 | 23/0/27 | -0.018 ± 0.036 | -0.027 ± 0.059 |
| V5 static + BH | 50 | 0.08 ± 0.38 | 0.15 ± 0.97 | 1.13 ± 0.96 | 1.8 ± 2.0 | 1.8 ± 2.0 | 298 ± 222 | 13 | 29/0/21 | +0.105 ± 0.092 | +0.170 ± 0.177 |
| V6 static + Hurst 0.40 | 50 | 0.05 ± 0.50 | 0.00 ± 0.90 | 1.15 ± 0.71 | 5.0 ± 2.6 | 5.0 ± 2.6 | 568 ± 102 | 0 | 30/0/20 | +0.079 ± 0.072 | +0.017 ± 0.130 |
| V7 all combined | 50 | 0.03 ± 0.40 | 0.09 ± 1.16 | 1.26 ± 1.05 | 1.5 ± 1.7 | 1.5 ± 1.7 | 329 ± 256 | 14 | 28/0/22 | +0.056 ± 0.098 | +0.108 ± 0.201 |

| variant | $ PnL from truly cointegrated pairs | $ PnL from all other pairs | $ PnL from pairs that broke in 2021 (subset of first column) |
|---|---|---|---|
| V0 baseline (current) | 35 ± 562 | -51 ± 532 | 52 ± 374 |
| V1 static spread | 87 ± 373 | -21 ± 529 | 53 ± 294 |
| V2 BH multiple testing | 23 ± 943 | 127 ± 365 | 25 ± 574 |
| V3 Hurst < 0.40 | -22 ± 783 | -180 ± 806 | -55 ± 587 |
| V4 warm start | 1 ± 668 | -45 ± 684 | 22 ± 463 |
| V5 static + BH | 73 ± 900 | 81 ± 395 | 70 ± 613 |
| V6 static + Hurst 0.40 | 44 ± 580 | -43 ± 668 | 7 ± 386 |
| V7 all combined | 14 ± 1117 | 77 ± 355 | -13 ± 733 |

The paired columns difference each variant against V0 on the same seed (same price path); the s.e. is the standard error of that mean difference over 50 seeds.

## 4. Do the current filters discriminate? (per-pair diagnostics on in-sample data, 100 seeds)

Seeds: 100. Truly cointegrated pairs in total: 900; of these, 900 (100%) land in the same cluster (the pipeline only tests within-cluster pairs). Within-cluster pairs tested: 900 truth + 7110 non-truth.

| population | spread used for the filter | filter | passes: truly cointegrated | passes: not cointegrated |
|---|---|---|---|---|
| all within-cluster pairs | (same for both) | coint p < 0.05 | 49% (n=900) | 8% (n=7110) |
| all within-cluster pairs | rolling spread (current) | half-life in [20, 250] | 89% (n=900) | 86% (n=7110) |
| all within-cluster pairs | rolling spread (current) | Hurst < 0.45 | 70% (n=900) | 65% (n=7110) |
| all within-cluster pairs | rolling spread (current) | Hurst < 0.40 | 30% (n=900) | 28% (n=7110) |
| all within-cluster pairs | rolling spread (current) | HL and Hurst<0.45 | 66% (n=900) | 60% (n=7110) |
| all within-cluster pairs | rolling spread (current) | HL and Hurst<0.40 | 29% (n=900) | 26% (n=7110) |
| all within-cluster pairs | static residual | half-life in [20, 250] | 93% (n=900) | 79% (n=7110) |
| all within-cluster pairs | static residual | Hurst < 0.45 | 70% (n=900) | 36% (n=7110) |
| all within-cluster pairs | static residual | Hurst < 0.40 | 41% (n=900) | 10% (n=7110) |
| all within-cluster pairs | static residual | HL and Hurst<0.45 | 64% (n=900) | 32% (n=7110) |
| all within-cluster pairs | static residual | HL and Hurst<0.40 | 35% (n=900) | 10% (n=7110) |
| only pairs with coint p < 0.05 | (same for both) | coint p < 0.05 | 100% (n=442) | 100% (n=565) |
| only pairs with coint p < 0.05 | rolling spread (current) | half-life in [20, 250] | 91% (n=442) | 91% (n=565) |
| only pairs with coint p < 0.05 | rolling spread (current) | Hurst < 0.45 | 74% (n=442) | 68% (n=565) |
| only pairs with coint p < 0.05 | rolling spread (current) | Hurst < 0.40 | 33% (n=442) | 28% (n=565) |
| only pairs with coint p < 0.05 | rolling spread (current) | HL and Hurst<0.45 | 70% (n=442) | 64% (n=565) |
| only pairs with coint p < 0.05 | rolling spread (current) | HL and Hurst<0.40 | 31% (n=442) | 27% (n=565) |
| only pairs with coint p < 0.05 | static residual | half-life in [20, 250] | 86% (n=442) | 100% (n=565) |
| only pairs with coint p < 0.05 | static residual | Hurst < 0.45 | 93% (n=442) | 77% (n=565) |
| only pairs with coint p < 0.05 | static residual | Hurst < 0.40 | 71% (n=442) | 42% (n=565) |
| only pairs with coint p < 0.05 | static residual | HL and Hurst<0.45 | 79% (n=442) | 77% (n=565) |
| only pairs with coint p < 0.05 | static residual | HL and Hurst<0.40 | 57% (n=442) | 42% (n=565) |

Discrimination (probability that a random truly-cointegrated pair has a LOWER value than a random non-cointegrated pair; 0.5 = no information, 1.0 = perfect for Hurst; for half-life a perfect separator is not necessarily 'lower', so read it as a rank statistic only):

| spread | statistic | P(truth < non-truth) | median truth / non-truth | n truth / n non-truth |
|---|---|---|---|---|
| rolling spread (current) | Hurst | 0.53 | 0.42 / 0.43 | 900 / 7110 |
| rolling spread (current) | half-life | 0.56 | 166.71 / 177.28 | 892 / 7036 |
| static residual | Hurst | 0.74 | 0.42 / 0.47 | 900 / 7110 |
| static residual | half-life | 0.87 | 51.75 / 128.54 | 900 / 7024 |

## 5. What we measured

* **The half-life and Hurst filters on the rolling-beta spread do not discriminate in this simulation.** Truly cointegrated pairs pass the half-life window 89% of the time vs 86% for non-cointegrated within-cluster pairs, and pass Hurst < 0.45 70% vs 65%. The rank statistic (probability a truth pair has a lower value than a non-truth pair) is 0.53 for Hurst and 0.56 for half-life, i.e. close to 0.5. Applied to the Engle-Granger static residual the same statistics are 0.74 (Hurst) and 0.87 (half-life), and Hurst < 0.45 passes 70% of truth pairs vs 36% of non-truth pairs. So the reviewer's claim is reproduced here for the rolling spread.
* **In the current strategy nearly all the discrimination comes from the cointegration test**: it passes 49% of truth pairs vs 8% of non-truth pairs (565 false positives over 7110 non-truth pairs and 100 seeds; 442 true positives of 900). Selection precision of V0 is 0.46 pooled (0.50 ± 0.20 per seed), recall 0.34.
* **Static spread (V1)** raises recall (0.34 to 0.39) but not precision (0.45 pooled); it selects more pairs (7.8 vs 6.7). Among pairs that already passed the cointegration test, the half-life filter on the static spread passed 86% of truth and 100% of non-truth pairs, so its extra discrimination is largely redundant with the test already applied.
* **BH (V2)** is the only single change that clearly improves precision (0.71 pooled, 0.80 per seed) but it does so by selecting very few pairs (1.6 per seed, recall 0.13) and selected nothing in 29 of 100 seeds. V3 (Hurst 0.40 on the rolling spread) did not improve precision (0.47 pooled) and cut recall to 0.15. V4 (warm start) does not touch selection (identical to V0). V6 (static + Hurst 0.40) gives precision 0.52 pooled with recall 0.28; V7 gives 0.75 pooled with recall 0.11 and no selection in 34 seeds.
* **Backtests:** every variant has a mean Sharpe within about -0.1 .. +0.1 of zero, with a cross-seed std of 0.4-0.6. The paired Sharpe differences against V0 are between -0.09 and +0.11 with standard errors of 0.03-0.10; none is larger than about 1.7 s.e. The positive-signed ones (V1, V2, V5, V6, V7) and the negative-signed ones (V3, V4) are all within noise at this number of seeds. Max drawdown is not lower for the variants that select fewer pairs (V2 1.08%, V7 1.33% vs V0 0.95% in the stable regime), consistent with less diversification.
* **Breaking regime changes the backtest very little.** V0 Sharpe is -0.04 (stable) vs -0.03 (breaking); PnL from pairs that broke in 2021 is on average slightly positive under V0 (52 ± 374 dollars). In this setup the strategy's stop rules and entry/exit logic dominate; the loss of the relationship did not show up as extra losses at this sample size.
* **Even truly cointegrated pairs earn close to nothing when traded by the current rules** (V0: 22 ± 499 dollars per run from truth pairs, -43 ± 521 from others). The strategy as simulated has essentially no measurable edge for any variant, so none of the variants can show a large improvement here.
* **V4 (warm start)** raises active days from 617 to 728 as expected (it removes the 120-ish bar blank at the start of the out-of-sample period) with a slightly negative, within-noise paired Sharpe (-0.03 ± 0.03).
* On the repository's own synthetic demo data (`demo_data.make_prices`, one run, not part of the simulation experiment) the ranking is different: V0 Sharpe 0.89, V3 1.46, V1 0.48, V2 -0.52, V5 -1.12. That data was built so that the current filters accept many pairs; a single run carries no statistical weight.

## 6. Limits

* Simulated data. The result is driven by the simulator's assumptions: group structure, half-life range 15..150 days, residual sd of 3-8%, equal-weight random mixture of pair types, constant volatility, no fat tails, no jumps, no regime effects other than the single break, no transaction-cost or borrow realism beyond the pipeline's own commission model.
* Cointegration is built in log prices (`log y = c + b*log x + OU`), but the pipeline tests cointegration and builds its spread on price levels. This mismatch lowers the cointegration test's power for the truth pairs (49% pass rate) and therefore recall for every variant; it is a property of the current implementation, not an error in the comparison, but it means the simulated recall would differ if the real-price relationship is closer to a level relationship.
* The simulator's half-life range includes 15..19 days, which the current half-life window (20..250) excludes by design, and long half-lives (up to 150 days) in a six-year window give the cointegration test limited power. Shifting those ranges would shift every number.
* Seeds: 100 for selection, 50 per regime for backtests. Backtest Sharpe has a per-seed std of about 0.5, so mean differences of 0.1 are within noise; the experiment is not powered to rank the variants on PnL. Selection metrics (precision/recall, counts) are more precisely estimated.
* The 'breaking' regime breaks 4 of 9 pairs (a rounded 40%), which are the same for all variants for a given seed; a different break design (e.g. a drift or a hedge-ratio shift) could behave differently.
* Real market data may differ in every respect above (non-stationary volatility, sector shocks, survivorship, true half-life distribution). `python scripts/compare_strategies.py --source real` runs the same variants on the cached real prices once `data/prices_cache.parquet` exists (not available in the environment this experiment ran in, so there are no real-data numbers here).
