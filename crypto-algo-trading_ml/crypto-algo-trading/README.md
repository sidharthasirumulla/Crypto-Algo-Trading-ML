# Hourly Crypto Algo-Trading with Machine Learning

End-to-end project: download data → one combined table → features → ML models (walk-forward) → trading
simulation → automated hourly signals (cron / Docker / Telegram / dashboard).

> **Status of this repo (read this first).**
> * The whole pipeline - features -> walk-forward training -> simulation -> deep EDA -> extended analytics -> report - and all
>   five notebooks were **executed, with outputs stored**, on a **synthetic** dataset (`reports/demo_synthetic/`, banner in every notebook).
>   Synthetic numbers prove the code runs; they are **not market results**.
> * The Binance / funding / Fear & Greed download code could not be called from the offline build environment. It is covered by
>   mocked-HTTP tests (documented payload formats), but the live endpoints have **not** been run by the author.
> * **One command produces the real results:** `make real-quick` (15 symbols, ~first run) or `make real` (40 symbols). It downloads,
>   trains, simulates, writes `reports/RESULTS.md`, fills the Results section below and re-executes the notebooks on real data.

---

## 1. Problem

**Goal.** Every hour, rank ~40 liquid crypto pairs by the probability that they will rise **more than 1% over the next
24 hours**, and turn the ranking into a rule-based, risk-managed long (and long/short) strategy that is simulated
out-of-sample with realistic costs.

**How the solution is used.** A scheduled job refreshes the data, scores the newest closed hourly bar and emits a
buy list (`reports/latest_signals.csv`, Telegram message, optional testnet orders). A human (or a broker script)
enters at the next open, with a 3% stop, 6% target and 24h time exit.

**Why this is not the “week-long strategy on large US stocks” setup.**
* hourly bars, 24h horizon, **crypto** (24/7 market, different microstructure)
* new data sources: Binance bulk files + REST (not YFinance/FRED), Binance futures funding rates, Fear & Greed index
* 40 symbols × ~5.8 years × hourly ≈ **1.9–2.1 M rows**

**Key difficulties handled:** look-ahead leakage (as-of joins, purged walk-forward, next-bar-open fills, unit-tested),
overlapping 24h labels (train stride + purge gap), transaction costs, delisted/renamed pairs (history simply stops),
bulk-file timestamp unit change (ms → µs in 2025), incomplete last candle, API rate limits.

## 2. Data sources

| Source | What | How | Granularity |
|---|---|---|---|
| Binance spot klines | OHLCV, quote volume, #trades, taker-buy volume | `data.binance.vision` monthly zips for history + REST `/api/v3/klines` for the tail (incremental) | 1h |
| Binance USD-M futures | funding rate | REST `/fapi/v1/fundingRate` (incremental; pairs without a perp are filled with 0) | 8h |
| alternative.me | Crypto Fear & Greed index | REST, shifted +1 day so only already-published values are visible | daily |

Raw files are stored **per symbol** (`DATA_DIR/raw/...`, Parquet) and are never committed to git. Put `DATA_DIR` on a
drive/bucket and share the processed feature file via a link (`FEATURES_URL`, see *file regime*).
`src/data_loader.py::load_panel` joins everything into **one long table** (one row per symbol-hour) using
`merge_asof` (funding: latest value already known; F&G: latest *published* value).

### Features (36 numeric + 48 dummies = 84 columns; all computed from data up to the close of bar *t*)

| Group | Features |
|---|---|
| Returns | `ret_1h, ret_4h, ret_12h, ret_24h, ret_72h, ret_168h` |
| Volatility | `vol_24h, vol_168h, vol_ratio` (short/long vol), `atr_pct` |
| Trend / oscillators | `rsi_14, macd_hist` (price-normalised), `bb_pos` (position in Bollinger band) |
| Volume & flow | `vol_z_24, vol_z_168` (quote-volume z-scores), `trades_z_24, taker_ratio` (buy share, 1h), `taker_ratio_24, log_dollar_vol_24` |
| Candle shape | `range_pct, body_pct, upper_wick, lower_wick` |
| 30-day range | `dist_high_30d, dist_low_30d` |
| Market factor (BTC) | `btc_ret_1h, btc_ret_24h, btc_vol_24h, rel_btc_24h` (relative strength), `corr_btc_168` |
| Alternative data | `fng, fng_chg_7d, funding_rate, funding_24h_mean` |
| Cross-sectional | `xs_rank_ret_24h, xs_rank_volume` (percentile rank among all symbols at that hour) |
| **Dummies (48)** | hour-of-day (24), day-of-week (7), `is_weekend`, volatility regime (low/mid/high), RSI zone, F&G zone (fear/neutral/greed), 24h-return bin (crash/down/flat/up/pump), funding sign |

Feature lists are defined in `src/features.py` as `NUMERIC`, `DUMMIES`, `ALL_FEATURES`; targets in `src/config.py`
(`TO_PREDICT = target_up`, `TO_PREDICT_REG = future_ret`).

## 3. Transformations & EDA
* `build_features` merges everything into one frame, derives the features above, builds the target robustly by timestamp
  (price exactly 24h ahead, not `shift(-24)`), and fixed-category dummies so columns never drift between runs.
* **Incremental transformation**: `update_features` keeps all rows whose label is final and only recomputes the last
  ~72 h plus a 800 h warm-up tail. A test run showed incremental output equal to a full recompute (max abs diff ≈ 1e-9).
* `notebooks/01_eda.ipynb`: target distribution, class balance, drift over time, Spearman/Pearson correlation with the
  targets, feature redundancy, dummy-set lifts, seasonality, quintile monotonicity.

## 4. Modeling (`src/train.py`, `notebooks/02_modeling.ipynb`)
* **Validation:** expanding-window walk-forward, 6 test windows of 90 days, 24h purge gap, never random splits.
* **Models:** Logistic regression (baseline) · Random Forest · **XGBoost** · MLP (neural net) · Ridge regression on the
  forward return · ensemble = mean probability. (XGBoost falls back to sklearn’s HistGradientBoosting if not installed.)
* **Hyper-parameter tuning:** Optuna TPE (random-search fallback) for XGBoost and RF, on an inner time split of the first
  training window only, so test folds are never used for tuning.
* **Custom decision rules:** act only on the extreme tail of probabilities (threshold / top-N per hour / rank spread for
  long-short); the notebook shows precision vs. quantile and calibration.
* Metrics per fold: AUC, average precision, precision of the top decile vs. base rate (`reports/model_metrics.csv`).

## 5. Trading simulation (`src/simulate.py`, `notebooks/03_simulation.ipynb`)

**Execution model.** Signal from the close of bar *t* → fill at the open of *t+1* → stop/target checked on every later
bar’s high/low (stop wins ties; gap-aware fills) → time exit after 24h. Costs: 0.10% fee + 0.05% slippage per side.

| Layer | What |
|---|---|
| Vector sims | `sim1_<model>` (all P ≥ thr) and `sim2_<model>` (top-3 per hour) columns on the prediction table; approx. compounded return assuming capital recycled in 24 hourly tranches |
| Exact sim | event-driven loop over hours: cash, max 5 concurrent positions, **gains reinvested** (position = equity/5), freed capital reused immediately |
| S1 | threshold, equal size, no risk management |
| S2 | top-3 per hour by probability |
| S3 | S2 + 3% stop, 6% target, **probability-scaled position size** (1×–2×) |
| S4 | **new strategy**: S3 only while BTC volatility is above its own expanding median (high-vol regime) |
| S5 | **new strategy**: long-short - long top-2 / short bottom-2 by probability when the spread is wide |
| Benchmarks | BTC buy & hold, equal-weight buy & hold of the universe |
| Metrics | total return, CAGR, Sharpe, Sortino, max drawdown, Calmar, win rate, rolling 30-day returns |
| Error analysis | precision by ticker / hour / month / fold; the 15 most confident wrong calls (`reports/errors_*.csv`) |

## 5b. Evidence layer: is the edge real? (`src/analytics.py`, `notebooks/04_benchmark_analysis.ipynb`)

| Question | Tool | Output |
|---|---|---|
| Risk/return, properly | daily-return Sharpe (+95% block-bootstrap CI), Sortino, CAGR, max drawdown **and duration**, Calmar, VaR/CVaR, skew/kurtosis, exposure | `performance_extended.csv` |
| Do we beat BTC / equal-weight buy & hold? | excess CAGR, **alpha/beta** (Newey-West t-stat), information ratio, up/down capture, paired block bootstrap P(Sharpe > benchmark) | `benchmark_comparison.csv` |
| Lucky from trying 5 strategies? | Probabilistic and **Deflated Sharpe Ratio** (Bailey & Lopez de Prado) | `performance_extended.csv` |
| Stable or one lucky window? | return of every strategy inside each walk-forward window | `fold_performance.csv` |
| Could a random ranking do as well? | **permutation test**: probabilities shuffled across symbols inside each hour, 500 shuffles | `random_signal_test.json` |
| Survives higher costs? | exact simulation re-run at 0x / 0.5x / 1x / 2x fees+slippage | `cost_sensitivity.csv` |
| Is AUC 0.52-0.56 distinguishable from 0.5? | AUC with day-level bootstrap CI (notebook 02) | notebook output |

Deeper EDA (`src/eda.py`, notebook 01, `reports/eda/`): data quality per symbol, fat tails, volatility clustering (ACF of |r|),
feature drift (KS test first vs last third), pooled Spearman with per-year sign stability, **cross-sectional rank-IC per hour**,
mutual information, regime tables (year / BTC volatility / Fear&Greed), rolling cross-asset correlation.

## 6. Automation

```bash
make install && source .venv/bin/activate     # venv + requirements
cp .env.example .env         # optional secrets
make data features train simulate predict     # or:  make all
```
* **Scripts:** research notebooks are exported to `src/*.py`; `notebooks/workflow.ipynb` calls them end to end
  (download → transform → train → simulate → latest trades).
* **Dependencies:** `requirements.txt` (+ Dockerfile).
* **Cron:** `cron/run_daily.sh` (lock-protected). Hourly `5 * * * *` run uses the already-trained models to score the newest
  bar; a weekly run with `--retrain` refreshes the models. Crontab lines are in the script header.
* **Two regimes:** `--source api` (download incrementally from the providers) or `--source file` (use the feature file
  already on disk / shared drive - set `FEATURES_URL` to a direct-download link for first use; no loading/transformations).
  `--source synthetic` is an offline smoke-test generator.
* **Incremental loading:** each raw file only fetches bars newer than its last timestamp; features recompute only the tail.
* **Atomic writes** (`tmp` + rename) so a crashed run never corrupts stored data.

## 7. Bonus components
* `src/notify.py` - Telegram message with the latest signals (`--notify`)
* `src/broker.py` - Binance **testnet** order placement (dry-run by default; entries only, exits not automated)
* `dashboard/app.py` - Streamlit monitor (signals, strategy table, equity/drawdown, model quality, feature importance, signal history)
* `Dockerfile`, `Makefile`, `.github/workflows/ci.yml`, `deploy/README.md` (cloud recipes), `tests/test_core.py`

## 8. Project structure
```
README.md  requirements.txt  Dockerfile  Makefile  .env.example
src/        config.py store.py data_loader.py features.py train.py simulate.py analytics.py eda.py results.py predict.py
            report.py notify.py broker.py pipeline.py (CLI)
notebooks/  01_eda  02_modeling  03_simulation  04_benchmark_analysis  workflow
tests/      test_core.py   (look-ahead, simulator accounting, walk-forward purging, metrics)
cron/       run_daily.sh        dashboard/  app.py        deploy/  README.md
reports/    CSV + PNG outputs (small, may be committed);  data/ is git-ignored
```

## Results

<!-- RESULTS:START -->

> **No real-market run has been executed yet.** Run `make real-quick` (or `make real`); this block is then replaced automatically by
> the generated `reports/RESULTS.md` (model quality, strategies vs benchmarks, alpha/beta, fold stability, permutation test, cost
> sensitivity, rule-based verdict flags). A demonstration of the same report on **synthetic** data is in
> [`reports/demo_synthetic/RESULTS.md`](reports/demo_synthetic/RESULTS.md).

<!-- RESULTS:END -->

### Your interpretation (write after the real run - 3-5 sentences)
Did the best strategy beat BTC buy & hold after costs, and is that outperformance statistically distinguishable from luck (alpha t-stat,
Sharpe CI, deflated Sharpe, permutation p-value)? Was it stable across windows? Which tickers/hours failed (`errors_*.csv`)?

## Verification status

| Item | Status |
|---|---|
| Features, incremental update (equivalence test vs full recompute), training (LR/RF/HGB/MLP/Ridge), tuning (random-search path), exact + vector simulation, reports, predict | ran on synthetic data |
| Deep EDA, extended analytics, permutation test, cost sensitivity, RESULTS.md generator | ran on synthetic data; known-answer unit tests (`tests/test_analytics.py`) |
| All five notebooks | executed with stored outputs on synthetic data (`workflow.ipynb` on its own small synthetic run) |
| Binance bulk/REST, funding, Fear&Greed parsing and paging | **mocked-HTTP tests only** (`tests/test_data_loader_mock.py`); live endpoints **not run** by the author |
| XGBoost / Optuna / Parquet code paths | **not run** (packages unavailable in the build sandbox); fallbacks ran instead |
| Unit tests | 23 tests pass; the sandbox had no pytest, so they were run with a minimal stand-in - run `make test` on your machine |
| Docker, Streamlit dashboard, Telegram, testnet broker, cloud recipes | **not run** |
| Real-market results | **none yet** - `make real-quick` |

## Limitations & honest caveats
* **Survivorship bias:** the universe is today’s liquid pairs; some (e.g. MATIC→POL, FTM→S) stop or change history.
* Crypto 24-hour returns are noisy; small AUC edges (0.52-0.56) are typical and can vanish after costs - evaluate by simulation, not accuracy.
* **Fixed probability threshold:** calibration drifts between folds; in the synthetic demo two early folds produced no trades at
  P >= 0.55. Check `fold_performance.csv` for dormant windows on real data; a per-fold quantile threshold is a natural next step.
* **S4 may collapse into S3:** if the model only fires in high-volatility hours anyway, the regime filter removes nothing (this happened
  in the synthetic demo - see the overlap cell in notebook 03). Verify on real data before presenting S4 as a distinct strategy.
* Backtest fills assume you can trade at the next open with the stated slippage; real slippage on small caps can be worse.
  Funding costs for the short leg are not modeled. Not financial advice.
