> ## WARNING - SYNTHETIC DATA
>
> Everything below comes from the offline *synthetic* generator (random walks with a planted weak signal).
> It exercises the code; it says **nothing** about real markets and must not be quoted as a result.
> Run `make real` (needs internet) to produce real-market numbers in `reports/`.

Test period (all walk-forward windows pooled): **2025-06-07 -> 2026-11-29**, 6 folds, 10 symbols, probability threshold used **0.550**, generated 2026-11-30 12:30 UTC.

### 1. Model quality (mean over walk-forward folds)

| model | auc | avg_precision | prec_top10 | base_rate | edge_vs_base (top decile) |
|---|---|---|---|---|---|
| lr | 0.5483 | 0.3676 | 0.401 | 0.3295 | 0.0715 |
| mlp | 0.5393 | 0.3604 | 0.3921 | 0.3295 | 0.0626 |
| rf | 0.5508 | 0.3629 | 0.3821 | 0.3295 | 0.0526 |
| xgb | 0.5382 | 0.3641 | 0.397 | 0.3295 | 0.0674 |

AUC per fold (a stable edge should stay above 0.5 in every fold):

| fold | lr | mlp | rf | xgb |
|---|---|---|---|---|
| 1 | 0.568 | 0.55 | 0.568 | 0.622 |
| 2 | 0.542 | 0.544 | 0.56 | 0.525 |
| 3 | 0.549 | 0.545 | 0.562 | 0.535 |
| 4 | 0.58 | 0.537 | 0.573 | 0.553 |
| 5 | 0.53 | 0.53 | 0.504 | 0.485 |
| 6 | 0.52 | 0.529 | 0.538 | 0.509 |

### 2. Strategies vs buy-and-hold benchmarks (after 0.10% fee + 0.05% slippage per side)

Strategies: **S1** = threshold, equal size, no risk mgmt; **S2** = top-3 per hour, equal size; **S3** = top-3 + stop/target + prob-sized; **S4** = S3 only in high-vol regime; **S5** = long-short (top/bottom 2).

| strategy | CAGR | Sharpe [95% CI] | Sortino | Max DD | DD days | Calmar | PSR(>0) | DSR | Exposure |
|---|---|---|---|---|---|---|---|---|---|
| S1 | 14.9% | 0.53 [-0.92, 2.00] | 0.51 | -49.5% | 107 | 0.30 | 0.74 | 0.09 | 33.3% |
| S2 | 18.1% | 0.59 [-0.95, 2.15] | 0.55 | -47.0% | 107 | 0.39 | 0.76 | 0.10 | 33.1% |
| S3 | -6.0% | 0.03 [-1.45, 1.66] | 0.03 | -54.2% | 107 | -0.11 | 0.52 | 0.03 | 27.6% |
| S4 | -6.0% | 0.03 [-1.45, 1.66] | 0.03 | -54.2% | 107 | -0.11 | 0.52 | 0.03 | 27.6% |
| S5 | -72.1% | -2.70 [-4.17, -1.21] | -3.55 | -86.3% | 538 | -0.84 | 0.00 | 0.00 | 92.6% |
| BTC buy&hold | -32.7% | 0.12 [-1.33, 1.61] | 0.16 | -83.1% | 313 | -0.39 | 0.56 | n/a | n/a |
| Equal-weight buy&hold | 5.7% | 0.37 [-1.28, 2.05] | 0.52 | -47.4% | 332 | 0.12 | 0.67 | n/a | n/a |

Sharpe/Sortino use **daily** returns (x sqrt(365)); CI = 95% circular block bootstrap. PSR = probability the true Sharpe is > 0; DSR = same but deflated for having compared several strategies (>0.95 is the usual bar).

### 3. Is the outperformance real? (daily returns, Newey-West t-stats, paired block bootstrap)

| strategy vs BTC buy&hold | excess CAGR | alpha (ann.) | alpha t-stat | beta | info ratio | P(Sharpe > BTC) |
|---|---|---|---|---|---|---|
| S1 | 47.6% | 22.5% | 0.73 | 0.28 | 0.16 | 0.72 |
| S2 | 50.9% | 24.5% | 0.78 | 0.24 | 0.17 | 0.75 |
| S3 | 26.7% | -1.1% | -0.04 | 0.19 | -0.12 | 0.46 |
| S4 | 26.7% | -1.1% | -0.04 | 0.19 | -0.12 | 0.46 |
| S5 | -39.4% | -120.7% | -3.83 | 0.18 | -1.42 | 0.00 |

### 4. Stability across walk-forward windows (return inside each test window)

| fold | window | S1 | S2 | S3 | S4 | S5 | BTC buy&hold | Equal-weight buy&hold |
|---|---|---|---|---|---|---|---|---|
| 1 | 2025-06-07 -> 2025-09-05 | 0.0% | 0.0% | 0.0% | 0.0% | -16.5% | -3.5% | 3.0% |
| 2 | 2025-09-05 -> 2025-12-04 | 0.0% | 0.0% | 0.0% | 0.0% | -33.3% | 1.7% | -5.2% |
| 3 | 2025-12-04 -> 2026-03-04 | 0.8% | 0.8% | 0.8% | 0.8% | -19.8% | -24.8% | -4.6% |
| 4 | 2026-03-04 -> 2026-06-02 | 1.6% | 1.6% | 4.3% | 4.3% | -24.3% | 16.9% | -13.4% |
| 5 | 2026-06-02 -> 2026-08-31 | 63.5% | 65.6% | 47.0% | 47.0% | -16.4% | 55.3% | 38.3% |
| 6 | 2026-08-31 -> 2026-11-29 | -25.7% | -24.0% | -40.6% | -40.6% | -46.1% | -59.4% | -2.0% |

### 5. Random-signal permutation test (ranking skill)

Real mean net return per trade **0.89%** over 7025 trades vs **0.06%** +/- 0.06% when the probabilities are shuffled across symbols inside each hour (500 shuffles): z = 14.01, **p = 0.002**.

### 6. Cost sensitivity (total return of the exact simulation)

| strategy | 0x cost | 0.5x cost | 1x cost | 2x cost |
|---|---|---|---|---|
| S1 | 92.6% | 53.8% | 22.8% | -21.8% |
| S2 | 98.8% | 59.5% | 27.9% | -17.7% |
| S3 | 180.5% | 58.7% | -8.7% | -69.8% |
| S4 | 180.5% | 58.7% | -8.7% | -69.8% |
| S5 | 112.5% | -35.7% | -85.0% | -99.0% |

### Verdict flags (computed by fixed rules - interpret them in the README)

- Best strategy by Sharpe: **S2** - CAGR 18.1%, Sharpe 0.59 [-0.95, 2.15], max drawdown -47.0%.
- BTC buy&hold over the same period: CAGR -32.7%, Sharpe 0.12, max drawdown -83.1%.
- Beats BTC buy&hold on CAGR: **yes**; on Sharpe: **yes**; on max drawdown: **yes**.
- Sharpe 95% CI excludes 0: **no**; deflated Sharpe > 0.95: **no**.
- Ranking beats shuffled probabilities at 5%: **yes** (p = 0.002).
- Best strategy beat BTC in **4 of 6** windows and was positive in **3 of 6**.
- With 2x the assumed costs the best strategy returns -17.7% (1x: 27.9%, 0x: 98.8%).
