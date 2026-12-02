# Market regime detection and adaptive position sizing

**Does detecting market regimes (Hidden Markov Model, Bayesian change-point detection) improve a simple volatility-targeting strategy on equities, after costs and without look-ahead bias?**

All models (HMM filter, GARCH, BOCPD, Deflated Sharpe Ratio) are coded from scratch with `numpy` and `scipy`. No black-box library is used for the models.

## Key results

The tests trade the S&P 500 (SPY) from 2003 to 2026, entirely out of sample. Transaction costs are 2 bps per unit of turnover.

| Strategy | CAGR | Vol | Sharpe | Max drawdown | Turnover / year |
|---|---|---|---|---|---|
| Vol-target, EWMA forecast (benchmark) | 7.7 % | 10.5 % | 0.76 | −24.6 % | 6.2 |
| Vol-target, GARCH walk-forward | 7.4 % | 9.9 % | 0.77 | −25.4 % | 7.4 |
| Vol-target, HMM walk-forward | 6.6 % | 9.8 % | 0.71 | −26.1 % | 14.5 |
| Vol-target, BOCPD forecast | 7.8 % | 9.9 % | 0.81 | −24.7 % | **4.7** |
| **Final: vol-target BOCPD + HMM crisis flag** | **7.8 %** | **9.7 %** | **0.82** | **−18.1 %** | 5.2 |

With cash earning the 3-month T-bill rate (^IRX) and the Sharpe ratio measured on excess returns, the final strategy has a Sharpe of **0.68**, a CAGR of 8.2 % and a max drawdown of −16.7 %.

**What the project shows:**

1. **A better forecast does not make a better strategy.** GARCH has the lowest forecast error (RMSE). Yet BOCPD gives the best strategy, because its forecast is stable (lowest turnover). Bias and the timing of errors matter more than average accuracy.
2. **Each model is useful for one task only.**
   - BOCPD sizes the position well, but it almost never detects a return to calm, so it fails as an on/off signal.
   - The HMM forecasts volatility poorly, but it recognises long crises.
3. **The crisis flag is insurance, not alpha.** Its whole drawdown gain comes from 2008. On 2015-2026 it costs 0.4 % of return per year, with no drawdown benefit.
4. **Robustness across markets.** The same strategy, with the same parameters, was applied to five indices: S&P 500, Nasdaq, Russell 2000, DAX and Nikkei.
   - The **risk reduction generalises on all 5 markets**: max drawdown is divided by 2 to 3, and BOCPD always trades less than EWMA.
   - The **Sharpe gain over buy & hold does not generalise**: it only appears on US large caps and tech. The Nikkei is the worst case.

## Method

### Models

| Model | Implementation | Role |
|---|---|---|
| EWMA volatility | λ = 0.94 (RiskMetrics) | benchmark forecast |
| GARCH(1,1) | maximum likelihood with `scipy.optimize`, BIC test against EWMA | volatility forecast |
| Gaussian HMM, 2 and 3 regimes | mixture fitted by maximum likelihood, transition matrix counted from volatility regimes, causal forward filter in log-space | crisis probability |
| BOCPD (Adams & MacKay, 2007) | run-length recursion, Normal–Inverse-Gamma prior, Student-t predictive, hazard 1/250 | volatility forecast |

### Strategy

- **Vol-targeting:** w_t = min(10 % / σ̂_t, 1.5).
- **Crisis flag:** go to cash when the HMM crisis probability exceeds 50 %, and come back only when it falls below 20 % (hysteresis).
- **Final position:** vol-target BOCPD × (1 − crisis flag).
- **Timing:** the decision is made at the close of day t and applied to the return of day t+1.

### Avoiding look-ahead and overfitting

- **Walk-forward:** GARCH and the HMM are re-estimated every year on an expanding window. BOCPD has no estimated parameter.
- **Fixed parameters:** all thresholds (10 % target, 1.5 cap, 50 % / 20 % flag, hazard 1/250) were fixed in advance. None was optimised on the backtest.
- **Deflated Sharpe Ratio** (Bailey & López de Prado):
  - each strategy variant tested is counted (N = 15 trials);
  - the best Sharpe expected by luck is SR₀ = 0.24;
  - the final strategy has DSR = 0.997.
- **Robustness checks:**
  - transaction costs from 0 to 10 bps: the ranking never changes;
  - two sub-periods, 2003-2014 and 2015-2026;
  - five other equity indices.

## Limitations

- **Sharpe differences are small.** The gaps between strategies (≈ 0.06) are well below the standard error of a Sharpe ratio over 24 years (≈ 0.2).
- **Only one long crisis in the sample.** The flag's benefit relies on 2008 alone.
- **No dividends in the cross-market test.** Except for the DAX, the indices are price indices, which penalises vol-targeting relative to buy & hold.
- **Implicit choices.** The true number of trials exceeds 15: choices such as the 10 % target were made, even if never tuned.
- **Simplified HMM.** It is not fitted with Baum-Welch: the transition matrix is estimated by counting daily transitions between volatility regimes.

## Notebooks

The notebooks are written in French and must be run in order. Notebooks 04, 05 and 07 save forecasts to `data/`, which the later notebooks load.

| # | Notebook | Content |
|---|---|---|
| 01 | `01_donnees_backtest` | data, backtest engine, buy & hold, vol-target, 200-day moving average |
| 02 | `02_hmm_from_scratch` | 2-regime Gaussian mixture, regime persistence, HMM forward filter, hysteresis |
| 03 | `03_hmm_3_regimes` | 3-regime HMM, BIC, HMM-driven vol-target |
| 04 | `04_prevision_vol` | EWMA and GARCH(1,1) forecasts, forecast evaluation (bias, RMSE, MAE) |
| 05 | `05_walk_forward` | walk-forward GARCH and HMM, out-of-sample crisis probability |
| 06 | `06_drapeau_crise` | HMM crisis flag with hysteresis, Probabilistic and Deflated Sharpe Ratio |
| 07 | `07_bocpd` | BOCPD from scratch: simulation test, failed flag, volatility forecast |
| 08 | `08_strategie_finale` | final strategy, robustness to costs and sub-periods, project conclusion |
| 09 | `09_pistes` | forecast combination, risk-free rate, test on 5 equity indices |

## Package

The models used in the final strategy are also packaged in `src/regimes_quant`:

| Module | Content |
|---|---|
| `data.py` | Yahoo Finance download, risk-free rate (^IRX) |
| `backtest.py` | backtest engine with costs and risk-free rate, performance summary, vol-targeting, hysteresis |
| `volatility.py` | EWMA, walk-forward GARCH(1,1), BOCPD, forecast evaluation |
| `hmm.py` | 3-regime HMM estimation, forward filter, walk-forward crisis probability |
| `stats.py` | Probabilistic and Deflated Sharpe Ratio |

The final strategy in a few lines:

```python
from regimes_quant import (telecharger, taux_sans_risque, prevision_bocpd, p_crise_hmm_wf,
                           hysteresis, vol_target, run_backtest, summary)

rets, logrets = telecharger("SPY")
p_crise = p_crise_hmm_wf(logrets)                 # 2003-2026, walk-forward
rets = rets.loc[p_crise.index]

w = vol_target(prevision_bocpd(logrets).loc[rets.index]) * (1 - hysteresis(p_crise, 0.5, 0.2))
summary(run_backtest(w, rets, taux_sans_risque(rets.index)), "Final strategy")
```

## Setup

```bash
uv sync
uv run jupyter lab
```

Data is downloaded from Yahoo Finance with `yfinance`: SPY, ^IRX, ^GSPC, ^IXIC, ^RUT, ^GDAXI and ^N225. Results can differ very slightly from one download to the next, because Yahoo re-adjusts historical prices.

## References

- Adams, R. P. & MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection*.
- Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio*.
- Bollerslev, T. (1986). *Generalized Autoregressive Conditional Heteroskedasticity*.
- Hamilton, J. D. (1989). *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*.
- J.P. Morgan / Reuters (1996). *RiskMetrics Technical Document*.
- Moreira, A. & Muir, T. (2017). *Volatility-Managed Portfolios*.
