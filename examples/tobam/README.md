# TOBAM's experiments, repeated with moFinOpt

TOBAM's published research on the diversification ratio (DR) and the most-diversified
portfolio (MDP), recomputed with `objective.MaximizeDiversification`,
`objective.MinimizeRisk` and `risk_budgeting`.

| Source | Script |
|---|---|
| Choueifaty and Coignard (2008), *Toward Maximum Diversification* | `synthetic.py`, `study_2008.py` |
| Choueifaty, Froidure and Reynier (2013), *Properties of the Most Diversified Portfolio* | `synthetic.py`, `study_2013.py` |
| Froidure, Jalalzai and Choueifaty (2019), *Portfolio Rho-Presentativity* | `synthetic.py`, `study_2019.py` |
| TOBAM dashboard (November 2022), *Maximum Diversification vs Minimum Volatility* | `synthetic.py`, `study_2022.py` |

```bash
uv run --with scipy python examples/tobam/synthetic.py
uv run --with yfinance --with pyarrow python examples/tobam/fetch.py   # about 5 minutes, into build/tobam
uv run --with pyarrow python examples/tobam/study_2008.py [industries|europe|sp500]
uv run --with pyarrow python examples/tobam/study_2013.py
uv run --with pyarrow python examples/tobam/study_2019.py
uv run --with pyarrow python examples/tobam/study_2022.py [stocks|industries]
```

## Worked examples: replicated

These need no market data. All 96 checks hold, including every weight in tables 1 to 4
of the 2013 paper. One printed number is wrong: equation 7.5 of the 2019 paper gives
the weights (0.31, 0.32, 0.36), which sum to 0.99. The middle one is 0.336.

## Market studies: repeated on other data

TOBAM used licensed MSCI, S&P, Dow Jones and Bloomberg data, so these are **not
replications**: the method is theirs, the universe is not. The stand-ins are Ken
French's portfolios (no survivorship bias, but already diversified, which depresses the
DR) and S&P 500 members with Yahoo prices (stocks, but only 151 of about 500 in 1996 and
284 in 2008: strong survivorship bias, which flatters every strategy against the index).

Sharpe ratios, paper against here (2022: return/risk):

| Study | Universe | Market | EW | MV | MDP |
|---|---|---|---|---|---|
| 2008, US, 1992-2008 | paper, S&P 500 | 0.39 | 0.54 | 0.59 | **0.66** |
| | 49 industries | 0.44 | **0.58** | 0.49 | 0.55 |
| | S&P 500 survivors, from 1996 | 0.29 | 0.70 | 0.75 | **0.84** |
| 2008, Europe, 1992-2008 | paper, Euro Stoxx | 0.37 | 0.52 | 0.87 | **0.96** |
| | 25 European portfolios | 0.53 | 0.53 | **0.70** | 0.56 |
| 2013, World, 1999-2010 | paper, MSCI World | 0.00 | 0.16 | 0.36 | **0.42** |
| | 100 regional portfolios | 0.10 | 0.32 | **0.55** | 0.43 |
| 2022, US, 1999-2022 | paper, fund and index | 0.29 | | 0.41 | **0.54** |
| | S&P 500 survivors | 0.43 | 0.66 | **0.85** | 0.78 |
| | 49 industries | 0.43 | 0.53 | **0.66** | 0.52 |

What carries over:

- The MDP has the highest DR everywhere. On US industries it is 1.54 times the market's
  on average (exhibit 7, for the Eurozone: "about 1.5"); on the 25 European portfolios
  only 1.07 times.
- It has a higher Sharpe ratio than the market in every run, but the 95% bootstrap
  interval excludes zero only for the World portfolios and the 1999-2022 survivors.
- Dropping a random third of the universe changes little (exhibit 6): the correlation
  with the full MDP is 0.90 to 0.98 in the US.
- Shrinking the correlations by half barely moves the results and lowers the turnover of
  the optimised portfolios (table 7).
- Minimum variance leans on low-volatility stocks: 72% in the calmest quintile against
  34% for the MDP (figure 3). Its relative return depends more on the market (R2 of 44%
  against 18%; figure 6).
- The 2019 paper's properties: the flat correlation spectrum of the MDP, a long-only
  condition number near 1e3 while the usual one reaches 1e18, the DR read from returns
  alone, and the short funds given away by their negative exposure.

What does not:

- **The MDP beating minimum variance.** It leads in two of the six runs and trails in
  four, and no difference is significant: every 95% interval for the gap contains zero.
- The significant Eurozone alpha of 2008 (t = 4.14): here t = 0.32. Over the full period
  no MDP alpha in the 2008 and 2013 studies has |t| > 2.

## Departures from the papers

- 2008: S&P 500 members start in 1996, when the membership list does. The 4% risk limit
  and the 5/10/40 rule apply to stocks only; the portfolio universes get the 10% cap alone.
- 2013: 10% instead of 1.5% maximum weight, no turnover penalty, and a one-day lead-lag
  covariance in place of the unpublished "plesiochronous" estimator.
- 2019: 134 funds instead of 2278, and not TOBAM's own; figure 5 adds stocks in random
  order, as historical capitalisations were not available.
- 2022: both strategies rebuilt, since the fund and the index are not public.

Left out: exhibit 5 of 2008 (Lehman's ERA model), the MSCI minimum volatility column of
2013, the credit spread of the 2022 rate regression, and the geometric drawings of 2019
(figures 2 to 4 and 6; their matrices are checked). TOBAM's other dashboards are behind
a request form or concern crypto, climate and autocracy risk, and were not studied.
