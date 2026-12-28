# Black-Litterman: published experiments, repeated

The numerical examples of the Black-Litterman papers we could obtain, recomputed with
`estimate.implied_returns`, `estimate.black_litterman` and `optimize`.

```bash
uv run python examples/black_litterman/worked_examples.py   # six papers, printed inputs
uv run python examples/black_litterman/seven_countries.py   # Black and Litterman 1991/1992
uv run python examples/black_litterman/data.py              # download Ken French's files
uv run python examples/black_litterman/backtests.py         # three back-tests on that data
uv run python examples/black_litterman/simplification.py    # moFinOpt against raw Fusion
```

`report.tex` summarises the findings and shows what moFinOpt contributed. Build it with
`pdflatex -output-directory build/black_litterman examples/black_litterman/report.tex`.

All of them need a MOSEK license. The scripts compare each result with the printed
number. `ok` means it agrees within the stated tolerance, `differs` marks a disagreement
we looked into and list below, and `FAIL` is anything else. Tolerances are half a printed
digit where the inputs allow it, and wider where rounded inputs are amplified (Idzorek's
tables 2, 7 and 8) or values were read off a chart (He and Litterman's charts 2 to 7).

## Printed inputs

| Paper | Result |
|---|---|
| [Black and Litterman 1991][bl91], [1992][bl92] | Partly. See below |
| [He and Litterman 1999][hl] | All but chart 1B |
| [Idzorek 2005][idz] | Tables 1, 2, 4, 6, 7, 8 |
| [Meucci 2010][meucci] | Five of six prior returns; the frontier only in part |
| [Chen, Da and Schaumburg][da] | Both tables, if two rows use twice the stated Omega |
| [Park 2023][park] | Tables 1 and 3, within the rounding of the printed covariance |
| [Florencio 2026][flo] | Prior and confidences; not the posterior |

Where the papers and the recomputation disagree:

- **He and Litterman, chart 1B.** The printed shifts (Germany +1.7%, France -0.6%, UK
  -0.4%) are smaller than our reading of the text requires.
- **Idzorek, table 8.** The information ratio 0.0699 is residual return over residual
  risk. Active return over active risk is 0.110.
- **Idzorek, section 3.2.** Not an error, a shortcut: the numerical search for the view
  variance that matches a confidence `c` has the solution `(1 - c) / c * p' Sigma p`.
- **Meucci.** The prior return of Switzerland is 7.9%, printed as 9. In figure 1 the US
  weight falls at every risk aversion as described, but Germany gains only at the
  aggressive end. The inputs are printed without decimals.
- **Chen, Da and Schaumburg.** The rows Omega = 10 and 100 of the first table match
  Omega = 20 and 200. One row of the second (rho = 0.5) misses by 0.06 against a
  rounding tolerance of 0.055.
- **Park.** The Coca-Cola view appears as +0.5% in one equation and -0.5% in the text.
  With -0.5% all 13 posterior means are inside the rounding band, with +0.5% 12 are. The
  covariance has one significant digit, so this is a weak test. The skew-normal tables 5
  to 9 are not repeated.
- **Florencio.** Table 3's view returns (0.080, -0.061) don't follow from the paper's
  equation 17, which gives (0.0975, -0.035). Neither pair gives the printed posterior.

### Black and Litterman, seven countries

The printed correlations have two decimals, and optimal weights are very sensitive to
them. So we recompute each table for 2,000 random inputs that round to the printed ones
and count the printed entries inside the 99% band.

| Table | Correlation with print | Entries in band |
|---|---|---|
| III, historical means | 0.975 | 12 of 20 |
| IV, equal means | 0.963 | 20 of 20 |
| V, equal risk-adjusted means | 0.910 | 5 of 20 |
| VI, equilibrium premiums | 0.999 | 13 of 20 |
| VII, market portfolio from table VI | 0.509 | 8 of 20 |
| VIII, moderate view | 0.991 | 11 of 20 |
| IX, returns given a view | 0.999 | 5 of 20 |
| X, portfolio given a view | 0.992 | 5 of 20 |
| XII, economists' views | 0.925 | 2 of 20 |

- **Tables IV, VI, VII and XII only make sense if the premiums of foreign bonds and
  equities include the currency premium**, while the volatilities are those of hedged
  returns. Read as hedged premiums, table VI implies weights with a correlation of -0.11
  to the market portfolio it is meant to reproduce. This is our inference: the paper
  doesn't say so.
- Rounding does not explain the rest. The pattern of the tables is reproduced, the exact
  entries mostly aren't. The largest gap is the German currency in table XII.
- Without short sales, table IV matches (largest gap 1.3 points) and table V doesn't
  (correlation 0.50). III and VIII are in between.
- Table XIII doesn't state its confidence. The best single value gives 0.84.
- The three-asset example matches. So do the market's risk and premium, within 0.1 and
  0.15 points. The two halves of table XVII need different risk aversions (32 and 11).
- Table XVIII comes out within 0.3 points from our equilibrium premiums. But the US bond
  premium in table VI gives 2.94% for US bonds alone, where table XVIII prints 2.14%.
- The historical simulations need Goldman Sachs data and are not repeated.

## Back-tests

The papers use MSCI, WRDS and CRSP data. We use Ken French's 49 US industries, grouped
into approximate GICS sectors for the first two. This tests the methods, not the printed
numbers. Intervals are 95% block bootstraps of the difference in annual Sharpe ratio.

**[Bertsimas, Gupta and Paschalidis 2012][bgp]: a fixed view on ten sectors, 1998 to
2009.** The paper finds that whether a high or a low `q` pays depends on the window. That
holds here:

| Mean excess return, % a year | q = -15% | q = 0 | q = 15% | Markowitz |
|---|---|---|---|---|
| June 1998 to December 2009 | 3.8 | 0.5 | -1.8 | -7.1 |
| December 1999 to December 2009 | -4.3 | -1.4 | 4.9 | -9.9 |

Realised risk is about 19% against a target of 15.73%, as in the paper. With q = 0 the
Sharpe ratio is 0.36 above Markowitz [-0.14, 1.01] and 0.04 below the market
[-0.20, 0.18]. The view portfolio's equilibrium return is printed as 0.3862%, but the
paper's table 1 implies 0.043%. Nor are that table's Black-Litterman weights a
combination of the market and the view, as theory requires: they miss by up to 4 points.
Its inverse-optimisation portfolios are not repeated, because the definitions are in an
e-companion we couldn't get. Section 5.2 doesn't restate tau, so we use 1/24 from section 2.

**[CVaR with Black-Litterman views, arXiv 1706.03287][cvar]: eleven sectors, 2002 to
2016.** As in the paper, the risk-minimising portfolios have better risk-adjusted returns
than the market, and `tau` moves the portfolio from one to the other. Unlike the paper,
the market also has the lower average return here. Blending with tau = 1 adds 0.18 to the
market's Sharpe ratio [0.00, 0.39], and no blend beats plain risk minimisation by a
visible margin. Only the normal model is repeated: the mixture model and tables 3 to 6 are
not.

**[Li and Hsieh, arXiv 2307.03391][lh]: adaptive windows and five-factor views, 2013 to
2022.** The main result is not reproduced on industries:

| Sharpe ratio, no costs | Paper, 100 stocks | Here, 49 industries |
|---|---|---|
| Adaptive Black-Litterman | 0.68 | 0.28 to 0.46 |
| Same without Black-Litterman | 0.22 | 0.88 |
| Static mean-variance | 0.67 | 0.49 |
| Equal weights | 0.76 | 0.60 |

The range covers `kappa / tau` from 0.01 to 100, which the paper doesn't state. The gap to
the version without Black-Litterman is within noise ([-1.37, 0.19] at 0.01). Equal weights
beat Black-Litterman in both studies. The universe differs, so this doesn't refute the
paper. Its simulated stress test (table 2) is not repeated.

## Not repeated

- **No usable inputs:** Bevan and Winkelmann 1998 (descriptive), arXiv 1811.09309 and
  1601.00354 (theory).
- **Proprietary, simulated or language-model data; only skimmed:** arXiv 2404.18822,
  2505.02185, 2509.11528, 2511.21850, 2301.13594, 2504.14345, 2610.31074, 2605.29413, and
  the IBES study of Chen, Da and Schaumburg.
- **Not obtained:** Walters' two surveys, Satchell and Scowcroft 2000, Kolm and Ritter
  2017 and 2021, Fusai and Meucci 2003, Beach and Orlov 2007, Bessler et al., Allaj, and
  arXiv 2308.09264.

[bl91]: https://people.duke.edu/~charvey/Teaching/BA453_2006/Black_Litterman_GAA_1991.pdf
[bl92]: https://people.duke.edu/~charvey/Teaching/BA453_2006/Black_Litterman_Global_Portfolio_Optimization_1992.pdf
[hl]: https://people.duke.edu/~charvey/Teaching/BA453_2006/GS_The_intuition_behind.pdf
[idz]: https://people.duke.edu/~charvey/Teaching/BA453_2006/Idzorek_onBL.pdf
[meucci]: https://cdn.interactiveadvisors.com/19092501/documents/third-party/ssrn-id1117574.pdf
[da]: https://www3.nd.edu/~zda/BL_JOI.pdf
[park]: https://arxiv.org/abs/2310.12333
[flo]: https://arxiv.org/abs/2607.20533
[bgp]: https://www.mit.edu/~dbertsim/papers/Finance/Inverse%20Optimization%20-%20A%20New%20Perspective%20on%20the%20Black-Litterman%20Model.pdf
[cvar]: https://arxiv.org/abs/1706.03287
[lh]: https://arxiv.org/abs/2307.03391
