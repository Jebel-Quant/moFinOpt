# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Three Black-Litterman back-tests, repeated on Ken French's US industries.

- ``static``: Bertsimas, Gupta and Paschalidis (2012), section 5: one fixed view on ten
  sectors, June 1998 to December 2009.
- ``cvar``: *Incorporating Black-Litterman Views in Portfolio Construction when Stock
  Returns are a Mixture of Normals* (arXiv 1706.03287), sections 5.2 and 5.3, for the
  normal model: CVaR minimisation blended with the market, 1987 to 2016.
- ``adaptive``: Li and Hsieh, *On Unified Adaptive Black-Litterman Mean-Variance Portfolio
  Management* (arXiv 2307.03391), section 3: views from the five-factor model, 2013 to 2022.

The papers use MSCI, WRDS and CRSP data, so these test the method, not the printed numbers.

uv run python examples/black_litterman/data.py
uv run python examples/black_litterman/backtests.py [static|cvar|adaptive]
"""

from __future__ import annotations

import math
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd
from common import Array, numbers, posterior
from data import daily, riskfree, sectors

from mofinopt import constraint, estimate, objective, optimize, risk

VIEW = np.array([-0.10, 0, 0, -0.20, 0.40, -0.10, 0.30, 0, -0.40, 0.10])


def weights_of(result: object) -> Array:
    """The optimal weights as an array."""
    return np.array(list(result.weights.values()))


def sharpe_gap(a: Array, b: Array, per_year: int, block: int, draws: int = 5000) -> str:
    """Annualised Sharpe ratio of ``a`` minus that of ``b`` (excess returns), 95% block bootstrap."""
    x = np.column_stack([a, b])
    rng = np.random.default_rng(0)
    starts = rng.integers(len(x), size=(draws, -(-len(x) // block)))

    def gap(sample: Array) -> Array:
        ratios = sample.mean(axis=-2) / sample.std(axis=-2, ddof=1) * np.sqrt(per_year)
        return ratios[..., 0] - ratios[..., 1]

    offsets = np.arange(block)
    values = [gap(x[((s[:, None] + offsets) % len(x)).ravel()[: len(x)]]) for s in starts]
    low, high = np.quantile(values, [0.025, 0.975])
    return f"{gap(x):+.2f} [{low:+.2f}, {high:+.2f}]"


def factor_covariance(window: Array, factors: int = 3) -> Array:
    """Annualised covariance: the top eigenvectors plus the diagonal that restores the variances."""
    sample = 12 * np.cov(window.T)
    values, vectors = np.linalg.eigh(sample)
    top = (vectors[:, -factors:] * values[-factors:]) @ vectors[:, -factors:].T
    return top + np.diag(np.diag(sample - top))


def target_risk(mean: Array, sigma: Array, volatility: float) -> Array:
    """The unconstrained mean-variance portfolio scaled to a volatility."""
    direction = np.linalg.solve(sigma, mean)
    return volatility * direction / np.sqrt(direction @ sigma @ direction)


def static() -> None:
    """Bertsimas et al., table 2 (its BL rows) and figures 3 and 4."""
    returns, shares = sectors()
    returns, shares = returns.iloc[:, :10], shares.iloc[:, :10]
    shares = shares.div(shares.sum(axis=1), axis=0)
    excess = returns.sub(riskfree(), axis=0)

    def blend(sigma: Array, market: Array, q: float, tau: float) -> tuple[Array, Array]:
        """Posterior mean and covariance of the returns; the paper's omega is 0.0002."""
        prior = estimate.implied_returns(sigma, market, 2.5).vector
        mean = posterior(prior, tau * sigma, VIEW, q, 0.0002)
        joint = tau * sigma @ VIEW
        return mean, (1 + tau) * sigma - np.outer(joint, joint) / (VIEW @ joint + 0.0002)

    print("\n=== Bertsimas, Gupta and Paschalidis: one static view on ten sectors")
    # Whatever the covariance, the BL optimum is a combination of the market and the view.
    printed_market = numbers("7.15 4.54 10.92 10.77 13.47 13.57 15.81 15.16 5.88 2.74")
    printed_blend = numbers("5.03 8.58 10.94 5.56 17.36 9.20 16.93 16.09 2.61 7.71")
    span = np.column_stack([printed_market, VIEW])
    off = printed_blend - span @ np.linalg.lstsq(span, printed_blend, rcond=None)[0]
    print("table 1, printed BL weights minus the best mix of market and view (%):", np.round(off, 1))
    implied = numbers("2.25 3.40 4.10 3.50 3.54 4.30 4.13 6.81 3.56 1.67")
    print(f"table 1, equilibrium return of the view: {VIEW @ implied:.3f}%, the text says 0.3862%")
    date = pd.Timestamp("1998-04-30")
    sigma = factor_covariance(excess.loc[:date].tail(24).to_numpy())
    market = shares.loc["1998-05-31"].to_numpy()
    truth, risk_level = 2.5 * sigma @ market, np.sqrt(market @ sigma @ market)
    print(f"table 2, if the CAPM holds; the market expects {VIEW @ truth:.2%} of the view portfolio")
    rows = {}
    for q in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
        w = target_risk(*blend(sigma, market, q / 100, 1 / 24), risk_level)
        vol = np.sqrt(w @ sigma @ w)
        rows[q] = {"return %": 100 * w @ truth, "std %": 100 * vol, "Sharpe %": 100 * w @ truth / vol}
    base = 100 * market @ truth
    rows["market"] = {"return %": base, "std %": 100 * risk_level, "Sharpe %": base / risk_level}
    print(pd.DataFrame(rows).round(2).to_string())

    dates = excess.loc["1998-06":"2009-12"].index
    books: dict[object, list[float]] = {}
    for date in dates:
        window = excess.loc[: date - pd.offsets.MonthEnd(1)].tail(60).to_numpy()
        sigma, market = factor_covariance(window), shares.loc[date].to_numpy()
        now = excess.loc[date].to_numpy()
        for q in (-15, -10, -5, 0, 5, 10, 15):
            books.setdefault(q, []).append(target_risk(*blend(sigma, market, q / 100, 1 / 24), 0.1573) @ now)
        history = target_risk(12 * window.mean(axis=0), 12 * np.cov(window.T), 0.1573)
        books.setdefault("Markowitz", []).append(history @ now)
        books.setdefault("market", []).append(market @ now)
    table = pd.DataFrame(books, index=dates)
    print("\nfigures 3 and 4, monthly rebalancing to 15.73% risk, returns in excess of cash")
    print(f"the view portfolio earned {1200 * (excess.loc[dates].to_numpy() @ VIEW).mean():.2f}% a year")
    for start in ("1998-06", "1999-12"):
        part = table.loc[start:]
        stats = {
            "mean %": 1200 * part.mean(),
            "std %": 100 * np.sqrt(12) * part.std(),
            "max 24-month std %": 100 * np.sqrt(12) * part.rolling(24).std().max(),
            "Sharpe": np.sqrt(12) * part.mean() / part.std(),
        }
        print(f"from {start}")
        print(pd.DataFrame(stats).T.round(2).to_string())
    print("Sharpe, BL (q = 0) minus Markowitz:", sharpe_gap(table[0].to_numpy(), table["Markowitz"].to_numpy(), 12, 6))
    print("Sharpe, BL (q = 0) minus market:", sharpe_gap(table[0].to_numpy(), table["market"].to_numpy(), 12, 6))


def blended_mean(sample: Array, sigma: Array, market: Array, z: float, tau: float) -> Array:
    """Equation 28: the sample mean pulled towards the mean that makes the market CVaR-optimal.

    Generalised least squares for ``mu + lambda e = z Sigma x / sigma(x)`` with covariance
    ``tau Sigma`` and ``mu = sample`` with covariance ``Sigma``.
    """
    n = len(sample)
    implied = z * sigma @ market / np.sqrt(market @ sigma @ market)
    root = np.linalg.inv(np.linalg.cholesky(sigma))
    design = np.vstack(
        [np.column_stack([root, root @ np.ones(n)]) / np.sqrt(tau), np.column_stack([root, np.zeros(n)])]
    )
    target = np.concatenate([root @ implied / np.sqrt(tau), root @ sample])
    return np.linalg.lstsq(design, target, rcond=None)[0][:n]


def cvar() -> None:
    """Figures 1 to 3 of the CVaR paper for the normal model."""
    returns, shares = sectors()
    returns, shares = returns.loc["1987":"2016"], shares.loc["1987":"2016"]
    normal, alpha = NormalDist(), 0.01
    z = normal.pdf(normal.inv_cdf(alpha)) / alpha
    limits = [constraint.FullyInvested(), constraint.LongOnly()]
    taus = (1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0, 256.0)
    print("\n=== CVaR minimisation blended with the market, eleven sectors, January 2002 to December 2016")
    keep = {}
    for horizon in (60, 120, 180):
        books: dict[str, list[float]] = {}
        for t in range(180, 360):
            window = returns.iloc[t - horizon : t].to_numpy()
            sample, sigma = window.mean(axis=0), np.cov(window.T)
            model = risk.SampleCovariance(sigma)
            markets = {"LstM": shares.iloc[t].to_numpy(), "AvgM": shares.iloc[t - horizon : t].mean().to_numpy()}
            weights = dict(markets)
            weights["StDev"] = weights_of(optimize(model, objective.MinimizeRisk(), limits))
            weights["CVaR"] = weights_of(optimize(model, objective.MeanVolatility(sample, z), limits))
            if horizon == 180:
                for name, market in markets.items():
                    for tau in taus:
                        mean = blended_mean(sample, sigma, market, z, tau)
                        goal = objective.MeanVolatility(mean, z)
                        weights[f"BL {name} tau={tau:g}"] = weights_of(optimize(model, goal, limits))
            for name, w in weights.items():
                books.setdefault(name, []).append(w @ returns.iloc[t].to_numpy())
        table = pd.DataFrame(books)
        tail = -table.apply(lambda x: np.sort(x)[:2] @ [1.0, 0.8] / 1.8)  # the worst 1% of 180 months
        stats = pd.DataFrame({"mean": 100 * table.mean(), "std": 100 * table.std(), "1% CVaR": 100 * tail})
        stats["mean/std"], stats["mean/CVaR"] = stats["mean"] / stats["std"], stats["mean"] / stats["1% CVaR"]
        print(f"H = {horizon}, monthly %")
        print(stats.round(3).to_string())
        keep = {k: np.array(v) for k, v in books.items()}
    cash = riskfree().loc["2002":"2016"].to_numpy()
    for name in ("BL LstM tau=1", "BL AvgM tau=1", "CVaR", "StDev"):
        print(f"Sharpe, {name} minus LstM:", sharpe_gap(keep[name] - cash, keep["LstM"] - cash, 12, 6))


def elastic_net(factors: Array, returns: Array, l1: float, l2: float, sweeps: int = 500) -> tuple[Array, Array]:
    """Loadings and residuals of ``sum e^2 + l2 |b|_2^2 + l1 |b|_1`` with a free intercept, per asset."""
    f, r = factors - factors.mean(axis=0), returns - returns.mean(axis=0)
    gram, cross = f.T @ f, f.T @ r
    b = np.linalg.solve(gram + l2 * np.eye(len(gram)), cross)
    for _ in range(sweeps):
        old = b.copy()
        for j in range(len(gram)):
            partial = cross[j] - gram[j] @ b + gram[j, j] * b[j]
            b[j] = np.sign(partial) * np.maximum(np.abs(partial) - l1 / 2, 0) / (gram[j, j] + l2)
        if np.abs(b - old).max() < 1e-10:
            break
    return b.T, r - f @ b


def adaptive_run(ratio: float | None, *, fixed: bool = False) -> tuple[pd.Series, pd.Series, float]:
    """Algorithm 1; daily net-of-cash returns, turnover by date, and the mean window length.

    ``ratio`` is kappa / tau, which the paper does not state: the variance of the views
    relative to that of the prior. ``None`` replaces the posterior by the sample mean,
    the paper's "Dynamic MV w/o BL". ``fixed`` buys the first weights and holds them.
    """
    returns, factors, shares = daily()
    returns = returns.loc[factors.index[0] :].sub(factors["RF"], axis=0)
    factors = factors.drop(columns="RF").loc[returns.index]
    first = returns.index.searchsorted(pd.Timestamp("2013-01-01"))
    last = returns.index.searchsorted(pd.Timestamp("2023-01-01"))
    r, f = returns.to_numpy(), factors.to_numpy()
    limits = [constraint.MaxLeverage(1.0), constraint.PositionBounds(-0.10, 0.10)]
    t, m = first + 50, 50
    smooth, reference = None, None
    drifted = np.zeros(r.shape[1])
    gains, trades, windows = {}, {}, []
    while t < last:
        window = r[t - m : t]
        sample = np.cov(window.T)
        smooth = sample if smooth is None else 0.2 * smooth + 0.8 * sample
        if ratio is None:
            mean = window.mean(axis=0)
        else:
            penalty = 0.5 / 100**2
            loadings, residual = elastic_net(f[t - m : t], window, penalty, penalty)
            q = loadings @ f[max(0, t - 756) : t].mean(axis=0)
            month = returns.index[t] + pd.offsets.MonthEnd(0)
            prior = 10.0 * smooth @ shares.loc[month].fillna(0).to_numpy()
            mean = posterior(prior, smooth, np.eye(len(q)), q, ratio * residual.var(axis=0, ddof=1))
        # rho = 2.5 multiplies the whole variance; the scale keeps the solver's numbers near one.
        model = risk.SampleCovariance(1e4 * smooth)
        w = weights_of(optimize(model, objective.MeanVariance(1e4 * mean, 5.0), limits))
        if reference is None:
            reference = (window @ w).std(ddof=1)
        else:
            trades[returns.index[t]] = np.abs(w - drifted).sum()
        stop = last if fixed else min(t + m, last)
        held = r[t:stop]
        growth = np.vstack([np.ones(len(w)), np.cumprod(1 + held, axis=0)])
        value = 1 + (growth - 1) @ w
        gains.update(zip(returns.index[t:stop], value[1:] / value[:-1] - 1, strict=True))
        drifted = w * growth[-1] / value[-1]
        windows.append(m)
        if fixed:
            break
        realised = np.std([gains[d] for d in returns.index[t:stop]], ddof=1) if stop - t > 1 else reference
        t = stop
        if realised >= 1.1 * reference:
            m = max(7, math.ceil(0.8 * m))
        elif realised <= 0.9 * reference:
            m = max(7, math.ceil(1.25 * m))
        reference = realised
    return pd.Series(gains), pd.Series(trades, dtype=float), float(np.mean(windows))


def adaptive() -> None:
    """Table 1 of Li and Hsieh, with 49 industries in place of 100 stocks."""
    returns, factors, _ = daily()
    cash = factors["RF"]
    print("\n=== Li and Hsieh: adaptive Black-Litterman with five-factor views, 49 industries, 2013 to 2022")
    runs = {"dynamic MV without BL": adaptive_run(None), "static MV": adaptive_run(None, fixed=True)}
    for ratio in (0.01, 0.1, 1.0, 10.0, 100.0):
        runs[f"BL, kappa/tau = {ratio:g}"] = adaptive_run(ratio)
    index = runs["static MV"][0].index
    held = (1 + returns.sub(cash, axis=0).loc[index]).cumprod().mean(axis=1)  # bought once and held
    equal = held.div(held.shift(fill_value=1.0)) - 1
    runs["equal weights"] = (equal, pd.Series(dtype=float), math.nan)
    rows = {}
    for name, (gross, trades, window) in runs.items():
        for cost in (0.0, 0.001):
            net = gross.sub(cost * trades, fill_value=0.0)
            total = net + cash.loc[index]
            wealth = (1 + total).cumprod()
            rows[name, f"{cost:.1%}"] = {
                "return %": 100 * (wealth.iloc[-1] ** (252 / len(net)) - 1),
                "vol %": 100 * np.sqrt(252) * net.std(),
                "Sharpe": np.sqrt(252) * net.mean() / net.std(),
                "drawdown %": -100 * (wealth / wealth.cummax().clip(lower=1) - 1).min(),
                "rebalances": len(trades),
                "mean window": window,
            }
    print(pd.DataFrame(rows).T.round(2).to_string())
    base = runs["dynamic MV without BL"][0].to_numpy()
    for ratio in ("0.01", "1", "100"):
        print(
            f"Sharpe, BL {ratio} minus no BL:",
            sharpe_gap(runs[f"BL, kappa/tau = {ratio}"][0].to_numpy(), base, 252, 63, 2000),
        )
        print(
            f"Sharpe, BL {ratio} minus equal weights:",
            sharpe_gap(runs[f"BL, kappa/tau = {ratio}"][0].to_numpy(), equal.to_numpy(), 252, 63, 2000),
        )


if __name__ == "__main__":
    for study in sys.argv[1:] or ["static", "cvar", "adaptive"]:
        globals()[study]()
