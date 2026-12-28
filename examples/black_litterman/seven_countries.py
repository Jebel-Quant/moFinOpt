# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Black and Litterman (1991, 1992): the seven-country model, tables III to XVIII.

*Global Asset Allocation with Equities, Bonds, and Currencies* (Goldman Sachs, 1991)
and *Global Portfolio Optimization* (Financial Analysts Journal, 1992) print the
volatilities, correlations (two decimals) and market weights of 20 assets: equities and
bonds of seven countries, hedged into dollars, and six currencies. Everything below
follows from those tables. Because small rounding errors in the correlations move
optimal weights by many points, each table is also recomputed for random inputs that
round to the printed ones, and we count the printed entries inside that band.

The printed premiums of bonds and equities turn out to include the premium of their
currency, unlike the volatilities; ``hedged`` takes it out again.

uv run python examples/black_litterman/seven_countries.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from common import Array, at_risk, close, numbers, posterior, summarise, symmetric, unconstrained

from mofinopt import constraint

COUNTRIES = ("Germany", "France", "Japan", "UK", "US", "Canada", "Australia")
ASSETS = [(c, k) for c in COUNTRIES for k in ("equity", "bond", "currency") if (c, k) != ("US", "currency")]
KIND = np.array([k for _, k in ASSETS])
CURRENCY = np.array([ASSETS.index((c, "currency")) if c != "US" else -1 for c, _ in ASSETS])
FOREIGN = (KIND != "currency") & (CURRENCY >= 0)
US_BOND, US_EQUITY = ASSETS.index(("US", "bond")), ASSETS.index(("US", "equity"))
RISK = 0.107
CORRELATIONS = """.28
.02 .36
.52 .17 .03
.23 .46 .15 .36
.03 .33 .92 .08 .15
.37 .15 .05 .42 .23 .04
.10 .48 .27 .11 .31 .21 .35
.01 .21 .62 .10 .19 .62 .18 .45
.42 .20 -.01 .50 .21 .04 .37 .09 .04
.14 .36 .09 .20 .31 .09 .20 .33 .19 .47
.02 .22 .66 .05 .05 .66 .06 .24 .54 .06 .27
.43 .23 .03 .52 .21 .06 .41 .12 -.02 .58 .23 -.02
.17 .50 .26 .10 .33 .22 .11 .28 .18 .12 .28 .18 .32
.33 .16 .05 .48 .04 .09 .33 .02 .04 .56 .27 .11 .74 .18
.13 .49 .24 .10 .35 .21 .14 .33 .22 .18 .40 .25 .31 .82 .23
.05 .14 .11 .10 .04 .10 .12 .05 .06 .14 .13 .09 .24 .15 .32 .24
.34 .07 -.00 .39 .07 .05 .25 -.02 .12 .50 .20 .15 .48 -.05 .61 .02 .18
.24 .19 .09 .04 .16 .08 .12 .16 .09 .17 .17 .09 .24 .20 .21 .18 .13 .37
-.01 .05 .25 .07 -.03 .29 .05 .10 .27 .06 .05 .27 .07 -.00 .19 .04 .28 .27 .20"""


def table(currency: str, bond: str, equity: str) -> Array:
    """A printed table (six currencies, seven bonds, seven equities) in asset order."""
    fx = numbers(currency)
    rows = {"currency": np.insert(fx, 4, np.nan), "bond": numbers(bond), "equity": numbers(equity)}
    return np.array([rows[kind][COUNTRIES.index(country)] for country, kind in ASSETS])


def hedged(premiums: Array) -> Array:
    """Take the currency premium out of foreign bonds and equities."""
    return premiums - np.where(FOREIGN, premiums[CURRENCY], 0.0)


def with_currency(premiums: Array) -> Array:
    """Add the currency premium to foreign bonds and equities."""
    return premiums + np.where(FOREIGN, premiums[CURRENCY], 0.0)


VOLS = table("12.1 11.7 12.3 11.9 4.7 10.3", "4.5 4.5 6.5 9.9 6.8 7.8 5.5", "18.3 22.2 17.8 24.7 16.1 18.3 21.9")
HISTORY = table("-1.4 .2 1.3 .8 .7 .2", ".9 -.1 2.1 1.2 -.3 -1.5 -.8", "4.7 4.8 7.3 8.6 5.2 .9 4.5")
PREMIUMS = table(
    "1.01 1.10 1.40 .91 .60 .63", "2.29 2.23 2.88 3.28 1.87 2.54 1.74", "6.27 8.48 8.72 10.27 7.32 7.28 6.45"
)
MARKET = table("1.1 .9 5.9 2.0 .6 .3", "2.9 1.9 6.0 1.8 16.3 1.4 .3", "2.6 2.4 23.7 8.3 29.7 1.6 1.1")
DOMESTIC = table("1.5 1.5 7.0 3.0 2.0 0", ".5 .5 2 1 30 1 0", "1 1 5 2 55 1 0")
CURRENT = table("4.4 3.4 2.0 2.2 2.0 5.5", "1.0 .5 4.7 2.5 13.0 .3 3.5", "3.4 2.9 22.3 10.2 32.0 1.7 2.0")
CORR = symmetric(CORRELATIONS)
SIGMA = np.outer(VOLS, VOLS) * CORR / 1e4
Inputs = tuple[Array, Array]


def scaled(mean: Array, sigma: Array) -> Array:
    """The unconstrained optimum at 10.7% risk, in percent."""
    weights = np.linalg.solve(sigma, mean)
    return 100 * RISK * weights / np.sqrt(weights @ sigma @ weights)


def equilibrium(sigma: Array, market: Array) -> Array:
    """Hedged equilibrium premiums (%), scaled to the 5.7% the paper states for the market."""
    exposure = sigma @ market
    return 5.7 * 100 * exposure / (market @ exposure)


def report(
    name: str, compute: Callable[[Array, Array], Array], printed: Array, *extra: float, draws: int = 2000
) -> None:
    """Compare a table with print, and with the spread caused by rounded inputs.

    ``extra`` is the half unit of any further printed input, added as noise by the
    caller's ``compute`` through the generator it closes over.
    """
    rng = np.random.default_rng(1)
    centre = compute(SIGMA, MARKET)
    sample = []
    while len(sample) < draws:
        noise = np.triu(rng.uniform(-0.005, 0.005, CORR.shape), 1)
        corr = CORR + noise + noise.T
        if np.linalg.eigvalsh(corr)[0] <= 0:
            continue
        vols = (VOLS + rng.uniform(-0.05, 0.05, len(VOLS))) / 100
        market = MARKET + rng.uniform(-0.05, 0.05, len(MARKET))
        jitter = [rng.uniform(-h, h, len(ASSETS)) for h in extra]
        sample.append(compute(np.outer(vols, vols) * corr, market, *jitter))
    low, high = np.quantile(sample, [0.005, 0.995], axis=0)
    inside = int(((printed >= low - 0.05) & (printed <= high + 0.05)).sum())
    fit = np.corrcoef(centre, printed)[0, 1]
    gap = np.abs(centre - printed)
    print(
        f"{name:52s} corr {fit:6.3f}  mean gap {gap.mean():5.2f}  max gap {gap.max():5.1f} "
        f"({' '.join(ASSETS[int(gap.argmax())])})  in band {inside:2d}/20"
    )


def three_assets() -> None:
    """The factor example of section IV."""
    tight = np.array([[9.1, 3, 6], [3, 1.1, 2], [6, 2, 4.1]])
    loose = np.array([[19.0, 3, 6], [3, 11, 2], [6, 2, 14]])
    view = np.array([1.0, -1, 0])
    for name, sigma, omega, printed in (
        ("common factor", tight, 0.0, [3.9, 1.9, 2.9]),
        ("independent shocks", loose, 0.0, [2.3, 0.3, 1.3]),
        ("less confidence", tight, 1.0, [3.3, 1.7, 2.5]),
    ):
        close(f"three assets, {name}", posterior(np.ones(3), sigma, view, 2.0, omega), printed, 0.055)


def conditional(prior: Array, sigma: Array, views: Array, q: Array) -> Array:
    """The posterior mean when the views are certain."""
    joint = sigma @ views.T
    return prior + joint @ np.linalg.solve(views @ joint, q - views @ prior)


ECONOMISTS = numbers("-7.48 -4.61 -8.85 -6.16 .77 -8.14 -3.31 -5.31 1.78 1.66 -3.03 -3.48 5.68")


def economists_views(*, include_currency: bool) -> Array:
    """The pick matrix of table XI: six currencies, then seven bonds."""
    rows = [ASSETS.index((c, "currency")) for c in COUNTRIES if c != "US"]
    rows += [ASSETS.index((c, "bond")) for c in COUNTRIES]
    views = np.eye(len(ASSETS))[rows]
    if include_currency:
        for view, asset in zip(views, rows, strict=True):
            if FOREIGN[asset]:
                view[CURRENCY[asset]] = 1.0
    return views


def tables() -> None:
    """Tables III to XII, unconstrained, against print and against the rounding band."""
    history = table(
        "-78.7 46.5 15.5 28.6 65.0 -5.2", "30.4 -40.7 40.4 -1.4 54.5 -95.7 -52.5", "4.4 -4.4 15.5 13.3 44.0 -44.2 9.0"
    )
    report("III  historical means", lambda s, _m, e=0.0: scaled(HISTORY + e, s), history, 0.05)
    equal = np.select([KIND == "currency", KIND == "bond"], [0.2, 0.4], 5.1)
    printed = table(
        "14.5 -12.6 -.9 4.4 -18.7 -2.1", "-11.6 4.2 -1.8 -10.8 13.9 -18.9 -32.7", "21.4 -4.8 23.0 -4.6 32.2 9.6 10.5"
    )
    report("IV   equal means, as hedged returns", lambda s, _m, e=0.0: scaled(equal + e, s), printed, 0.05)
    report("IV   equal means, currency included", lambda s, _m, e=0.0: scaled(hedged(equal + e), s), printed, 0.05)
    printed = table(
        "5.6 11.3 -28.6 -20.3 -50.9 -4.9", "-23.9 12.6 54.0 20.8 23.1 37.8 15.6", "9.9 8.5 12.4 -.3 -14.1 13.2 20.1"
    )
    report(
        "V    equal risk-adjusted means",
        lambda s, _m: scaled(np.where(KIND == "currency", 0, np.sqrt(np.diag(s))), s),
        printed,
    )
    report("VI   premiums, as hedged returns", equilibrium, PREMIUMS)
    report("VI   premiums, currency included", lambda s, m: with_currency(equilibrium(s, m)), PREMIUMS)
    report("VII  market from premiums, as hedged returns", lambda s, _m, e=0.0: scaled(PREMIUMS + e, s), MARKET, 0.005)
    report(
        "VII  market from premiums, currency included",
        lambda s, _m, e=0.0: scaled(hedged(PREMIUMS + e), s),
        MARKET,
        0.005,
    )

    moderate = np.zeros(len(ASSETS))
    moderate[[US_BOND, US_EQUITY]] = 0.8, -2.5
    printed = table(
        "-1.3 8.3 -3.3 -6.4 8.5 -1.9", "-13.6 6.4 15.0 -3.3 112.9 -42.4 .7", "3.7 6.3 27.2 14.5 -30.6 24.8 6.0"
    )
    report("VIII moderate view, premiums of table VI", lambda s, _m: scaled(hedged(PREMIUMS) + moderate, s), printed)
    report("VIII moderate view, our equilibrium", lambda s, m: scaled(equilibrium(s, m) + moderate, s), printed)

    spread = np.zeros((1, len(ASSETS)))
    spread[0, [US_EQUITY, US_BOND]] = 1, -1
    two = np.array([2.0])
    printed = table(
        "1.32 1.28 1.73 1.22 .44 .47", "2.69 2.39 3.29 3.40 2.39 2.70 1.35", "5.28 6.42 7.71 7.83 4.39 4.58 3.86"
    )
    report(
        "IX   returns given the view, premiums of table VI",
        lambda s, _m: with_currency(conditional(hedged(PREMIUMS), s, spread, two)),
        printed,
    )
    printed = table("1.4 1.1 7.4 2.5 .8 .3", "3.6 2.4 7.5 2.3 67.0 1.7 .3", "3.3 2.9 29.5 10.3 3.3 2.0 1.4")
    report(
        "X    portfolio given the view", lambda s, m: scaled(conditional(equilibrium(s, m), s, spread, two), s), printed
    )

    printed = table(
        "16.3 68.8 -35.2 -12.7 29.7 -51.4", "34.5 -65.4 79.2 16.9 3.3 -22.7 108.3", "-2.2 .6 6.6 .7 3.6 5.2 .5"
    )
    for name, include in (("as hedged returns", False), ("currency included", True)):
        views = economists_views(include_currency=include)
        report(
            f"XII  economists' views, {name}",
            lambda s, m, v=views: scaled(conditional(equilibrium(s, m), s, v, ECONOMISTS), s),
            printed,
        )
    less_confidence()


def less_confidence() -> None:
    """Table XIII: the confidence is not printed, so one number is fitted."""
    printed = table(
        "-12.9 -3.5 -10.0 -6.9 -.4 -17.9", "-3.9 -21.0 19.6 2.6 7.3 -13.6 42.4", ".8 2.2 24.7 7.1 26.6 4.2 1.2"
    )
    views = economists_views(include_currency=True)
    prior = equilibrium(SIGMA, MARKET)
    fits = {}
    for doubt in np.geomspace(0.05, 50, 121):
        omega = doubt * np.einsum("ij,jk,ik->i", views, SIGMA, views)
        fits[doubt] = scaled(posterior(prior, SIGMA, views, ECONOMISTS, omega), SIGMA)
    doubt = min(fits, key=lambda d: np.abs(fits[d] - printed).sum())
    gap = np.abs(fits[doubt] - printed)
    fit = np.corrcoef(fits[doubt], printed)[0, 1]
    print(
        f"XIII fitted Omega = {doubt:.2f} diag(P tau Sigma P'): corr {fit:.3f}, "
        f"mean gap {gap.mean():.2f}, max gap {gap.max():.1f}"
    )


def constrained() -> None:
    """The no-short-sales halves of tables III, IV, V and VIII, solved with moFinOpt."""
    equal = np.select([KIND == "currency", KIND == "bond"], [0.2, 0.4], 5.1)
    moderate = hedged(PREMIUMS)
    moderate[[US_BOND, US_EQUITY]] += 0.8, -2.5
    cases = {
        "III": (HISTORY, table("-160 115.2 18.0 23.7 77.8 -13.8", "7.6 0 88.8 0 0 0 0", "0 0 0 0 0 0 0")),
        "IV": (hedged(equal), table("14.3 -11.2 -4.5 .2 -25.9 -2.0", "0 0 0 0 0 0 0", "17.5 0 22.1 0 27.0 8.2 7.3")),
        "V": (
            np.where(KIND == "currency", 0, VOLS),
            table("21.7 -8.9 -14.0 -12.2 -47.9 -6.7", "0 0 0 7.8 0 19.3 0", "11.1 9.4 19.2 6.0 0 7.6 19.5"),
        ),
        "VIII": (moderate, table("2.3 4.3 5.0 -3.0 9.2 -.6", "0 0 0 0 35.7 0 0", "2.6 5.3 28.3 13.6 0 13.1 1.5")),
    }
    floor = np.where(KIND == "currency", -10.0, 0.0)
    for name, (mean, printed) in cases.items():
        weights = 100 * at_risk(mean / 100, SIGMA, RISK, constraint.PositionBounds(lower=floor))
        gap = np.abs(weights - printed)
        assets = KIND != "currency"
        same = int(((weights > 0.05) == (printed > 0))[assets].sum())
        fit = np.corrcoef(weights, printed)[0, 1]
        print(
            f"{name:4s} no short sales: corr {fit:.3f}, mean gap {gap.mean():.2f}, max gap {gap.max():.1f}, "
            f"same assets held {same}/14"
        )


def statistics() -> None:
    """The risk figures in the text, and tables XVII and XVIII."""
    market, domestic, current = MARKET / 100, DOMESTIC / 100, CURRENT / 100
    prior = hedged(PREMIUMS)
    volatility = np.sqrt(market @ SIGMA @ market)
    close("market volatility 10.7%", 100 * volatility, 10.7, 0.1)
    close("market premium 5.7%, currency included in table VI", market @ prior, 5.7, 0.15)
    close("table XV, volatility 0.4 points higher", 100 * (np.sqrt(domestic @ SIGMA @ domestic) - volatility), 0.4, 0.1)
    close("table XV, premium 0.3 points lower", (domestic - market) @ prior, -0.3, 0.1)
    own = unconstrained(equilibrium(SIGMA, MARKET) / 100, SIGMA, 5.7 / 100 / volatility**2)
    close("table VII, our equilibrium returns the market (%)", 100 * own, MARKET, 0.005)

    for name, benchmark, printed in (
        (
            "market",
            market,
            table(
                "1.55 1.82 -.27 1.22 .63 2.45",
                ".30 -.30 -.58 1.03 -.13 -.01 1.22",
                "2.82 3.97 -.30 6.73 4.15 5.01 5.88",
            ),
        ),
        (
            "domestic",
            domestic,
            table(".05 .20 .50 .54 .01 .90", "-.01 .21 .72 .85 -1.45 -1.01 .18", "2.24 2.83 5.24 4.83 -1.49 .28 2.38"),
        ),
    ):
        views = 100 * SIGMA @ (current - benchmark)
        scale = views @ printed / (views @ views)
        fit = np.corrcoef(views, printed)[0, 1]
        print(f"XVII implied views against the {name} benchmark: corr {fit:.3f}, fitted risk aversion {scale:.1f}")

    alone = 100 * RISK * PREMIUMS[US_BOND] / VOLS[US_BOND]
    close("table XVIII, US bonds alone, from their premium in table VI", alone, 2.14, 0.05, differs=True)
    premiums = equilibrium(SIGMA, MARKET)
    print("XVIII premium (%) at 10.7% risk, ours (printed): domestic / global unhedged / global hedged")
    prints = {"bond": (2.14, 2.63, 3.20), "equity": (4.72, 5.48, 5.56), "both": (4.76, 5.50, 5.61)}
    for kind, printed in prints.items():
        chosen = [a for a in range(len(ASSETS)) if KIND[a] == kind or (kind == "both" and KIND[a] != "currency")]
        unit = np.eye(len(ASSETS))
        home = unit[[a for a in chosen if ASSETS[a][0] == "US"]]
        open_ = np.array([unit[a] + (unit[CURRENCY[a]] if FOREIGN[a] else 0) for a in chosen])
        cover = np.vstack([unit[chosen], unit[KIND == "currency"]])
        got = []
        for basis in (home, open_, cover):
            mean = basis @ premiums
            got.append(RISK * np.sqrt(mean @ np.linalg.solve(basis @ SIGMA @ basis.T, mean)))
        print(f"  {kind:7s}" + " / ".join(f"{g:.2f} ({p:.2f})" for g, p in zip(got, printed, strict=True)))


if __name__ == "__main__":
    three_assets()
    statistics()
    print()
    tables()
    print()
    constrained()
    print()
    summarise()
