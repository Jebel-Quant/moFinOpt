# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Worked examples of six Black-Litterman papers, recomputed from their printed inputs.

- He and Litterman (1999), *The Intuition Behind Black-Litterman Model Portfolios*
- Idzorek (2005), *A Step-by-Step Guide to the Black-Litterman Model*
- Meucci (2010), *The Black-Litterman Approach: Original Model and Extensions*
- Chen, Da and Schaumburg, *Implementing Black-Litterman using an Equivalent Formula*
- Park (2023), *Black-Litterman Asset Allocation under Hidden Truncation Distribution*
- Florencio (2026), *Grounding Investor Views: Neural Predicates in the Black-Litterman Model*

uv run python examples/black_litterman/worked_examples.py
"""

from __future__ import annotations

import numpy as np
from common import Array, at_risk, close, numbers, posterior, summarise, symmetric, unconstrained, view_variances

from mofinopt import constraint, estimate, objective, optimize, risk


def he_litterman() -> None:
    """Table 1 and the printed or readable values of charts 1A to 7."""
    print("\n--- He and Litterman (1999)")
    # Australia, Canada, France, Germany, Japan, UK, USA
    vols = numbers("16.0 20.3 24.8 27.1 21.0 20.0 18.7") / 100
    market = numbers("1.6 2.2 5.2 5.5 11.6 12.4 61.5") / 100
    corr = symmetric("""0.488
        0.478 0.664
        0.515 0.655 0.861
        0.439 0.310 0.355 0.354
        0.512 0.608 0.783 0.777 0.405
        0.491 0.779 0.668 0.653 0.306 0.652""")
    sigma = np.outer(vols, vols) * corr
    prior = estimate.implied_returns(sigma, market, 2.5).vector
    close("table 1, equilibrium returns (%)", 100 * prior, numbers("3.9 6.9 8.4 9.0 4.3 6.8 7.6"), 0.05)

    equal = np.full(7, 0.07)
    shifted = equal + np.array([0, 0, -0.025, 0.025, 0, -0.025, 0])
    first, second = unconstrained(equal, sigma, 2.5), unconstrained(shifted, sigma, 2.5)
    close("chart 1A, Australia and Germany (%)", 100 * first[[0, 3]], [71.4, -33.5], 0.05)
    close("chart 1A, France after the shift (%)", 100 * second[2], -94.8, 0.05)

    germany = np.zeros(7)
    germany[[2, 3, 5]] = -market[2] / (market[2] + market[5]), 1.0, -market[5] / (market[2] + market[5])
    canada = np.array([0, 1.0, 0, 0, 0, 0, -1.0])
    # Chart 1B shifts Germany to 5% above the capitalisation-weighted rest of Europe.
    gap, europe = 0.05 - germany @ prior, market[[2, 3, 5]].sum()
    moved = prior + gap * np.array([0, 0, -market[3], europe - market[3], 0, -market[3], 0]) / europe
    close(
        "chart 1B, shifts of France, Germany, UK (%)",
        100 * (moved - prior)[[2, 3, 5]],
        [-0.6, 1.7, -0.4],
        0.05,
        differs=True,
    )
    printed = prior + np.array([0, 0, -0.006, 0.017, 0, -0.004, 0])
    print("     weights at the shifts printed in 1B:", np.round(100 * unconstrained(printed, sigma, 2.5), 1))
    print("     weights at the shifts described in the text:", np.round(100 * unconstrained(moved, sigma, 2.5), 1))

    def blend(views: Array, q: list[float], doubt: list[float]) -> tuple[Array, Array, Array]:
        """Posterior mean, optimal weights and the weights of the view portfolios."""
        mean = posterior(prior, sigma, views, q, view_variances(sigma, views) * doubt)
        weights = unconstrained(mean, sigma, 2.5)
        loadings, residual, *_ = np.linalg.lstsq(np.atleast_2d(views).T, weights - market, rcond=None)
        close("  deviations are combinations of the views", np.sqrt(residual.sum()), 0.0, 1e-5)
        return mean, weights, loadings

    mean, weights, _ = blend(germany, [0.05], [1])
    bars = numbers("4.3 7.6 9.3 11.0 4.5 7.0 8.0")
    close("chart 2A, posterior returns read off the bars (%)", 100 * mean, bars, 0.15)
    close("chart 2B, weights read off the bars (%)", 100 * weights, numbers("1.6 2.2 -4 36 12 -9 61.5"), 1.5)
    both = np.vstack([germany, canada])
    mean, _, base = blend(both, [0.05, 0.03], [1, 1])
    close("chart 4, view weights, example 3", base, [0.28, 0.41], 0.015)
    close("chart 4, more bullish on Canada", blend(both, [0.05, 0.04], [1, 1])[2], [0.28, 0.53], 0.015)
    close("chart 4, less confident on Germany", blend(both, [0.05, 0.04], [2, 1])[2], [0.18, 0.53], 0.015)

    beta = sigma @ market / (market @ sigma @ market)
    budget = constraint.FullyInvested()
    for chart, limits, bars in (
        ("5", [], "2 46 -3 36 12 -8 22"),
        ("6", [budget], "-5 47 -4 40 11 -11 20"),
        ("7", [budget, constraint.BetaBounds(beta, lower=1.0, upper=1.0)], "8 66 -9 45 13 -17 -7"),
    ):
        weights = 100 * at_risk(mean, sigma, 0.20, *limits)
        close(f"chart {chart}, constrained weights read off the bars (%)", weights, numbers(bars), 2.0)


def idzorek() -> None:
    """Tables 1, 2, 4, 6, 7 and 8, and the method for stated confidence levels."""
    print("\n--- Idzorek (2005)")
    sigma = np.array(
        [
            numbers(row)
            for row in """0.001005 0.001328 -0.000579 -0.000675 0.000121 0.000128 -0.000445 -0.000437
            0.001328 0.007277 -0.001307 -0.000610 -0.002237 -0.000989 0.001442 -0.001535
            -0.000579 -0.001307 0.059852 0.027588 0.063497 0.023036 0.032967 0.048039
            -0.000675 -0.000610 0.027588 0.029609 0.026572 0.021465 0.020697 0.029854
            0.000121 -0.002237 0.063497 0.026572 0.102488 0.042744 0.039943 0.065994
            0.000128 -0.000989 0.023036 0.021465 0.042744 0.032056 0.019881 0.032235
            -0.000445 0.001442 0.032967 0.020697 0.039943 0.019881 0.028355 0.035064
            -0.000437 -0.001535 0.048039 0.029854 0.065994 0.032235 0.035064 0.079958""".splitlines()
        ]
    )
    market = numbers("19.34 26.13 12.09 12.09 1.34 1.34 24.18 3.49") / 100
    variance = market @ sigma @ market
    aversion = 0.03 / variance
    close("risk aversion", aversion, 3.07, 0.005)
    prior = estimate.implied_returns(sigma, market, aversion).vector
    close("table 1, implied returns (%)", 100 * prior, numbers("0.08 0.67 6.41 4.08 7.43 3.70 4.80 6.60"), 0.0055)
    history = numbers("3.15 1.75 -6.39 -2.86 -6.75 -0.54 -6.75 -5.26") / 100
    close(
        "table 2, weights from historical returns (%; inputs have two decimals)",
        100 * unconstrained(history, sigma, aversion),
        numbers("1144.32 -104.59 54.99 -5.29 -60.52 81.47 -104.36 14.59"),
        2.5,
    )
    capm = numbers("0.02 0.18 5.57 3.39 6.59 3.16 3.92 5.60") / 100
    close(
        "table 2, weights from CAPM returns (%; inputs have two decimals)",
        100 * unconstrained(capm, sigma, aversion),
        numbers("21.33 5.19 10.80 10.82 3.73 -0.49 17.10 2.14"),
        0.5,
    )

    views = np.array([[0, 0, 0, 0, 0, 0, 1, 0], [-1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0.9, -0.9, 0.1, -0.1, 0, 0]])
    q = np.array([0.0525, 0.0025, 0.02])
    spread = view_variances(sigma, views)
    close("table 4, variances of the views (%)", 100 * spread, [2.836, 0.563, 3.462], 0.00055)
    mean = posterior(prior, sigma, views, q, spread)
    weights = unconstrained(mean, sigma, aversion)
    close("table 6, posterior returns (%)", 100 * mean, numbers("0.07 0.50 6.50 4.32 7.59 3.94 4.93 6.84"), 0.0055)
    printed = numbers("29.88 15.59 9.35 14.82 1.04 1.65 27.81 3.49")
    close("table 6, new weights (%)", 100 * weights, printed, 0.0105)
    certain = unconstrained(posterior(prior, sigma, views, q, 0.0), sigma, aversion)
    printed = numbers("43.82 1.65 3.81 20.37 0.42 2.26 35.21 3.49")
    close("table 7, weights at full confidence (%)", 100 * certain, printed, 0.0125)
    implied = (weights - market)[[0, 2, 6]] / (certain - market)[[0, 2, 6]]
    close("table 7, implied confidence (%)", 100 * implied, [43.06, 33.02, 32.94], 0.015)

    active, beta = weights - market, weights @ sigma @ market / variance
    volatility, tracking = np.sqrt(weights @ sigma @ weights), np.sqrt(active @ sigma @ active)
    excess = weights @ mean
    close(
        "table 8, return, volatility, residual and active return, active and residual risk (%)",
        100
        * np.array(
            [
                excess,
                volatility,
                excess - 0.03 * beta,
                excess - 0.03,
                tracking,
                np.sqrt(tracking**2 - (beta - 1) ** 2 * variance),
            ]
        ),
        [3.101, 10.058, 0.063, 0.101, 0.913, 0.904],
        0.0015,
    )
    close("table 8, beta and Sharpe ratio", [beta, excess / volatility], [1.01256, 0.3083], 0.0001)
    close(
        "table 8, information ratio as active return / active risk",
        (excess - 0.03) / tracking,
        0.0699,
        2e-4,
        differs=True,
    )
    residual = (excess - 0.03 * beta) / np.sqrt(tracking**2 - (beta - 1) ** 2 * variance)
    close("table 8, information ratio as residual return / residual risk", residual, 0.0699, 2e-4)

    # Section 3.2 fits each omega numerically; it has the closed form (1 - c) / c * p Sigma p'.
    confidence = np.array([0.25, 0.50, 0.65])
    omega = spread * (1 - confidence) / confidence
    for k in range(3):
        alone = unconstrained(posterior(prior, sigma, views[k], q[k], 0.0), sigma, aversion)
        fitted = unconstrained(posterior(prior, sigma, views[k], q[k], omega[[k]]), sigma, aversion)
        close(
            f"section 3.2, view {k + 1}: tilt is the stated share",
            fitted,
            market + confidence[k] * (alone - market),
            1e-5,
        )
    stated = unconstrained(posterior(prior, sigma, views, q, omega), sigma, aversion)
    print("     weights at the stated confidences (%), not printed in the paper:", np.round(100 * stated, 2))


def meucci() -> None:
    """The six-index example of section 2, and the direction of the tilts in figure 1."""
    print("\n--- Meucci (2010)")
    # Italy, Spain, Switzerland, Canada, US, Germany
    corr = symmetric("""0.54
        0.62 0.69
        0.25 0.29 0.15
        0.41 0.36 0.46 0.47
        0.59 0.83 0.65 0.39 0.38""")
    vols = numbers("21 24 24 25 29 31") / 100
    sigma, market = np.outer(vols, vols) * corr, numbers("4 4 5 8 71 8") / 100
    prior = estimate.implied_returns(sigma, market, 2.4).vector
    print("     prior returns (%):", np.round(100 * prior, 1))
    rest = [0, 1, 3, 4, 5]
    close("prior returns without Switzerland (%), printed as integers", 100 * prior[rest], [6, 7, 8, 17, 10], 0.5)
    close("prior return of Switzerland (%)", 100 * prior[2], 9, 0.5, differs=True)
    views, q = np.array([[0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, -1.0]]), np.array([0.12, -0.10])
    mean = estimate.black_litterman(prior, 0.4 * sigma, views, q, views @ sigma @ views.T).vector
    covariance = 1.4 * sigma - 0.4**2 * sigma @ views.T @ np.linalg.solve(1.4 * views @ sigma @ views.T, views @ sigma)
    long_only = [constraint.FullyInvested(), constraint.LongOnly()]

    def frontier(expected: Array, risks: Array) -> Array:
        """Long-only optima for a range of risk aversions, one row each."""
        model = risk.SampleCovariance(risks)
        solves = [
            optimize(model, objective.MeanVariance(expected, a), long_only) for a in (1.5, 2.0, 2.4, 3.0, 5.0, 10.0)
        ]
        return np.array([list(result.weights.values()) for result in solves])

    tilts = frontier(mean, covariance) - frontier(prior, sigma)
    print("     posterior returns (%):", np.round(100 * mean, 1))
    print("     change in weights (%), risk aversion 1.5 to 10:", *np.round(100 * tilts), sep="\n       ")
    close("figure 1, US down at every risk aversion", tilts[:, 4].max() < 0, 1, 0)
    close("figure 1, Germany up at every risk aversion", tilts[:, 5].min() > 0, 1, 0, differs=True)
    close("figure 1, Spain up at the low-risk end", tilts[-1, 1] > 0, 1, 0)


def _complement(matrix: Array) -> Array:
    """A basis of the null space of ``matrix``, as rows."""
    return np.linalg.svd(matrix)[2][len(matrix) :]


def chen_da_schaumburg() -> None:
    """Both tables of the four-stock example, the second with views correlated with the market."""
    print("\n--- Chen, Da and Schaumburg")
    sigma = np.array([[4, 2, 0.5, 0.5], [2, 4, 1, 1], [0.5, 1, 1, 0.25], [0.5, 1, 0.25, 1]])
    prior, market = np.array([15, 18, 7.5, 6]), np.array([0.2, 0.2, 0.4, 0.2])
    views, q = np.array([[1, -1, 0, 0], [1, 0, -1, 0.0]]), np.array([2, 12.5])
    close("implied market portfolio", unconstrained(prior, sigma, 10.0), market, 1e-5)
    table = {
        0: ("19.2 17.2 6.7 5.8", "0.35 0.125 0.325 0.2"),
        1: ("18.7 17.3 6.8 5.8", "0.33 0.135 0.335 0.2"),
        10: ("16.0 17.8 7.3 6.0", "0.24 0.18 0.38 0.2"),
        100: ("15.1 18.0 7.5 6.0", "0.21 0.195 0.395 0.2"),
    }
    for omega, (returns, weights) in table.items():
        for used in (omega, 2 * omega) if omega >= 10 else (omega,):
            mean = posterior(prior, sigma, views, q, float(used))
            label = f"first table, row Omega = {omega}" + (f", computed with {used}" if omega >= 10 else "")
            literal = omega >= 10 and used == omega
            close(f"{label}, returns", mean, numbers(returns), 0.055, differs=literal)
            close(
                f"{label}, weights",
                unconstrained(mean, sigma, 10.0),
                numbers(weights),
                0.0055,
                differs=literal and omega == 10,
            )

    away = _complement(views @ sigma)
    span = np.vstack([market, away])
    system = np.vstack([span, _complement(span @ sigma)])
    second = {
        -1.0: ("24.2 9.5 5.3 3.9", 0.45, 97),
        -0.5: ("19.0 16.1 6.7 5.5", 0.17, 71),
        -0.2: ("18.7 17.0 6.8 5.7", 0.14, 58),
        0.0: ("18.7 17.3 6.8 5.8", 0.13, 50),
        0.2: ("18.8 17.6 6.8 5.9", 0.13, 43),
        0.5: ("19.1 18.0 6.8 6.0", 0.14, 33),
        1.0: ("20.7 18.8 6.6 6.2", 0.18, 18),
    }
    for rho, (returns, size, share) in second.items():
        cross = np.zeros((4, 2))
        cross[0] = rho * np.sqrt(market @ sigma @ market)
        gamma = np.linalg.solve(system, cross)
        joint = sigma @ views.T + gamma
        noise = views @ joint + gamma.T @ views.T + np.eye(2)
        mean = prior + joint @ np.linalg.solve(noise, q - views @ prior)
        active = unconstrained(mean, sigma, 10.0) - market
        short = -active.clip(max=0)
        close(f"second table, rho = {rho}, returns", mean, numbers(returns), 0.055, differs=rho == 0.5)
        close(
            f"second table, rho = {rho}, size and stock 2's share",
            [short.sum(), short[1] / short.sum()],
            [size, share / 100],
            0.0055,
        )


def park() -> None:
    """Tables 1 and 3: 13 stocks, with the covariance printed to one significant digit."""
    print("\n--- Park (2023)")
    rows = """.004
        .004 .004
        .003 .003 .003
        .002 .001 .001 .001
        .003 .003 .002 .002 .002
        .001 .001 .001 .001 .001 .001
        .001 .001 .001 .001 .001 .001 .001
        .002 .006 .003 .003 .0004 .002 -.0004 .0001
        .002 .001 .002 .002 .002 .002 .002 .001 .001
        .006 .005 .004 .004 .002 .004 .002 .001 .005 .003
        .002 .003 .003 .002 .0005 .002 .001 .001 .003 .002 .003
        .001 .001 .001 .001 .0003 .001 .001 .001 -.00004 .001 .001 .0005"""
    sigma = symmetric(rows)
    np.fill_diagonal(sigma, numbers(".009 .010 .006 .004 .005 .005 .003 .002 .023 .005 .018 .006 .002"))
    market = numbers(".2787 .1115 .1466 .2088 .0536 .0143 .0188 .0307 .0149 .0173 .0446 .0130 .0474")
    prior = numbers(".0114 .0100 .0087 .0072 .0038 .0064 .0025 .0027 .0074 .0042 .0125 .0053 .0018")
    mean = numbers(".0134 .0117 .0167 .0022 .0019 .0042 .0043 -.0002 .0049 -.0052 .0116 .0039 .0002")
    views = np.zeros((4, 13))
    views[[0, 1, 1, 2, 2, 3], [0, 2, 3, 6, 9, 7]] = 1, 1, -1, 1, -1, 1
    rng = np.random.default_rng(0)

    def draws(function: object, count: int = 4000) -> tuple[Array, Array]:
        """The 0.5% and 99.5% quantiles of ``function`` over the rounding of Sigma."""
        values = []
        while len(values) < count:
            unit = np.where((np.abs(sigma) >= 0.001) & (np.abs(sigma) > 0.0005), 5e-4, 5e-5)
            noise = np.triu(rng.uniform(-1, 1, sigma.shape))
            trial = sigma + unit * (noise + np.triu(noise, 1).T)
            if np.linalg.eigvalsh(trial)[0] > 0:
                values.append(function(trial))
        low, high = np.quantile(values, [0.005, 0.995], axis=0)
        return low, high

    low, high = draws(lambda s: 2.5 * s @ market)
    inside = (prior >= low - 5e-5) & (prior <= high + 5e-5)
    close("table 1, implied returns inside the rounding band", inside, np.ones(13), 0)
    for sign in (-1, 1):
        q = np.array([0.015, 0.025, 0.02, sign * 0.005])
        low, high = draws(lambda s, q=q: posterior(prior, 0.025 * s, views, q, 1e-4))
        inside = int(((mean >= low - 5e-5) & (mean <= high + 5e-5)).sum())
        print(
            f"     table 1, posterior with a Coca-Cola view of {sign * 0.5}%: {inside} of 13 inside the rounding band"
        )
    centre = posterior(prior, 0.025 * sigma, views, [0.015, 0.025, 0.02, -0.005], 1e-4)
    print("     posterior (%), ours  ", np.round(100 * centre, 2))
    print("     posterior (%), printed", 100 * mean)
    targets = {0.0042: ".039 -.014 .094 -.034 .117 .043 .281 .190 .048 -.103 -.030 .069 .299"}
    targets[0.0125] = ".143 .016 .374 -.237 .110 .039 .499 .046 .044 -.342 -.014 .061 .260"
    for target, printed in targets.items():
        weights = numbers(printed)
        close(f"table 3, target {target:.2%}: printed weights earn it (%)", 100 * weights @ mean, 100 * target, 0.01)
        ones = np.ones(13)
        rows_ = np.vstack([mean, ones])

        def frontier(s: Array, rows_: Array = rows_, target: float = target) -> Array:
            """Minimum variance at the target return, fully invested."""
            half = np.linalg.solve(s, rows_.T)
            return half @ np.linalg.solve(rows_ @ half, [target, 1.0])

        low, high = draws(frontier)
        inside = int(((weights >= low) & (weights <= high)).sum())
        print(f"     table 3, target {target:.2%}: {inside} of 13 weights inside the rounding band")


def florencio() -> None:
    """The two-company example, whose printed views contradict each other."""
    print("\n--- Florencio (2026)")
    vols, caps = np.array([0.28, 0.18]), np.array([5.0, 12.0])
    sigma, market = np.outer(vols, vols) * np.array([[1, 0.25], [0.25, 1]]), caps / caps.sum()
    prior = estimate.implied_returns(sigma, market, 2.5).vector
    close("table 4, prior returns", prior, [0.07988, 0.06644], 5.5e-6)
    stances = np.array([[0.60, 0.15, 0.25], [0.20, 0.50, 0.30]])
    confidence = 1 + (stances * np.log(stances)).sum(axis=1) / np.log(3)
    close("table 3, confidences", confidence, [0.147, 0.063], 5.5e-4)
    q = stances @ np.array([0.20, -0.15, 0.0])
    close("table 3, view returns, from the paper's own equation 17", q, [0.080, -0.061], 5.5e-4, differs=True)
    omega = np.diag(sigma) * (1 - confidence) / confidence
    for name, returns in (("printed q", np.array([0.080, -0.061])), ("equation 17", q)):
        mean = posterior(prior, sigma, np.eye(2), returns, omega)
        weights = unconstrained(mean, sigma, 2.5)
        print(f"     {name}: posterior {np.round(mean, 5)}, tangency weights {np.round(weights / weights.sum(), 4)}")
        close(f"table 4, posterior returns with {name}", mean, [0.07694, 0.06000], 5.5e-6, differs=True)
    printed = np.linalg.solve(sigma, [0.07694, 0.06000])
    close(
        "table 4, weights follow from the printed posterior",
        printed / printed.sum(),
        [0.3315, 0.6685],
        5.5e-5,
        differs=True,
    )


if __name__ == "__main__":
    he_litterman()
    idzorek()
    meucci()
    chen_da_schaumburg()
    park()
    florencio()
    summarise()
