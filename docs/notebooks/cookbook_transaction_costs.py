# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
#     "plotly>=7.2.0",
#     "mofinopt",
# ]
#
# [tool.uv.sources]
# mofinopt = { path = "../..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.io as pio

    from mofinopt import constraint, frontier, objective, optimize, risk

    # Series colours for every notebook (#286): each has a contrast of at least 3:1 on Plotly's
    # background, and neighbours stay distinct for colour-blind readers in this order.
    PALETTE = ["#257de0", "#c9510c", "#00806a", "#946200", "#c2417c", "#0a7d1c", "#6a4ce2", "#c9302f"]
    PALETTE += ["#d21ef0", "#693c78"]
    pio.templates["mofinopt"] = go.layout.Template(layout={"colorway": PALETTE})
    pio.templates.default = "plotly+mofinopt"

    # Cookbook, section 2.4: expected returns and covariance of eight US stocks.
    ASSETS = [f"S{i}" for i in range(1, 9)]
    MU = dict(zip(ASSETS, [0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838], strict=True))
    SIGMA = np.array(
        [
            [0.0946, 0.0374, 0.0349, 0.0348, 0.0542, 0.0368, 0.0321, 0.0327],
            [0.0374, 0.0775, 0.0387, 0.0367, 0.0382, 0.0363, 0.0356, 0.0342],
            [0.0349, 0.0387, 0.0624, 0.0336, 0.0395, 0.0369, 0.0338, 0.0243],
            [0.0348, 0.0367, 0.0336, 0.0682, 0.0402, 0.0335, 0.0436, 0.0371],
            [0.0542, 0.0382, 0.0395, 0.0402, 0.1724, 0.0789, 0.0700, 0.0501],
            [0.0368, 0.0363, 0.0369, 0.0335, 0.0789, 0.0909, 0.0536, 0.0449],
            [0.0321, 0.0356, 0.0338, 0.0436, 0.0700, 0.0536, 0.0965, 0.0442],
            [0.0327, 0.0342, 0.0243, 0.0371, 0.0501, 0.0449, 0.0442, 0.0816],
        ]
    )
    # Cookbook, section 6.6.1: average daily dollar volume and daily volatility.
    DOLLAR_VOLUME = 1e8 * np.array([3.9883, 4.2416, 6.0054, 4.2584, 30.4647, 34.5619, 5.0077, 8.4950])
    DAILY_VOL = np.array([0.0164, 0.0154, 0.0146, 0.0155, 0.0191, 0.0173, 0.0186, 0.0169])
    ALL_CASH = dict.fromkeys(ASSETS, 0.0)  # both examples of section 6.6 start from cash: x0 = 0


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 6: transaction costs

        Chapter 6 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/transaction.html)
        charges the trade $\tilde x = x - x_0$. The cookbook pays the costs out of the
        portfolio, which makes it *self-financing*:

        $$
        \mathbf{1}^\top x + \sum_i C_i(\tilde x_i) = \mathbf{1}^\top x_0 .
        $$

        | Cookbook | Cost | moFinOpt |
        |---|---|---|
        | 6.1 variable, (6.2) | $v_i^+ \tilde x_i^+ + v_i^- \tilde x_i^-$ | `objective.TradingCost(v_plus, v_minus)` |
        | 6.2 fixed, (6.3) | $f_i^+ y_i^+ + f_i^- y_i^-$ | `objective.FixedTradingCost(f_plus, f_minus)` |
        | 6.3 market impact, (6.5) | $a_i \lvert\tilde x_i\rvert^{\beta}$ | `objective.MarketImpact(a, exponent=beta)` |
        | 6.4 cardinality, (6.7) | $\mathbf{1}^\top y \le K$ | `MaxTrades(K)`, `MaxPositions(K)` |
        | 6.5 buy-in, (6.8) | $\tilde x_i^\pm \in \{0\} \cup [\ell_i, u_i]$ | `MinTrade(l)`, `MinPosition(l)` |
        | budget, (6.1)/(6.6) | $\mathbf{1}^\top x + x^f + C(\tilde x) = 1$ | `SelfFinancing(costs)`, `Cash(rate)` |

        The current holdings go to `optimize(..., initial_weights=x0)`. The same cost
        objects also work as penalties in the objective (`objective - cost`). That is
        the form of chapter 12.

        Fixed costs, cardinality and buy-in thresholds add binary variables $y$, so
        MOSEK solves a mixed-integer problem. The cookbook's big-M bounds $u$ come from
        the declared position bounds, so every weight needs a finite lower and upper
        bound (`LongOnly`, `PositionBounds`). `MaxTrades`, `MinTrade` and
        `FixedTradingCost` act on the trade and share one set of binaries;
        `MaxPositions` and `MinPosition` are the same constraints on the holdings.

        The chapter prints no tables, only the two frontier plots, so there are no
        cookbook numbers to assert against. The cells below check the defining
        properties of each solution instead.
        """
    )


@app.cell
def risk_model():
    """The covariance as a risk model."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    return (model,)


@app.cell
def impact_intro():
    """Section 6.6.1."""
    mo.md(
        r"""
        ## 6.6.1 Market impact

        Following the square-root law (6.4), trading $\tilde x_i$ (a fraction of
        the portfolio) costs $a_i \lvert\tilde x_i\rvert^{3/2}$, with

        $$
        a_i = c_i\, \sigma_i \Big/ \Big(\frac{q_i}{\text{portfolio value}}\Big)^{\beta - 1},
        \qquad \beta = \tfrac32,\ c_i = 1,
        $$

        where $\sigma_i$ is the daily volatility and $q_i$ the average daily dollar
        volume. The cookbook uses a portfolio of 10 billion dollars, large enough for
        the impact to show. The portfolio starts in cash, is long-only, and may keep
        cash at $r^f = 1\%$ but not borrow it. The model is the cookbook's (6.6):

        ```python
        frontier(
            model,
            objective.MeanVariance(mu),
            [constraint.LongOnly(), constraint.Cash(0.01), constraint.SelfFinancing(objective.MarketImpact(a))],
            risk_aversions=deltas,
            initial_weights=x0,
        )
        ```

        The cookbook's risk term is $\delta s$ with $s \ge \tfrac12 x^\top\Sigma x$. That
        is `MeanVariance(mu, delta)`, which `frontier` sweeps over the cookbook's 20
        values $\delta \in [10^{-0.5}, 10^2]$.
        """
    )


@app.cell
def impact(model):
    """Fig. 6.1: the frontier with cash, with and without market impact."""
    _beta = 1.5
    coefficients = dict(zip(ASSETS, DAILY_VOL / (DOLLAR_VOLUME / 1e10) ** (_beta - 1), strict=True))
    _deltas = np.logspace(-0.5, 2, 20)[::-1]
    _goal = objective.MeanVariance(MU)
    without = frontier(
        model,
        _goal,
        [constraint.LongOnly(), constraint.Cash(0.01), constraint.FullyInvested()],
        risk_aversions=_deltas,
    )
    with_impact = frontier(
        model,
        _goal,
        [
            constraint.LongOnly(),
            constraint.Cash(0.01),
            constraint.SelfFinancing(objective.MarketImpact(coefficients, exponent=_beta)),
        ],
        risk_aversions=_deltas,
        initial_weights=ALL_CASH,
    )
    fig_impact = go.Figure()
    for _name, _points in {"without price impact": without, "with price impact": with_impact}.items():
        fig_impact.add_scatter(
            x=[_p.volatility for _p in _points],
            y=[_p.expected_return for _p in _points],
            mode="lines+markers",
            name=_name,
        )
    fig_impact.update_layout(
        title="Fig. 6.1: the efficient frontier with a risk-free asset and market impact",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="portfolio return",
        height=420,
    )
    impact_table = pd.DataFrame(
        {
            "delta": _deltas,
            "risk": [_p.volatility for _p in with_impact],
            "return": [_p.expected_return for _p in with_impact],
            "cash": [_p.cash for _p in with_impact],
            "impact cost": [_p.trading_cost for _p in with_impact],
        }
    ).set_index("delta")
    mo.vstack(
        [
            pd.DataFrame({"a_i": coefficients}).T.round(3),
            fig_impact,
            impact_table.iloc[::3].round(4),
            mo.md(
                """
                Up to the tangency portfolio the frontier is a straight line: cash mixed
                with one risky portfolio. Past that point it is the long-only parabola,
                since borrowing is not allowed. Market impact lowers every point, and
                most of all the risky end, where the trades are largest. `trading_cost`
                is the impact actually paid out of the budget.
                """
            ),
        ]
    )
    return


@app.cell
def cardinality_intro():
    """Section 6.4."""
    mo.md(
        r"""
        ## 6.4 Cardinality

        The cookbook's (6.7) maximises the expected return under a volatility limit
        $\gamma$ and trades at most $K$ securities. The chapter has no example for it,
        so here the portfolio starts equally weighted, is long-only, and $\gamma = 25\%$:

        ```python
        optimize(
            model,
            objective.MaximizeReturn(mu),
            [
                constraint.LongOnly(),
                constraint.PositionBounds(upper=1.0),  # the big-M bound u
                constraint.FullyInvested(),
                model.max_volatility(0.25),
                constraint.MaxTrades(K),
            ],
            initial_weights=x0,
        )
        ```

        `constraint.MaxPositions(K)` limits the number of holdings instead of trades.
        The second table uses it on the minimum-variance portfolio.
        """
    )


@app.cell
def cardinality(model):
    """MaxTrades from an equally weighted start and MaxPositions on minimum variance."""
    _equal = dict.fromkeys(ASSETS, 1 / len(ASSETS))
    # A trade or position counts above 1e-5: MOSEK's integer tolerance lets a "zero" one
    # reach about 1e-5 times the big-M bound (here 1), and on Linux one reached 1.4e-6.
    _bounds = [constraint.LongOnly(), constraint.PositionBounds(upper=1.0), constraint.FullyInvested()]
    _trades = {}
    for _k in range(len(ASSETS) + 1):
        _r = optimize(
            model,
            objective.MaximizeReturn(MU),
            [*_bounds, model.max_volatility(0.25), constraint.MaxTrades(_k)],
            initial_weights=_equal,
        )
        _traded = sum(abs(_w - _equal[_a]) > 1e-5 for _a, _w in _r.weights.items())
        assert _traded <= _k, (_k, _r.weights)
        assert _r.volatility <= 0.25 + 1e-6
        _trades[_k] = {"trades": _traded, "return": _r.expected_return, "risk": _r.volatility, **_r.weights}
    trades_table = pd.DataFrame(_trades).T.rename_axis("K")
    # More trades allowed can only help.
    assert np.all(np.diff(trades_table["return"]) >= -1e-6)

    _positions = {}
    for _k in range(1, len(ASSETS) + 1):
        _r = optimize(model, objective.MinimizeRisk(), [*_bounds, constraint.MaxPositions(_k)])
        _held = sum(abs(_w) > 1e-5 for _w in _r.weights.values())
        assert _held <= _k, (_k, _r.weights)
        _positions[_k] = {"positions": _held, "risk": _r.volatility, **_r.weights}
    positions_table = pd.DataFrame(_positions).T.rename_axis("K")
    assert np.all(np.diff(positions_table["risk"]) <= 1e-6)

    mo.vstack(
        [
            mo.md("**MaxTrades(K)**: maximum return with volatility at most 25%, from equal weights"),
            trades_table.round(4),
            mo.md(
                """
                `MaxTrades(1)` keeps the starting portfolio: with a fixed budget, money
                taken out of one asset has to go into another, so a trade needs two
                assets. Up to `K = 3` each extra trade moves another 12.5% out of a
                low-return asset (S1, then S4) into a high-return one. From `K = 4` the
                volatility limit binds, and more trades only fine-tune the mix.
                """
            ),
            mo.md("**MaxPositions(K)**: minimum variance with at most K holdings"),
            positions_table.round(4),
            mo.md(
                """
                The unconstrained minimum-variance portfolio holds seven assets. Four
                of them already get within 1.5% of its volatility.
                """
            ),
        ]
    )
    return


@app.cell
def buy_in_intro():
    """Section 6.5."""
    mo.md(
        r"""
        ## 6.5 Buy-in threshold

        The cookbook's (6.8) makes each trade either zero or at least $\ell_i$: a
        semi-continuous variable, with the same binaries as (6.7). That is
        `constraint.MinTrade(l)` on trades and `constraint.MinPosition(l)` on
        holdings. Below, `MinPosition` removes the small positions of the
        minimum-variance portfolio.
        """
    )


@app.cell
def buy_in(model):
    """MinPosition on the long-only minimum-variance portfolio."""
    _bounds = [constraint.LongOnly(), constraint.PositionBounds(upper=1.0), constraint.FullyInvested()]
    _rows = {}
    for _size in (0.0, 0.05, 0.1, 0.2):
        _extra = [constraint.MinPosition(_size)] if _size else []
        _r = optimize(model, objective.MinimizeRisk(), [*_bounds, *_extra])
        for _w in _r.weights.values():
            assert abs(_w) < 1e-5 or abs(_w) >= _size - 1e-5, (_size, _r.weights)
        _rows[_size] = {"risk": _r.volatility, **_r.weights}
    buy_in_table = pd.DataFrame(_rows).T.rename_axis("minimum position")
    mo.vstack(
        [
            buy_in_table.round(4),
            mo.md(
                """
                Without a threshold, S6 and S7 get about 5% each. A 5% threshold
                nudges S7 up to the limit; 10% drops S7 and raises S6 to 10%; 20%
                leaves four holdings. The volatility barely moves until the 20% case.
                """
            ),
        ]
    )
    return


@app.cell
def example_intro():
    """Section 6.6.2."""
    mo.md(
        r"""
        ## 6.6.2 Fixed and variable transaction costs on a 130/30 book

        The cookbook's second example starts from cash ($x_0 = 0$), allows short
        sales, and combines several costs, all paid out of the budget: variable costs
        $v^+ = 1\%$ for buying and $v^- = 2\%$ for selling, fixed costs $f^+ = 0.5\%$
        per asset bought and $f^- = 1\%$ per asset sold, and a buy-in threshold of 5%
        on each trade. Trades are bounded by $u^\pm = 2$. It also penalises the traded
        volume by $0.03\,\lVert\tilde x\rVert_1$ in the objective:

        ```python
        optimize(
            model,
            objective.MeanVariance(mu, delta) - objective.L1Penalty(0.03, target=x0),
            [
                constraint.MaxLeverage(1.6),
                constraint.PositionBounds(-2.0, 2.0),  # u+ = u- = 2, the big-M bounds
                constraint.Cash(upper=0.0),  # no cash account in this example
                constraint.MinTrade(0.05),
                constraint.SelfFinancing(
                    [
                        objective.TradingCost(buy=0.01, sell=0.02),
                        objective.FixedTradingCost(buy=0.005, sell=0.01),
                    ]
                ),
            ],
            initial_weights=x0,
        )
        ```

        `SelfFinancing` needs a `Cash` position to put leftover money in. Here it is
        fixed at zero, as in the cookbook. The cookbook counts the costs inside its
        leverage constraint ($\mathbf{1}^\top z + \text{costs} = 1.6$). `MaxLeverage(1.6)`
        bounds the positions alone, which is slightly looser.
        """
    )


@app.cell
def example(model):
    """Fig. 6.2: the 130/30 frontier with and without transaction costs."""
    _deltas = np.logspace(-0.5, 2, 20)[::-1]
    _goal = objective.MeanVariance(MU) - objective.L1Penalty(0.03, target=ALL_CASH)
    _book = [constraint.MaxLeverage(1.6), constraint.Cash(upper=0.0)]
    free = frontier(
        model,
        objective.MeanVariance(MU),
        [constraint.MaxLeverage(1.6), constraint.FullyInvested()],
        risk_aversions=_deltas,
    )
    costly = frontier(
        model,
        _goal,
        [
            *_book,
            constraint.PositionBounds(-2.0, 2.0),
            constraint.MinTrade(0.05),
            constraint.SelfFinancing(
                [objective.TradingCost(buy=0.01, sell=0.02), objective.FixedTradingCost(buy=0.005, sell=0.01)]
            ),
        ],
        risk_aversions=_deltas,
        initial_weights=ALL_CASH,
    )
    for _p in costly:
        _w = np.array(list(_p.weights.values()))  # = the trade, since x0 = 0
        _traded = np.abs(_w) > 1e-5
        assert np.all(~_traded | (np.abs(_w) >= 0.05 - 1e-5)), _p.weights
        _bought, _sold = _traded & (_w > 0), _traded & (_w < 0)
        _cost = 0.01 * _w[_bought].sum() - 0.02 * _w[_sold].sum() + 0.005 * _bought.sum() + 0.01 * _sold.sum()
        assert abs(_p.trading_cost - _cost) < 1e-6, (_p.trading_cost, _cost)
        assert abs(_p.cash) < 1e-5, _p.cash
        assert abs(_w.sum() + _p.trading_cost - 1.0) < 1e-5

    fig_costs = go.Figure()
    for _name, _points in {"without transaction cost": free, "with transaction cost": costly}.items():
        fig_costs.add_scatter(
            x=[_p.volatility for _p in _points],
            y=[_p.expected_return for _p in _points],
            mode="lines+markers",
            name=_name,
        )
    fig_costs.update_layout(
        title="Fig. 6.2: the 130/30 frontier with and without transaction costs",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="portfolio return",
        height=420,
    )
    costly_table = pd.DataFrame(
        {
            "delta": _deltas,
            "risk": [_p.volatility for _p in costly],
            "return": [_p.expected_return for _p in costly],
            "trades": [sum(abs(_w) > 1e-5 for _w in _p.weights.values()) for _p in costly],
            "cost": [_p.trading_cost for _p in costly],
        }
    ).set_index("delta")
    mo.vstack(
        [
            fig_costs,
            costly_table.iloc[::3].round(4),
            mo.md(
                """
                The low-risk portfolios trade all eight assets and pay 4.5% in fixed
                costs alone, about 5.6% in all. At the risky end the book holds three
                assets or fewer, and the costs fall to 3.4% to 3.9%. The 5% buy-in
                threshold shows in the weights: no position is smaller than 5%, and
                some (S5 at low risk) sit exactly at the threshold. Every point is
                checked: trades are 0 or at least 5%, `trading_cost` equals the
                variable plus fixed costs of the trades made, and the weights plus the
                costs add up to the starting 100%.
                """
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
