# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
#     "plotly>=7.2.0",
#     "pymosek",
# ]
#
# [tool.uv.sources]
# pymosek = { path = "../..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    from pymosek import constraint, frontier, objective, risk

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

        | Cookbook | Cost | pyMosek |
        |---|---|---|
        | 6.1 variable, (6.2) | $v_i^+ \tilde x_i^+ + v_i^- \tilde x_i^-$ | `objective.TradingCost(v_plus, v_minus)` |
        | 6.3 market impact, (6.5) | $a_i \lvert\tilde x_i\rvert^{\beta}$ | `objective.MarketImpact(a, exponent=beta)` |
        | budget, (6.1)/(6.6) | $\mathbf{1}^\top x + x^f + C(\tilde x) = 1$ | `SelfFinancing(costs)`, `Cash(rate)` |

        The current holdings go to `optimize(..., initial_weights=x0)`. The same cost
        objects also work as penalties in the objective (`objective - cost`). That is
        the form of chapter 12.

        **Not covered yet:** fixed costs (6.2), cardinality constraints (6.4) and buy-in
        thresholds (6.5). They need binary variables. The 6.6.2 example below
        therefore keeps only its variable costs.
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
def variable_intro():
    """Section 6.6.2, continuous part."""
    mo.md(
        r"""
        ## 6.6.2 Variable transaction costs on a 130/30 book

        The cookbook's second example starts from cash, allows short sales, and
        combines several costs: variable costs $v^+ = 1\%$ for buying and
        $v^- = 2\%$ for selling, paid out of the budget, plus fixed costs and buy-in
        thresholds. It also penalises the traded volume by $0.03\,\lVert\tilde x\rVert_1$
        in the objective. The fixed costs and thresholds need binary variables and are
        left out here. The rest is:

        ```python
        optimize(
            model,
            objective.MeanVariance(mu, delta) - objective.L1Penalty(0.03, target=x0),
            [
                constraint.MaxLeverage(1.6),
                constraint.Cash(upper=0.0),  # no cash account in this example
                constraint.SelfFinancing(objective.TradingCost(buy=0.01, sell=0.02)),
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
def variable(model):
    """Fig. 6.2 without the fixed costs: the 130/30 frontier with and without variable costs."""
    _deltas = np.logspace(-0.5, 2, 20)[::-1]
    _no_cash = constraint.Cash(upper=0.0)
    free = frontier(
        model,
        objective.MeanVariance(MU),
        [constraint.MaxLeverage(1.6), constraint.FullyInvested()],
        risk_aversions=_deltas,
    )
    costly = frontier(
        model,
        objective.MeanVariance(MU) - objective.L1Penalty(0.03, target=ALL_CASH),
        [
            constraint.MaxLeverage(1.6),
            _no_cash,
            constraint.SelfFinancing(objective.TradingCost(buy=0.01, sell=0.02)),
        ],
        risk_aversions=_deltas,
        initial_weights=ALL_CASH,
    )
    fig_costs = go.Figure()
    for _name, _points in {"without transaction cost": free, "with transaction cost": costly}.items():
        fig_costs.add_scatter(
            x=[_p.volatility for _p in _points],
            y=[_p.expected_return for _p in _points],
            mode="lines+markers",
            name=_name,
        )
    fig_costs.update_layout(
        title="Fig. 6.2 (variable costs only): the 130/30 frontier with and without transaction costs",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="portfolio return",
        height=420,
    )
    _last = costly[-1]
    mo.vstack(
        [
            fig_costs,
            mo.md(
                f"""
                At the riskiest point (delta = {_deltas[-1]:.2f}), the book holds
                {_last.net_exposure:.1%} net and {_last.gross_leverage:.1%} gross, and pays
                {_last.trading_cost:.2%} in costs: buying the longs at 1% and selling the
                shorts at 2%. The weights plus the costs add up to the starting 100%.
                """
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
