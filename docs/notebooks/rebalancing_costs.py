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

    from mofinopt import OptimizationError, constraint, objective, optimize, risk

    # Series colours for every notebook (#286): each has a contrast of at least 3:1 on Plotly's
    # background, and neighbours stay distinct for colour-blind readers in this order.
    PALETTE = ["#257de0", "#c9510c", "#00806a", "#946200", "#c2417c", "#0a7d1c", "#6a4ce2", "#c9302f"]
    PALETTE += ["#d21ef0", "#693c78"]
    pio.templates["mofinopt"] = go.layout.Template(layout={"colorway": PALETTE})
    pio.templates.default = "plotly+mofinopt"

    BUY, SELL = "#1f7a6f", "#d1495b"


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Rebalancing with trading costs under a factor model

        A long-biased equity book (fully invested, with a limited short side) holds
        $x_0$, chosen for last month's forecast. The forecast has moved. How far should
        the book follow, when trading costs money?

        $$
        \max_w \; \mu^\top w - \tfrac{\gamma}{2}\, w^\top \Sigma w
        - \underbrace{\textstyle\sum_i \big(b_i (w_i - x_{0,i})^+ + s_i (w_i - x_{0,i})^-\big)}_{\texttt{TradingCost}}
        - \underbrace{\textstyle\sum_i a_i\, |w_i - x_{0,i}|^{p}}_{\texttt{MarketImpact}}
        $$

        Risk comes from a factor model $\Sigma = B F B^\top + \operatorname{diag}(d)$, so
        factor risk and stock-specific risk can be limited separately. The short side is
        limited with `MaxShort` and `Collateral`, trading with `MaxTurnover`, and
        `SelfFinancing` pays the costs out of the portfolio instead of the objective.
        """
    )


@app.cell
def data():
    """A 30-stock universe with four factors, an old and a new forecast."""
    rng = np.random.default_rng(5)
    assets = [f"S{i:02d}" for i in range(30)]
    factors = ["market", "value", "momentum", "size"]
    exposures = pd.DataFrame(rng.normal(0.0, 0.4, (len(assets), len(factors))), index=assets, columns=factors)
    exposures["market"] += 1.0
    factor_covariance = np.diag([0.18, 0.08, 0.10, 0.06]) ** 2
    specific_vol = pd.Series(rng.uniform(0.15, 0.35, len(assets)), index=assets)
    old_alpha = pd.Series(rng.normal(0.0, 0.03, len(assets)), index=assets)
    new_alpha = 0.7 * old_alpha + np.sqrt(1 - 0.7**2) * pd.Series(rng.normal(0.0, 0.03, len(assets)), index=assets)
    old_forecast = 0.06 * exposures["market"] + old_alpha
    forecast = 0.06 * exposures["market"] + new_alpha
    inputs = exposures.assign(**{"specific vol": specific_vol, "old forecast": old_forecast, "new forecast": forecast})
    mo.vstack(
        [
            mo.md(
                "## Inputs: factor exposures, specific volatility and forecasts\n\n"
                "The new forecast keeps 70% of the old stock-specific views."
            ),
            inputs.round(3),
        ]
    )
    return exposures, factor_covariance, forecast, old_forecast, specific_vol


@app.cell
def risk_model(exposures, factor_covariance, specific_vol):
    """Build the factor risk model; its limits are created from it."""
    model = risk.FactorRiskModel(
        exposures.to_numpy(),
        factor_covariance,
        (specific_vol**2).to_dict(),
        assets=exposures.index,
        factors=exposures.columns,
    )
    return (model,)


@app.cell
def current_book(model, old_forecast):
    """The current holdings: last month's optimum, 130/30."""
    gamma = 4.0
    book = [constraint.FullyInvested(), constraint.MaxShort(0.3)]
    current = optimize(model, objective.MeanVariance(old_forecast.to_dict(), gamma), book).weights
    x0 = pd.Series(current)
    mo.vstack(
        [
            mo.md(
                f"""
                ## The current book

                Last month's mean-variance optimum (risk aversion {gamma:g}), fully
                invested with at most 30% short. Its volatility splits into
                **{model.factor_volatility(current):.1%}** factor and
                **{model.specific_volatility(current):.1%}** specific risk
                (total {model.volatility(current):.1%}; the two add in squares).
                """
            ),
        ]
    )
    return current, gamma, x0


@app.cell
def controls():
    """Costs and limits for the rebalance."""
    linear_bps = mo.ui.slider(0, 200, step=5, value=25, label="linear cost, bps (TradingCost)", show_value=True)
    impact = mo.ui.slider(0.0, 0.3, step=0.01, value=0.05, label="market impact coefficient a", show_value=True)
    exponent = mo.ui.slider(1.25, 2.5, step=0.25, value=1.5, label="market impact exponent p", show_value=True)
    max_short = mo.ui.slider(0.0, 0.5, step=0.05, value=0.3, label="total short limit (MaxShort)", show_value=True)
    use_collateral = mo.ui.switch(value=False, label="Collateral: shorts ≤ ratio × longs")
    collateral = mo.ui.slider(0.0, 1.0, step=0.05, value=0.15, label="collateral ratio", show_value=True)
    factor_cap = mo.ui.slider(0.05, 0.30, step=0.01, value=0.30, label="max factor volatility", show_value=True)
    specific_cap = mo.ui.slider(0.04, 0.20, step=0.01, value=0.20, label="max specific volatility", show_value=True)
    turnover_cap = mo.ui.slider(0.1, 3.0, step=0.1, value=3.0, label="max turnover (MaxTurnover)", show_value=True)
    mo.vstack(
        [
            mo.md("## Rebalance"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Costs**"), linear_bps, impact, exponent]),
                    mo.vstack([mo.md("**Short side**"), max_short, use_collateral, collateral]),
                    mo.vstack([mo.md("**Risk and trading**"), factor_cap, specific_cap, turnover_cap]),
                ],
                align="start",
            ),
        ]
    )
    return (
        collateral,
        exponent,
        factor_cap,
        impact,
        linear_bps,
        max_short,
        specific_cap,
        turnover_cap,
        use_collateral,
    )


@app.cell
def rebalance(
    collateral,
    current,
    exponent,
    factor_cap,
    forecast,
    gamma,
    impact,
    linear_bps,
    max_short,
    model,
    specific_cap,
    turnover_cap,
    use_collateral,
):
    """Optimise the new book: costs as penalties, limits as constraints."""
    goal = (
        objective.MeanVariance(forecast.to_dict(), gamma)
        - objective.TradingCost(linear_bps.value / 10_000)
        - objective.MarketImpact(impact.value, exponent.value)
    )
    limits = [
        constraint.FullyInvested(),
        constraint.MaxShort(max_short.value),
        model.max_factor_volatility(factor_cap.value),
        model.max_specific_volatility(specific_cap.value),
        constraint.MaxTurnover(turnover_cap.value),
    ]
    if use_collateral.value:
        limits.append(constraint.Collateral(collateral.value))
    try:
        result = optimize(model, goal, limits, initial_weights=current)
        failure = None
    except OptimizationError as error:
        result, failure = None, str(error)
    return failure, result


@app.cell
def outcome(current, failure, model, result):
    """Headline numbers, or the solver's reason if the limits cannot all hold."""
    if failure is not None:
        summary_view = mo.callout(
            mo.md(f"**No portfolio satisfies these limits.** {failure}\n\nLoosen a limit (the turnover cap, say)."),
            kind="danger",
        )
    else:
        new_w = pd.Series(result.weights)
        summary_view = mo.hstack(
            [
                mo.stat(f"{result.expected_return:.2%}", label="expected return"),
                mo.stat(f"{result.volatility:.1%}", label="volatility", caption=f"was {model.volatility(current):.1%}"),
                mo.stat(f"{model.factor_volatility(result.weights):.1%}", label="factor vol"),
                mo.stat(f"{model.specific_volatility(result.weights):.1%}", label="specific vol"),
                mo.stat(f"{result.turnover:.0%}", label="turnover"),
                mo.stat(f"{new_w.clip(upper=0).abs().sum():.0%}", label="short"),
            ],
            justify="start",
        )
    summary_view


@app.cell
def trades_chart(failure, result, x0):
    """Old and new weights, and the trades between them."""
    mo.stop(failure is not None)
    new_weights = pd.Series(result.weights)
    order = new_weights.sort_values().index
    trades = (new_weights - x0)[order]
    fig_trades = go.Figure()
    fig_trades.add_bar(x=order, y=x0[order], name="current", marker_color="#858585")
    fig_trades.add_bar(x=order, y=new_weights[order], name="new", marker_color="#2a6f97")
    fig_trades.add_scatter(
        x=order,
        y=trades,
        mode="markers",
        marker={"color": np.where(trades >= 0, BUY, SELL), "size": 9, "symbol": "diamond"},
        name="trade",
    )
    fig_trades.update_layout(
        title="Current and new weights; diamonds are the trades (buys above zero, sells below)",
        barmode="group",
        yaxis_tickformat=".0%",
        height=420,
    )
    fig_trades


@app.cell
def cost_shapes_intro():
    """Explain linear against convex costs."""
    mo.md(
        r"""
        ## Linear costs and market impact trade differently

        A linear cost charges the same for the first and the last unit traded, so a
        trade happens only if its benefit beats the cost per unit; small adjustments
        are not worth it and the book trades **fewer names**. Market impact
        $a|t|^p$ with $p > 1$ is almost free for small trades and steep for large ones,
        so the book trades **almost every name a little** instead of a few names a lot.

        Below, the same rebalance (only the 130/30 limits) with no costs, with a 2% linear
        cost, and with market impact $0.2\,|t|^{1.5}$.
        """
    )


@app.cell
def cost_shapes(current, forecast, gamma, model, x0):
    """Trades per name for free trading, a linear cost and market impact."""
    plain = objective.MeanVariance(forecast.to_dict(), gamma)
    book_limits = [constraint.FullyInvested(), constraint.MaxShort(0.3)]
    cases = {
        "free": plain,
        "linear 2%": plain - objective.TradingCost(0.02),
        "impact 0.2|t|^1.5": plain - objective.MarketImpact(0.2),
    }
    shape_rows = {}
    fig_shapes = go.Figure()
    for _label, _goal in cases.items():
        _result = optimize(model, _goal, book_limits, initial_weights=current)
        _trade = pd.Series(_result.weights) - x0
        shape_rows[_label] = {
            "turnover": _result.turnover,
            "names traded": int((_trade.abs() > 1e-4).sum()),
            "largest trade": float(_trade.abs().max()),
            "expected return": _result.expected_return,
        }
        fig_shapes.add_bar(x=_trade.index, y=_trade.to_numpy(), name=_label)
    fig_shapes.update_layout(title="Trades per name", barmode="group", yaxis_tickformat=".0%", height=400)
    shape_table = pd.DataFrame(shape_rows).T
    mo.vstack([fig_shapes, shape_table.round(3)])


@app.cell
def specific_sweep_intro():
    """Explain the factor/specific split."""
    mo.md(
        r"""
        ## Factor risk and specific risk

        With a factor model, total variance is factor variance $\|L^\top B^\top w\|^2$
        plus specific variance $\sum_i d_i w_i^2$. `model.max_factor_volatility` and
        `model.max_specific_volatility` cap each part on its own. Tightening the
        specific cap pushes the book towards many small, diversified positions; the
        optimiser buys back the lost return with factor risk.
        """
    )


@app.cell
def specific_sweep(current, forecast, gamma, model):
    """Sweep the specific-volatility cap and record the risk split."""
    caps = np.linspace(0.05, 0.13, 9)
    sweep_rows = []
    for _cap in caps:
        _result = optimize(
            model,
            objective.MeanVariance(forecast.to_dict(), gamma) - objective.TradingCost(0.0025),
            [constraint.FullyInvested(), constraint.MaxShort(0.3), model.max_specific_volatility(float(_cap))],
            initial_weights=current,
        )
        sweep_rows.append(
            {
                "cap": _cap,
                "factor vol": model.factor_volatility(_result.weights),
                "specific vol": model.specific_volatility(_result.weights),
                "expected return": _result.expected_return,
            }
        )
    sweep = pd.DataFrame(sweep_rows)
    fig_split = go.Figure()
    fig_split.add_scatter(x=sweep["cap"], y=sweep["specific vol"], mode="lines+markers", name="specific vol")
    fig_split.add_scatter(x=sweep["cap"], y=sweep["factor vol"], mode="lines+markers", name="factor vol")
    fig_split.add_scatter(
        x=sweep["cap"], y=sweep["expected return"], mode="lines+markers", name="expected return", yaxis="y2"
    )
    fig_split.update_layout(
        title="Tightening the specific-risk cap",
        xaxis_title="max specific volatility",
        xaxis_tickformat=".0%",
        yaxis={"title": "volatility", "tickformat": ".0%"},
        yaxis2={"title": "expected return", "tickformat": ".1%", "overlaying": "y", "side": "right"},
        height=420,
    )
    fig_split


@app.cell
def self_financing_intro():
    """Explain penalties against paid costs."""
    mo.md(
        r"""
        ## Charging costs, or paying them

        As penalties, costs only steer the optimiser: the weights still sum to one, as
        if trading were free. `constraint.SelfFinancing(costs)` pays them out of the
        portfolio instead, with a cash position to hold what is left:

        $$
        \textstyle\sum_i w_i + \text{cash} + \text{cost}(w - x_0) = 1
        $$

        The result reports the exact `trading_cost`, and the identity holds to machine
        precision.
        """
    )


@app.cell
def self_financing(current, forecast, gamma, model):
    """The same costs charged as penalties and paid out of the portfolio."""
    cost_terms = [objective.TradingCost(0.0025), objective.MarketImpact(0.05)]
    mean_variance = objective.MeanVariance(forecast.to_dict(), gamma)
    charged = optimize(
        model,
        mean_variance - cost_terms[0] - cost_terms[1],
        [constraint.FullyInvested(), constraint.MaxShort(0.3)],
        initial_weights=current,
    )
    paid = optimize(
        model,
        mean_variance,
        [constraint.Cash(0.02), constraint.SelfFinancing(cost_terms), constraint.MaxShort(0.3)],
        initial_weights=current,
    )
    identity = paid.net_exposure + paid.cash + paid.trading_cost
    assert abs(identity - 1.0) < 1e-9, f"weights + cash + cost = {identity}"
    comparison_table = pd.DataFrame(
        {
            "costs as penalties": {
                "net exposure": charged.net_exposure,
                "cash": 0.0,
                "trading cost paid": 0.0,
                "turnover": charged.turnover,
                "volatility": charged.volatility,
            },
            "SelfFinancing + Cash(2%)": {
                "net exposure": paid.net_exposure,
                "cash": paid.cash,
                "trading cost paid": paid.trading_cost,
                "turnover": paid.turnover,
                "volatility": paid.volatility,
            },
        }
    )
    mo.vstack(
        [
            comparison_table.round(4),
            mo.md(
                f"Net exposure + cash + cost = **{identity:.12f}**. With a cash position the "
                "book can also park money at the cash rate, which is why it holds less risk."
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
