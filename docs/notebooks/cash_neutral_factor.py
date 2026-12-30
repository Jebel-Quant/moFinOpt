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

    from mofinopt import cash_neutral_factor_portfolio, constraint, frontier, objective, optimize, risk

    # Series colours for every notebook (#286): each has a contrast of at least 3:1 on Plotly's
    # background, and neighbours stay distinct for colour-blind readers in this order.
    PALETTE = ["#257de0", "#c9510c", "#00806a", "#946200", "#c2417c", "#0a7d1c", "#6a4ce2", "#c9302f"]
    PALETTE += ["#d21ef0", "#693c78"]
    pio.templates["mofinopt"] = go.layout.Template(layout={"colorway": PALETTE})
    pio.templates.default = "plotly+mofinopt"


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Cash-neutral portfolio under a factor risk model

        A long/short book that maximises expected return. Risk comes from a
        **factor model** $\Sigma = B F B^\top + \operatorname{diag}(d)$, and the
        risk limits are created by that model.

        $$
        \max_w \; \mu^\top w
        \quad \text{s.t.} \quad \textstyle\sum_i w_i = 0,\;
        \sum_i |w_i| \le L,\; \sqrt{w^\top \Sigma w} \le \sigma_{\max}
        $$

        Optionally, the book is also made **market-neutral**: $(B^\top w)_{\text{market}} = 0$.
        """
    )


@app.cell
def data():
    """A 20-stock universe with three factors."""
    rng = np.random.default_rng(11)
    assets = [f"S{i:02d}" for i in range(20)]
    factors = ["market", "value", "momentum"]
    exposures = pd.DataFrame(rng.normal(size=(len(assets), len(factors))), index=assets, columns=factors)
    exposures["market"] += 1.0
    factor_covariance = pd.DataFrame(np.diag([0.03, 0.01, 0.015]), index=factors, columns=factors)
    specific_variance = pd.Series(rng.uniform(0.01, 0.04, len(assets)), index=assets)
    expected_returns = pd.Series(rng.normal(0.0, 0.02, len(assets)), index=assets)
    inputs = exposures.assign(**{"specific vol": np.sqrt(specific_variance), "expected return": expected_returns})
    mo.vstack([mo.md("## Inputs: factor exposures B, specific volatility and expected return"), inputs.round(3)])
    return assets, expected_returns, exposures, factor_covariance, specific_variance


@app.cell
def risk_model(exposures, factor_covariance, specific_variance):
    """Build the factor risk model once; limits are created from it per portfolio."""
    model = risk.FactorRiskModel(
        exposures.to_numpy(),
        factor_covariance.to_numpy(),
        specific_variance.to_dict(),
        assets=exposures.index,
        factors=exposures.columns,
    )
    return (model,)


@app.cell
def controls():
    """Sliders for the volatility and leverage limits, and a market-neutral switch."""
    max_volatility = mo.ui.slider(0.02, 0.30, step=0.01, value=0.10, label="max volatility", show_value=True)
    max_leverage = mo.ui.slider(1.0, 10.0, step=0.5, value=5.0, label="max gross leverage", show_value=True)
    market_neutral = mo.ui.switch(value=False, label="market-neutral")
    mo.vstack([mo.md("## Portfolio"), max_volatility, max_leverage, market_neutral])
    return market_neutral, max_leverage, max_volatility


@app.cell
def solve(expected_returns, market_neutral, max_leverage, max_volatility, model):
    """Optimise: generic constraints plus limits made by the risk model."""
    constraints = [
        constraint.CashNeutral(),
        constraint.MaxLeverage(max_leverage.value),
        model.max_volatility(max_volatility.value),
    ]
    if market_neutral.value:
        constraints.append(model.exposure_bounds({"market": (0.0, 0.0)}))
    result = optimize(model, objective.MaximizeReturn(expected_returns.to_dict()), constraints)
    return (result,)


@app.cell
def statistics(result):
    """Headline numbers of the optimal book."""
    mo.hstack(
        [
            mo.stat(f"{result.expected_return:.2%}", label="expected return"),
            mo.stat(f"{result.volatility:.2%}", label="volatility"),
            mo.stat(f"{result.gross_leverage:.2f}", label="gross leverage"),
            mo.stat(f"{result.net_exposure:+.0e}", label="net exposure"),
        ],
        justify="start",
    )


@app.cell
def weights_chart(result):
    """Long and short positions, sorted."""
    w = pd.Series(result.weights).sort_values()
    colors = np.where(w.to_numpy() >= 0, "#1f7a6f", "#d1495b")
    fig = go.Figure(go.Bar(x=w.index, y=w.to_numpy(), marker_color=colors))
    fig.update_layout(title="Optimal weights (long / short)", yaxis_tickformat=".0%", height=360)
    fig


@app.cell
def exposure_chart(result):
    """Factor exposures B'w of the optimal book."""
    exposures_w = result.factor_exposures
    fig_exposure = go.Figure(go.Bar(x=list(exposures_w), y=list(exposures_w.values()), marker_color="#2a6f97"))
    fig_exposure.update_layout(title="Factor exposures B'w", height=300)
    fig_exposure


@app.cell
def tradeoff(expected_returns, model):
    """Expected return as a function of the volatility limit, for a few leverage limits."""
    vol_grid = np.linspace(0.02, 0.30, 15)
    fig_tradeoff = go.Figure()
    for leverage in (1.0, 2.0, 5.0, 10.0):
        points = frontier(
            model,
            objective.MaximizeReturn(expected_returns.to_dict()),
            [constraint.CashNeutral(), constraint.MaxLeverage(leverage)],
            max_volatilities=vol_grid,
        )
        returns = [point.expected_return for point in points]
        fig_tradeoff.add_scatter(x=vol_grid, y=returns, mode="lines+markers", name=f"leverage ≤ {leverage:g}")
    fig_tradeoff.update_layout(
        title="Which limit binds? Expected return vs volatility limit",
        xaxis_title="max volatility",
        yaxis_title="expected return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=420,
    )
    mo.vstack(
        [
            fig_tradeoff,
            mo.md(
                "Where a curve rises, the volatility limit binds; where it flattens, the leverage limit has taken over."
            ),
        ]
    )


@app.cell
def comparison(assets, expected_returns, exposures, factor_covariance, model, specific_variance):
    """Check the high-level API against the hand-written cone model."""
    api = optimize(
        model,
        objective.MaximizeReturn(expected_returns.to_dict()),
        [constraint.CashNeutral(), constraint.MaxLeverage(5), model.max_volatility(0.10)],
    )
    cone_level = cash_neutral_factor_portfolio(
        expected_returns.to_numpy(),
        exposures.to_numpy(),
        factor_covariance.to_numpy(),
        specific_variance.to_numpy(),
    )
    api_weights = pd.Series(api.weights)
    gap = float(np.abs(api_weights.to_numpy() - cone_level).max())
    assert gap < 1e-3, f"API and cone-level model disagree by {gap:.2e}"
    table = pd.DataFrame({"high-level API": api_weights, "cash_neutral_factor_portfolio": cone_level}, index=assets)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Same answer as the cone-level model

                With the default limits (volatility ≤ 10%, leverage ≤ 5), `optimize`
                reproduces `cash_neutral_factor_portfolio`, the hand-written Fusion model.
                Largest weight difference: **{gap:.1e}**.
                """
            ),
            table.round(4),
        ]
    )


if __name__ == "__main__":
    app.run()
