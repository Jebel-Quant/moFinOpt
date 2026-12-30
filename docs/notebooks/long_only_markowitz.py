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

    from mofinopt import constraint, frontier, long_only_markowitz, objective, optimize, risk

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
        # Long-only mean-variance portfolio

        The classic Markowitz problem, written with moFinOpt's finance-facing API: a
        **risk model**, an **objective** and a **list of constraints**. No cones are
        involved.

        $$
        \max_w \; \mu^\top w - \tfrac{\gamma}{2}\, w^\top \Sigma w
        \quad \text{s.t.} \quad w \ge 0,\; \textstyle\sum_i w_i = 1,\; w_i \le w_{\max}
        $$

        Move the sliders and every cell below recomputes.
        """
    )


@app.cell
def data():
    """Simulate daily returns and annualise their mean and covariance."""
    rng = np.random.default_rng(7)
    assets = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    daily_vol = np.linspace(0.006, 0.02, len(assets))
    daily_mean = 0.0002 + 0.03 * daily_vol**1.5 * 10
    market = rng.normal(0.0, 0.008, size=500)
    noise = rng.normal(size=(500, len(assets))) * daily_vol
    returns = pd.DataFrame(daily_mean + 0.6 * market[:, None] + noise, columns=assets)

    expected_returns = returns.mean() * 252
    covariance = returns.cov() * 252
    summary = pd.DataFrame(
        {"expected return": expected_returns, "volatility": np.sqrt(np.diag(covariance))},
        index=assets,
    )
    mo.vstack([mo.md("## Inputs: annualised expected returns and volatilities"), summary.round(3)])
    return assets, covariance, expected_returns


@app.cell
def risk_model(covariance):
    """Wrap the covariance in a risk model; it defines the asset universe."""
    model = risk.SampleCovariance(covariance.to_numpy(), assets=covariance.index)
    return (model,)


@app.cell
def controls():
    """Sliders for the risk aversion and the per-asset weight cap."""
    risk_aversion = mo.ui.slider(0.5, 30.0, step=0.5, value=5.0, label="risk aversion γ", show_value=True)
    max_weight = mo.ui.slider(0.15, 1.0, step=0.05, value=1.0, label="max weight per asset", show_value=True)
    mo.vstack([mo.md("## Portfolio"), risk_aversion, max_weight])
    return max_weight, risk_aversion


@app.cell
def solve(expected_returns, max_weight, model, risk_aversion):
    """Optimise: one risk model, one objective, a list of constraints."""
    result = optimize(
        model,
        objective.MeanVariance(expected_returns.to_dict(), risk_aversion=risk_aversion.value),
        [
            constraint.LongOnly(),
            constraint.FullyInvested(),
            constraint.PositionBounds(upper=max_weight.value),
        ],
    )
    return (result,)


@app.cell
def statistics(result):
    """Headline numbers of the optimal portfolio."""
    mo.hstack(
        [
            mo.stat(f"{result.expected_return:.2%}", label="expected return"),
            mo.stat(f"{result.volatility:.2%}", label="volatility"),
            mo.stat(f"{result.expected_return / result.volatility:.2f}", label="return / risk"),
            mo.stat(f"{sum(w > 1e-4 for w in result.weights.values())}", label="assets held"),
        ],
        justify="start",
    )


@app.cell
def weights_chart(max_weight, result):
    """Bar chart of the optimal weights, with the cap drawn in."""
    fig = go.Figure(go.Bar(x=list(result.weights), y=list(result.weights.values()), marker_color="#2a6f97"))
    if max_weight.value < 1.0:
        fig.add_hline(y=max_weight.value, line_dash="dot", annotation_text="cap")
    fig.update_layout(title="Optimal weights", yaxis_tickformat=".0%", height=360, margin={"t": 50, "b": 30})
    fig


@app.cell
def efficient_frontier(assets, covariance, expected_returns, max_weight, model, result):
    """Trace the efficient frontier by sweeping the risk aversion (one model, re-solved per point)."""
    points = frontier(
        model,
        objective.MeanVariance(expected_returns.to_dict()),
        [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=max_weight.value)],
        risk_aversions=np.geomspace(0.2, 200.0, 40),
    )
    vols = [point.volatility for point in points]
    rets = [point.expected_return for point in points]

    fig_frontier = go.Figure()
    fig_frontier.add_scatter(x=vols, y=rets, mode="lines", name="efficient frontier", line_color="#2a6f97")
    fig_frontier.add_scatter(
        x=np.sqrt(np.diag(covariance)),
        y=expected_returns.to_numpy(),
        mode="markers+text",
        text=assets,
        textposition="top center",
        name="single assets",
        marker_color="#767676",
    )
    fig_frontier.add_scatter(
        x=[result.volatility],
        y=[result.expected_return],
        mode="markers",
        name="chosen portfolio",
        marker={"size": 14, "color": "#d1495b"},
    )
    fig_frontier.update_layout(
        title="Efficient frontier (same constraints)",
        xaxis_title="volatility",
        yaxis_title="expected return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=420,
    )
    fig_frontier


@app.cell
def comparison(assets, covariance, expected_returns, model, risk_aversion):
    """Check the high-level API against the hand-written cone model."""
    api = optimize(
        model,
        objective.MeanVariance(expected_returns.to_dict(), risk_aversion=risk_aversion.value),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    cone_level = long_only_markowitz(
        expected_returns.to_numpy(), covariance.to_numpy(), risk_aversion=risk_aversion.value
    )
    api_weights = pd.Series(api.weights)
    gap = float(np.abs(api_weights.to_numpy() - cone_level).max())
    assert gap < 1e-3, f"API and cone-level model disagree by {gap:.2e}"
    table = pd.DataFrame({"high-level API": api_weights, "long_only_markowitz": cone_level}, index=assets)
    mo.vstack(
        [
            mo.md(
                f"""
                ## Same answer as the cone-level model

                Without the weight cap, `optimize` reproduces `long_only_markowitz`, the
                hand-written MOSEK Fusion model (rotated quadratic cone and all). Largest
                weight difference: **{gap:.1e}**.
                """
            ),
            table.round(4),
        ]
    )


if __name__ == "__main__":
    app.run()
