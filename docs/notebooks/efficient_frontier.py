# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cvxcla>=4.0.0",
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
    import time

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.io as pio
    from cvxcla import CLA

    from mofinopt import constraint, frontier, objective, optimize, risk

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
        # The efficient frontier

        For each risk aversion $\gamma$, the mean-variance portfolio

        $$
        \max_w \; \mu^\top w - \tfrac{\gamma}{2}\, w^\top \Sigma w
        \quad \text{s.t.} \quad \textstyle\sum_i w_i = 1,\; \dots
        $$

        is one point on the efficient frontier. `mofinopt.frontier` builds the model
        **once**, with $\gamma$ as a Fusion parameter, and re-solves it for every value,
        instead of rebuilding it per point.

        The notebook traces frontiers under different constraints, adds a risk-free
        asset (the capital market line), and shows two other routes to the same curve:
        a target return with `constraint.MinReturn`, and a volatility penalty with
        `objective.MeanVolatility`.
        """
    )


@app.cell
def data():
    """Estimate an annualised covariance from simulated daily returns; take expected returns as a forecast.

    Three years of sample means are mostly noise, so the expected returns are a
    forecast instead: 2% plus 0.3 times volatility, plus some disagreement.
    """
    rng = np.random.default_rng(3)
    assets = [f"A{i}" for i in range(10)]
    daily_vol = np.linspace(0.006, 0.022, len(assets))
    market = rng.normal(0.0, 0.008, size=750)
    noise = rng.normal(size=(750, len(assets))) * daily_vol
    returns = pd.DataFrame(0.7 * market[:, None] + noise, columns=assets)
    covariance = returns.cov() * 252
    asset_vols = pd.Series(np.sqrt(np.diag(covariance)), index=assets)
    expected_returns = 0.02 + 0.3 * asset_vols + rng.normal(0.0, 0.015, len(assets))
    summary = pd.DataFrame({"expected return": expected_returns, "volatility": asset_vols})
    mo.vstack([mo.md("## Inputs: annualised expected returns and volatilities"), summary.round(3)])
    return asset_vols, expected_returns, covariance


@app.cell
def risk_model(covariance):
    """Wrap the covariance in a risk model; it defines the asset universe."""
    model = risk.SampleCovariance(covariance.to_numpy(), assets=covariance.index)
    return (model,)


@app.cell
def controls():
    """Sliders for the short limit, the per-asset cap and the cash rate."""
    short_limit = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="total short limit (MaxShort)", show_value=True)
    position_cap = mo.ui.slider(0.1, 1.0, step=0.05, value=0.3, label="max weight per asset", show_value=True)
    cash_rate = mo.ui.slider(0.0, 0.06, step=0.005, value=0.02, label="cash rate", show_value=True)
    mo.vstack([mo.md("## Constraints"), short_limit, position_cap, cash_rate])
    return cash_rate, position_cap, short_limit


@app.cell
def sweeps(expected_returns, model, position_cap, short_limit):
    """One frontier() call per constraint set, over the same risk aversions."""
    mu = expected_returns.to_dict()
    gammas = np.geomspace(0.5, 200.0, 40)
    constraint_sets = {
        "long-only": [constraint.FullyInvested(), constraint.LongOnly()],
        "long-only, capped": [
            constraint.FullyInvested(),
            constraint.LongOnly(),
            constraint.PositionBounds(upper=position_cap.value),
        ],
        f"{1 + short_limit.value:.0%}/{short_limit.value:.0%}": [
            constraint.FullyInvested(),
            constraint.MaxShort(short_limit.value),
        ],
        "leverage ≤ 5": [constraint.FullyInvested(), constraint.MaxLeverage(5.0)],
    }
    curves = {
        _name: frontier(model, objective.MeanVariance(mu), _constraints, risk_aversions=gammas)
        for _name, _constraints in constraint_sets.items()
    }
    return curves, gammas, mu


@app.cell
def capital_market_line(cash_rate, model, mu):
    """With a risk-free asset that may be borrowed, the frontier becomes a straight line."""
    cml = frontier(
        model,
        objective.MeanVariance(mu),
        [constraint.FullyInvested(), constraint.LongOnly(), constraint.Cash(cash_rate.value, lower=-0.5)],
        risk_aversions=np.geomspace(1.0, 200.0, 30),
    )
    return (cml,)


@app.cell
def frontier_chart(asset_vols, cml, curves, expected_returns):
    """All frontiers, the single assets and the capital market line."""
    fig = go.Figure()
    for _name, _points in curves.items():
        fig.add_scatter(
            x=[_p.volatility for _p in _points],
            y=[_p.expected_return for _p in _points],
            mode="lines",
            name=_name,
        )
    fig.add_scatter(
        x=[_p.volatility for _p in cml],
        y=[_p.expected_return for _p in cml],
        mode="lines",
        line={"dash": "dash", "color": "#444"},
        name="long-only + cash (CML)",
    )
    fig.add_scatter(
        x=asset_vols.to_numpy(),
        y=expected_returns.to_numpy(),
        mode="markers+text",
        text=list(asset_vols.index),
        textposition="top center",
        marker={"color": "#767676", "size": 7},
        name="single assets",
    )
    fig.update_layout(
        title="Efficient frontiers under different constraints",
        xaxis_title="volatility",
        yaxis_title="expected return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".1%",
        xaxis_range=[0, float(asset_vols.max()) * 1.15],
        height=520,
    )
    mo.vstack(
        [
            fig,
            mo.md(
                """
                Every constraint can only lower the frontier: the capped long-only curve
                lies under the long-only one, which lies under the long/short one (130/30
                by default), which lies under the one that allows any long/short mix up to
                5x gross leverage. The dashed line holds the long-only tangency portfolio
                plus cash: it touches the long-only frontier once and beats it everywhere
                else. Borrowing (negative cash) is limited to 50%.
                """
            ),
        ]
    )


@app.cell
def composition(curves):
    """How the long-only portfolio changes along the frontier."""
    _long_only = curves["long-only"]
    weights = pd.DataFrame([_p.weights for _p in _long_only], index=[_p.volatility for _p in _long_only]).sort_index()
    fig_mix = go.Figure()
    for _asset in weights.columns:
        fig_mix.add_scatter(x=weights.index, y=weights[_asset], stackgroup="w", mode="lines", name=_asset)
    fig_mix.update_layout(
        title="Long-only weights along the frontier",
        xaxis_title="volatility",
        yaxis_title="weight",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=400,
    )
    fig_mix


@app.cell
def target_return_intro():
    """Explain the target-return parametrisation."""
    mo.md(
        r"""
        ## Same frontier, other routes

        **Target return.** The textbook parametrisation fixes a return and minimises risk:

        $$
        \min_w \; \sqrt{w^\top \Sigma w}
        \quad \text{s.t.} \quad \mu^\top w \ge r_{\min},\; \textstyle\sum_i w_i = 1,\; w \ge 0
        $$

        That is `objective.MinimizeRisk()` with `constraint.MinReturn(mu, target)`.

        **Volatility penalty.** `objective.MeanVolatility(mu, delta)` maximises
        $\mu^\top w - \delta\,\sigma(w)$. Each of its optima is the mean-variance optimum at
        $\gamma = \delta / \sigma$, so it also lands on the frontier. With normal returns and
        $\delta = 1.645$, the objective is the 5% return quantile.
        """
    )


@app.cell
def other_routes(curves, model, mu):
    """Points from MinReturn and MeanVolatility, on top of the long-only frontier."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    reachable = [_p.expected_return for _p in curves["long-only"]]
    targets = np.linspace(min(reachable), max(reachable), 8)[1:-1]
    by_target = [
        optimize(model, objective.MinimizeRisk(), [*_long_only, constraint.MinReturn(mu, float(_t))]) for _t in targets
    ]
    deltas = [0.3, 0.5, 1.0, 2.0]
    by_penalty = [optimize(model, objective.MeanVolatility(mu, _d), _long_only) for _d in deltas]

    _points = curves["long-only"]
    fig_routes = go.Figure()
    fig_routes.add_scatter(
        x=[_p.volatility for _p in _points],
        y=[_p.expected_return for _p in _points],
        mode="lines",
        name="frontier (risk aversions)",
    )
    fig_routes.add_scatter(
        x=[_r.volatility for _r in by_target],
        y=list(targets),
        mode="markers",
        marker={"symbol": "circle-open", "size": 12},
        name="MinimizeRisk + MinReturn",
    )
    fig_routes.add_scatter(
        x=[_r.volatility for _r in by_penalty],
        y=[_r.expected_return for _r in by_penalty],
        mode="markers+text",
        text=[f"δ={_d:g}" for _d in deltas],
        textposition="bottom right",
        marker={"symbol": "x", "size": 10},
        name="MeanVolatility",
    )
    fig_routes.update_layout(
        title="Three ways to reach the long-only frontier",
        xaxis_title="volatility",
        yaxis_title="expected return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".1%",
        height=440,
    )
    fig_routes


@app.cell
def timing(gammas, model, mu):
    """frontier() against one optimize() call per point."""
    long_only_set = [constraint.FullyInvested(), constraint.LongOnly()]
    start = time.perf_counter()
    looped = [optimize(model, objective.MeanVariance(mu, _g), long_only_set) for _g in gammas]
    loop_seconds = time.perf_counter() - start
    start = time.perf_counter()
    swept = frontier(model, objective.MeanVariance(mu), long_only_set, risk_aversions=gammas)
    sweep_seconds = time.perf_counter() - start
    gap = max(
        float(np.abs(np.array(list(_a.weights.values())) - np.array(list(_b.weights.values()))).max())
        for _a, _b in zip(looped, swept, strict=True)
    )
    assert gap < 1e-3, f"frontier and optimize disagree by {gap:.2e}"
    mo.md(
        f"""
        ## Why `frontier`

        For these {len(gammas)} points, calling `optimize` per point took
        **{loop_seconds * 1000:.0f} ms**; one `frontier` call took **{sweep_seconds * 1000:.0f} ms**,
        with a largest weight difference of {gap:.1e}. The gain grows with the size of
        the model; `examples/frontier_timing.py` measures it up to 5000 assets.
        """
    )


@app.cell
def cla_intro():
    """Introduce the critical line algorithm."""
    mo.md(
        r"""
        ## The exact frontier with the critical line algorithm

        With linear constraints only, the efficient weights are **piecewise affine** in
        the risk aversion: between two *turning points*, where an asset hits or leaves a
        bound, they move along a straight line. Markowitz's critical line algorithm
        (CLA) jumps from one turning point to the next, so it returns the whole frontier
        exactly, rather than samples of it, and it needs no conic solver.
        [cvxcla](https://github.com/cvxgrp/cvxcla) implements it with box bounds,
        linear equalities and inequalities, and a cap on gross leverage. With
        `FullyInvested`, `MaxShort(s)` is the same as gross leverage $\le 1 + 2s$, so all
        three curves below fit.
        """
    )


@app.cell
def cla_frontiers(covariance, curves, expected_returns, position_cap, short_limit):
    """Trace the same three frontiers with cvxcla and compare them with MOSEK's points."""
    n = len(expected_returns)
    mean = expected_returns.to_numpy()
    sigma = covariance.to_numpy()
    short = float(short_limit.value)
    long_short_name = f"{1 + short:.0%}/{short:.0%}"
    cla_problems = {
        "long-only": {"lower_bounds": np.zeros(n), "upper_bounds": np.ones(n)},
        "long-only, capped": {"lower_bounds": np.zeros(n), "upper_bounds": np.full(n, position_cap.value)},
        long_short_name: {
            "lower_bounds": np.full(n, -short),
            "upper_bounds": np.full(n, 1.0 + short),
            "leverage": 1.0 + 2.0 * short if short > 0 else None,
        },
    }
    cla_curves, cla_rows = {}, {}
    for _name, _kwargs in cla_problems.items():
        _start = time.perf_counter()
        _traced = CLA(mean=mean, covariance=sigma, a=np.ones((1, n)), b=np.ones(1), **_kwargs).frontier
        _seconds = time.perf_counter() - _start
        cla_curves[_name] = _traced
        # Between turning points the weights are affine in the expected return, so the
        # CLA portfolio at any return is a linear interpolation of its turning points.
        _returns = np.asarray(_traced.returns)
        _weights = np.asarray(_traced.weights)
        _order = np.argsort(_returns)
        _gap = 0.0
        for _point in curves[_name]:
            _w = np.array(list(_point.weights.values()))
            _at = np.array([np.interp(mean @ _w, _returns[_order], _weights[_order, j]) for j in range(n)])
            _gap = max(_gap, float(np.abs(_w - _at).max()))
        cla_rows[_name] = {
            "turning points": len(_returns),
            "cvxcla, whole frontier (ms)": 1000 * _seconds,
            "max |w_MOSEK - w_CLA|": _gap,
        }
    cla_table = pd.DataFrame(cla_rows).T
    assert cla_table["max |w_MOSEK - w_CLA|"].max() < 1e-3, "MOSEK and cvxcla disagree"
    return cla_curves, cla_table


@app.cell
def cla_chart(cla_curves, cla_table, curves):
    """Cvxcla's exact curves under MOSEK's sampled points."""
    fig_cla = go.Figure()
    for _index, (_name, _traced) in enumerate(cla_curves.items()):
        _colour = PALETTE[_index]
        _dense = _traced.interpolate(num=20)
        fig_cla.add_scatter(
            x=np.asarray(_dense.volatility),
            y=np.asarray(_dense.returns),
            mode="lines",
            line={"color": _colour},
            name=f"{_name}: cvxcla",
        )
        fig_cla.add_scatter(
            x=np.asarray(_traced.volatility),
            y=np.asarray(_traced.returns),
            mode="markers",
            marker={"color": _colour, "size": 5},
            name=f"{_name}: turning points",
            showlegend=False,
        )
        fig_cla.add_scatter(
            x=[_p.volatility for _p in curves[_name]],
            y=[_p.expected_return for _p in curves[_name]],
            mode="markers",
            marker={"color": _colour, "symbol": "circle-open", "size": 10},
            name=f"{_name}: MOSEK frontier()",
        )
    fig_cla.update_layout(
        title="cvxcla (lines, turning points as dots) against MOSEK (open circles)",
        xaxis_title="volatility",
        yaxis_title="expected return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".1%",
        height=480,
    )
    mo.vstack(
        [
            fig_cla,
            cla_table.assign(
                **{
                    "turning points": cla_table["turning points"].astype(int),
                    "cvxcla, whole frontier (ms)": cla_table["cvxcla, whole frontier (ms)"].map("{:.1f}".format),
                    "max |w_MOSEK - w_CLA|": cla_table["max |w_MOSEK - w_CLA|"].map("{:.1e}".format),
                }
            ),
            mo.md(
                """
                The weights agree to the precision of MOSEK's interior-point solver.
                cvxcla is also much faster: on random long-only problems, tracing the
                whole frontier took 40 ms for 500 assets and 0.1 s for 1000, against
                2.1 s and 6.1 s for 40 points with `frontier` (cvxcla 2.7.1).
                """
            ),
        ]
    )


@app.cell
def which_tool():
    """When to use which."""
    mo.md(
        r"""
        ## When to use which

        | Frontier with … | cvxcla | `mofinopt.frontier` |
        |---|---|---|
        | `FullyInvested`/`Budget`, `LongOnly`, `PositionBounds`, `GroupLimits` | ✓ exact, fastest | ✓ |
        | `MaxLeverage`; `MaxShort` with a fixed budget | ✓ (leverage cap) | ✓ |
        | `MaxConcentration`, factor/specific volatility caps | ✗ (quadratic constraints) | ✓ |
        | `TradingCost`, `MarketImpact`, `MaxTurnover`, `L1Penalty`, `L2Penalty` | ✗ | ✓ |
        | `MaxTopHoldings`, `Collateral` | ✗ (need extra variables) | ✓ |

        A quadratic constraint such as $\sum_i w_i^2 \le c$ breaks the piecewise-affine
        structure: where it binds, the weights stay on a sphere, which no straight line
        does, so there are no turning points to jump between. `L2Penalty(k)` fails for a
        related reason: next to $\tfrac{\gamma}{2} w^\top \Sigma w$ it acts like a ridge
        $\Sigma + (2k/\gamma) I$ that changes along the frontier.
        """
    )


if __name__ == "__main__":
    app.run()
