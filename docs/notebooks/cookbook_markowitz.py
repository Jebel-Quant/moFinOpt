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

    # Cookbook, section 2.4: one-year expected linear returns and covariance of eight US
    # stocks, estimated from weekly prices 2016-03-21 .. 2021-03-18 (section 3.4).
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


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 2: Markowitz portfolio optimization

        This notebook works through chapter 2 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/markowitz.html)
        with moFinOpt's high-level API. The cookbook builds each model in MOSEK Fusion:
        it takes a Cholesky factor $G$ of $\Sigma$, adds the cones and writes the budget
        constraint itself. Here every model is a risk model, an objective and a list of
        constraints, and moFinOpt adds the cones.

        The data is the cookbook's own: expected returns $\mu$ and the covariance
        $\Sigma$ of eight US stocks (section 2.4). The cookbook doesn't name the stocks,
        so they are `S1` to `S8` here.
        """
    )


@app.cell
def risk_model():
    """The covariance as a risk model; it fixes the asset order."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    pd.DataFrame({"expected return": MU, "volatility": dict(zip(ASSETS, np.sqrt(np.diag(SIGMA)), strict=True))}).round(
        4
    )
    return (model,)


@app.cell
def models_intro():
    """The four forms of the mean-variance model (section 2.1)."""
    mo.md(
        r"""
        ## 2.1 The mean-variance model

        The cookbook states the mean-variance trade-off in four equivalent ways. Each is
        one objective, with `FullyInvested()` for the budget $\mathbf{1}^\top x = 1$:

        | Cookbook | Model | moFinOpt objective | and constraint |
        |---|---|---|---|
        | (2.1) | $\min x^\top\Sigma x$ s.t. $\mu^\top x \ge r_{\min}$ | `MinimizeRisk()` | `MinReturn(mu, r_min)` |
        | (2.2) | $\max \mu^\top x$ s.t. $x^\top\Sigma x \le \gamma^2$| `MaximizeReturn(mu)` | `max_volatility(gamma)` |
        | (2.3) | $\max \mu^\top x - \frac{\delta}{2} x^\top\Sigma x$ | `MeanVariance(mu, delta)` | |
        | (2.4) | $\max \mu^\top x - \tilde\delta \sqrt{x^\top\Sigma x}$ | `MeanVolatility(mu, delta)` | |

        `max_volatility` takes the volatility $\gamma$, not the variance $\gamma^2$. The
        cell below solves the long-only (2.4) with $\tilde\delta = 1$. Its optimum has
        volatility $\sigma$ and return $r$. Then (2.3) with $\delta = 1/\sigma$, (2.2)
        with $\gamma = \sigma$ and (2.1) with $r_{\min} = r$ all return the same
        portfolio.
        """
    )


@app.cell
def four_forms(model):
    """Solve (2.1)-(2.4) so that they meet at the same portfolio."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    # Start from (2.4) with delta = 1. Its optimum has some volatility sigma and return r;
    # (2.3) with delta = 1 / sigma, (2.2) with gamma = sigma and (2.1) with r_min = r
    # all have the same optimum.
    _vol = optimize(model, objective.MeanVolatility(MU, 1.0), _long_only)
    _sigma, _r = _vol.volatility, _vol.expected_return
    _mv = optimize(model, objective.MeanVariance(MU, 1.0 / _sigma), _long_only)
    _cap = optimize(model, objective.MaximizeReturn(MU), [*_long_only, model.max_volatility(_sigma)])
    _floor = optimize(model, objective.MinimizeRisk(), [*_long_only, constraint.MinReturn(MU, _r)])
    four = pd.DataFrame(
        {
            "(2.1) min risk, return >= r": _floor.weights,
            f"(2.2) max return, volatility <= {_sigma:.4f}": _cap.weights,
            f"(2.3) mean-variance, delta = {1 / _sigma:.3f}": _mv.weights,
            "(2.4) mean-volatility, delta = 1": _vol.weights,
        }
    ).T
    four.round(3)
    return


@app.cell
def max_return_intro():
    """Section 2.4.1."""
    mo.md(
        r"""
        ## 2.4.1 Maximizing return

        Problem (2.10) is long-only and has a risk limit of $\gamma^2 = 0.05$:

        $$
        \max_x \; \mu^\top x \quad\text{s.t.}\quad x^\top\Sigma x \le 0.05,\;
        \mathbf{1}^\top x = 1,\; x \ge 0.
        $$

        The cookbook needs about fifteen lines of Fusion for this: the Cholesky factor,
        a variable, a budget constraint and a rotated quadratic cone. In moFinOpt it is
        one call:

        ```python
        optimize(
            model,
            objective.MaximizeReturn(mu),
            [constraint.FullyInvested(), constraint.LongOnly(), model.max_volatility(np.sqrt(0.05))],
        )
        ```
        """
    )


@app.cell
def max_return(model):
    """Solve (2.10) and compare it with the cookbook's printed solution."""
    best = optimize(
        model,
        objective.MaximizeReturn(MU),
        [constraint.FullyInvested(), constraint.LongOnly(), model.max_volatility(np.sqrt(0.05))],
    )
    _book = dict(zip(ASSETS, [0, 0.0913, 0.2691, 0, 0.0253, 0.3216, 0.1765, 0.1162], strict=True))
    _gap = max(abs(best.weights[_a] - _book[_a]) for _a in ASSETS)
    assert abs(best.expected_return - 0.2767) < 1e-3, best.expected_return
    assert _gap < 2e-3, _gap
    mo.vstack(
        [
            pd.DataFrame({"moFinOpt": best.weights, "cookbook": _book}).T.round(4),
            mo.md(
                f"""
                Expected return **{best.expected_return:.4f}** (cookbook: 0.2767) at volatility
                {best.volatility:.4f} = $\\sqrt{{0.05}}$. The weights agree with the
                cookbook's four printed decimals to within {_gap:.1e}, which is the
                interior-point solver's tolerance.
                """
            ),
        ]
    )
    return


@app.cell
def frontier_intro():
    """Section 2.4.2."""
    mo.md(
        r"""
        ## 2.4.2 Efficient frontier

        The cookbook traces the frontier with (2.12), the volatility-penalised form,
        for 20 values $\tilde\delta \in [10^{-1}, 10^{1.5}]$:

        $$
        \max_x \; \mu^\top x - \tilde\delta \sqrt{x^\top\Sigma x}
        \quad\text{s.t.}\quad \mathbf{1}^\top x = 1,\; x \ge 0.
        $$

        That is `objective.MeanVolatility(mu, delta)`. The cookbook makes $\tilde\delta$ a
        Fusion parameter, so it builds the model once and re-solves it.
        `mofinopt.frontier` does the same for `MeanVariance` risk aversions and for
        volatility limits. Here we loop over `optimize` for the cookbook's form, and
        check that `frontier` over `MeanVariance` traces the same curve.
        """
    )


@app.cell
def efficient_frontier(model):
    """The cookbook's 20 points, and the same curve from frontier()."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    _deltas = np.logspace(-1, 1.5, 20)[::-1]
    points = [optimize(model, objective.MeanVolatility(MU, _d), _long_only) for _d in _deltas]
    swept = frontier(model, objective.MeanVariance(MU), _long_only, risk_aversions=np.geomspace(0.5, 100.0, 40))

    fig_frontier = go.Figure()
    fig_frontier.add_scatter(
        x=[_p.volatility for _p in swept],
        y=[_p.expected_return for _p in swept],
        mode="lines",
        name="frontier(MeanVariance)",
    )
    fig_frontier.add_scatter(
        x=[_p.volatility for _p in points],
        y=[_p.expected_return for _p in points],
        mode="markers",
        name="MeanVolatility, cookbook's deltas",
    )
    fig_frontier.update_layout(
        title="Fig. 2.1: the efficient frontier",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="portfolio return",
        height=420,
    )
    fig_frontier
    return (points,)


@app.cell
def composition(points):
    """Fig. 2.2: weights against risk."""
    _weights = pd.DataFrame([_p.weights for _p in points], index=[_p.volatility for _p in points]).sort_index()
    fig_mix = go.Figure()
    for _asset in _weights.columns:
        fig_mix.add_scatter(x=_weights.index, y=_weights[_asset], stackgroup="x", mode="lines", name=_asset)
    fig_mix.update_layout(
        title="Fig. 2.2: portfolio composition along the frontier",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="x",
        height=400,
    )
    fig_mix


@app.cell
def constraints_intro():
    """Section 2.2."""
    mo.md(
        r"""
        ## 2.2 Constraints and modifications

        The cookbook's constraints in section 2.2 are linear. It linearises each one
        with auxiliary variables ($t^-$ for shorts, $z$ for $|x|$, $u, t$ for the
        $m$ largest positions). Each is a single constraint object in moFinOpt:

        | Cookbook | Constraint | moFinOpt |
        |---|---|---|
        | 2.2.1 budget, (2.5) risk-free asset | $\mathbf{1}^\top x + x^f = 1$ | `FullyInvested()` + `Cash(rate)` |
        | 2.2.2 single position | $l_i \le x_i \le u_i$ | `PositionBounds(lower, upper)` |
        | 2.2.2 group | $l_I \le \sum_{i \in I} x_i \le u_I$ | `GroupLimits(groups, bounds)` |
        | 2.2.2 the $m$ largest positions | $\le p$ | `MaxTopHoldings(m, p)` |
        | 2.2.3.1 componentwise short limit | $x_i \ge -s_i$ | `PositionBounds(lower=-s)`; `LongOnly()` for $s = 0$ |
        | 2.2.3.2 total short limit | $\sum_i \max(-x_i, 0) \le S$ | `MaxShort(S)` |
        | 2.2.3.3 collateralization | $\sum_i x_i^- \le c \sum_i x_i^+$ | `Collateral(c)`, $0 \le c \le 1$ |
        | 2.2.3.4 leverage strategy | $\lVert x\rVert_1 \le c$ | `MaxLeverage(c)` |
        | 2.2.4 turnover | $\lVert x - x_0\rVert_1 \le c$ | `MaxTurnover(c)` + `initial_weights=x0` |

        Below, each constraint is added to problem (2.6): maximise return with the
        budget and a volatility limit of 30%. Nothing else stops (2.6) from shorting,
        and it does: it shorts `S1` and `S4` by about 48% in total to buy more `S6` and
        `S7`. Each constraint changes that portfolio in its own way. Where a linear limit
        binds before the risk limit does, the volatility ends up below 30%.
        """
    )


@app.cell
def constraint_table(model):
    """Problem (2.6) under each of section 2.2's constraints."""
    _equal = {_a: 1 / len(ASSETS) for _a in ASSETS}
    _cases = {
        "budget only (2.6)": [],
        "long-only": [constraint.LongOnly()],
        "x_i <= 20%, long-only": [constraint.PositionBounds(lower=0.0, upper=0.2)],
        "group S5-S8 <= 50%, long-only": [
            constraint.LongOnly(),
            constraint.GroupLimits(["A", "A", "A", "A", "B", "B", "B", "B"], {"B": (None, 0.5)}),
        ],
        "top 3 <= 60%, long-only": [constraint.LongOnly(), constraint.MaxTopHoldings(3, 0.6)],
        "x_i >= -10%": [constraint.PositionBounds(lower=-0.1)],
        "total short <= 30% (130/30)": [constraint.MaxShort(0.3)],
        "shorts <= 20% of longs": [constraint.Collateral(0.2)],
        "||x||_1 <= 1.6": [constraint.MaxLeverage(1.6)],
        "turnover <= 50% from 1/N, long-only": [constraint.LongOnly(), constraint.MaxTurnover(0.5)],
    }
    _rows = {}
    for _name, _extra in _cases.items():
        _result = optimize(
            model,
            objective.MaximizeReturn(MU),
            [constraint.FullyInvested(), model.max_volatility(0.3), *_extra],
            initial_weights=_equal if "turnover" in _name else None,
        )
        _rows[_name] = {
            "return": _result.expected_return,
            "volatility": _result.volatility,
            "gross": _result.gross_leverage,
            **_result.weights,
        }
    # Adding 0.0 turns the solver's -0.0 into 0.0.
    pd.DataFrame(_rows).T.round(3) + 0.0
    return


@app.cell
def outro():
    """What this notebook leaves out."""
    mo.md(
        r"""
        ## Notes

        - The cookbook's conic formulation (section 2.3) is the one moFinOpt uses
          internally. The volatility is the norm of a risk vector $G^\top x$ with
          $\Sigma = GG^\top$, placed in a quadratic cone, and the variance goes in a
          rotated quadratic cone. moFinOpt takes $G$ from an eigendecomposition rather
          than a Cholesky factor, so a covariance that is only positive semidefinite
          works too.
        - The leverage strategy of 2.2.3.4 is written as $\mathbf{1}^\top z = c$, an
          equality. `MaxLeverage` is the inequality $\lVert x\rVert_1 \le c$. The two
          agree whenever the limit binds, as it does above.
        """
    )


if __name__ == "__main__":
    app.run()
