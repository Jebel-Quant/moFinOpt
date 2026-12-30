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

    from mofinopt import constraint, objective, optimize, risk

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
    X0 = dict.fromkeys(ASSETS, 1 / len(ASSETS))  # section 12.3 starts from equal weights
    DELTA = 2.0
    # Cookbook, section 5.5.1: the single-factor (SPY) decomposition G = [beta * s_M, sqrt(theta)].
    MARKET_LOADING = np.array([0.174, 0.189, 0.171, 0.180, 0.274, 0.225, 0.221, 0.191])
    SPECIFIC_VOL = np.array([0.253, 0.205, 0.181, 0.190, 0.314, 0.201, 0.218, 0.213])
    # Section 12.3 prints only the optimal weights of its example.
    COOKBOOK_12_3 = dict(zip(ASSETS, [0.0900, 0.1667, 0.1681, 0.1712, 0.0481, 0.1014, 0.1173, 0.1373], strict=True))


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 12: regularization

        Chapter 12 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/regression.html)
        treats portfolio optimization as a regression and adds penalty terms on the
        trade $\tilde x = x - x_0$ (section 12.2.1):

        | Cookbook | Penalty | moFinOpt |
        |---|---|---|
        | 12.2.1.1 ridge | $\lambda \lVert x - x_0\rVert_2^2$ | `objective.L2Penalty(lam, target=x0)` |
        | 12.2.1.2 LASSO | $\lambda \lVert x - x_0\rVert_1$ | `objective.L1Penalty(lam, target=x0)` |
        | 12.2.1.3 3/2 | $\lambda \sum_i \lvert x_i - x_{0,i}\rvert^{3/2}$ | `objective.MarketImpact(lam)` |

        `MarketImpact` measures the trade from `initial_weights=x0`, which `optimize`
        takes. Section 12.2.2 uses the last two as trading costs charged in the objective
        rather than in the budget, unlike chapter 6. In moFinOpt a penalty is
        subtracted from a maximised objective, e.g.
        `objective.MeanVariance(mu, delta) - objective.L1Penalty(lam, target=x0)`.

        The first part attaches these penalties, with the cookbook's starting point
        $x_0 = \mathbf{1}/N$, to the long-only mean-variance problem of chapter 2 with
        $\delta = 2$. The second part is the cookbook's own example (12.3): index
        tracking as least squares over return scenarios,
        `objective.MinimizeTrackingError`.
        """
    )


@app.cell
def risk_model():
    """The covariance as a risk model."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    return (model,)


@app.cell
def sweep(model):
    """Turnover against penalty strength, for each penalty."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    _goal = objective.MeanVariance(MU, DELTA)
    _penalties = {
        "ridge: L2Penalty": lambda lam: objective.L2Penalty(lam, target=X0),
        "LASSO: L1Penalty": lambda lam: objective.L1Penalty(lam, target=X0),
        "3/2: MarketImpact": lambda lam: objective.MarketImpact(lam),
    }
    strengths = np.geomspace(1e-3, 1.0, 25)
    runs = {
        _name: [optimize(model, _goal - _make(_lam), _long_only, initial_weights=X0) for _lam in strengths]
        for _name, _make in _penalties.items()
    }
    fig_turnover = go.Figure()
    for _name, _results in runs.items():
        fig_turnover.add_scatter(x=strengths, y=[_r.turnover for _r in _results], mode="lines+markers", name=_name)
    fig_turnover.update_layout(
        title="How far the portfolio moves from x0 = 1/N",
        xaxis_title="penalty strength lambda",
        xaxis_type="log",
        yaxis_title="turnover ||x - x0||_1",
        height=420,
    )
    fig_turnover
    return runs, strengths


@app.cell
def trades(runs, strengths):
    """The trades at one penalty strength: LASSO leaves positions untouched, the others shrink every trade."""
    _index = int(np.argmin(np.abs(strengths - 0.1)))
    _rows = {_name: {_a: _results[_index].weights[_a] - X0[_a] for _a in ASSETS} for _name, _results in runs.items()}
    _table = pd.DataFrame(_rows).T
    _table["assets not traded"] = (_table.abs() < 1e-4).sum(axis=1)
    mo.vstack(
        [
            mo.md(f"### Trades $x - x_0$ at $\\lambda = {strengths[_index]:.3f}$"),
            _table.round(3) + 0.0,
            mo.md(
                r"""
                The 1-norm penalty is the only one with a kink at zero. A trade has to earn
                more than $\lambda$ per unit before it is worth making, so some positions
                stay exactly at $x_0$. The ridge and 3/2 penalties have zero slope at
                $\tilde x = 0$, so a small trade costs almost nothing. They shrink every
                trade, and the 3/2 penalty hits large trades harder than small ones.
                """
            ),
        ]
    )
    return


@app.cell
def tracking_intro():
    """Introduce the section 12.3 example."""
    mo.md(
        r"""
        ## Section 12.3: index tracking with trading costs

        Section 12.1.3 writes index tracking as constrained least squares: with return
        scenarios $R$ (one column per scenario) and the benchmark's returns $r_{bm}$,
        minimise $\lVert R^\top x - r_{bm}\rVert_2^2$ over long-only, fully invested $x$
        (eq. 12.9). Section 12.3 adds the LASSO and 3/2 penalties on the trade from
        $x_0 = \mathbf 1/N$, with $\lambda_1 = \lambda_2 = 10^{-4}$ (eq. 12.18):

        ```python
        goal = (
            objective.MinimizeTrackingError(scenarios, benchmark, assets=ASSETS)
            + objective.L1Penalty(1e-4, target=x0)
            + objective.MarketImpact(1e-4)
        )
        optimize(model, goal, long_only, initial_weights=x0)
        ```

        `scenarios` has one row per scenario and one column per asset, the layout of a
        returns table. The risk model only names the assets and reports the
        volatility; the scenarios alone decide the portfolio.

        **The cookbook's numbers can't be reproduced exactly.** It samples its
        scenarios from the section 3.4 log-return model of the eight stocks and SPY,
        with no random seed, and doesn't print SPY's parameters. So this example draws
        seeded one-year scenarios from the cookbook's single-factor SPY model of
        section 5.5.1: stock $i$ returns $\mu_i + g_i z + \sigma_i \varepsilon_i$ and SPY
        returns $\mu_M + s_M z$, with the stocks' $\mu$ from section 2.4 and the loadings
        $g_i$ and specific volatilities $\sigma_i$ from section 5.5.1. SPY's
        $\mu_M = 15\%$ and $s_M = 18\%$ are assumptions of this notebook. As in the
        cookbook, scenarios and benchmark are scaled by $1/\sqrt{T-1}$.
        """
    )


@app.cell
def scenarios():
    """Seeded one-year return scenarios for the eight stocks and SPY."""
    _rng = np.random.default_rng(12)
    _t = 2000
    _z = _rng.standard_normal(_t)
    _stocks = np.array(list(MU.values())) + np.outer(_z, MARKET_LOADING)
    _stocks = _stocks + _rng.standard_normal((_t, len(ASSETS))) * SPECIFIC_VOL
    _spy = 0.15 + 0.18 * _z
    _scale = np.sqrt(_t - 1)
    tracking_returns, tracking_benchmark = _stocks / _scale, _spy / _scale
    return tracking_benchmark, tracking_returns


@app.cell
def tracking(model, tracking_benchmark, tracking_returns):
    """Minimum tracking error, without and with the section 12.3 penalties."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    _track = objective.MinimizeTrackingError(tracking_returns, tracking_benchmark, assets=ASSETS)
    _goals = {
        "tracking error only": _track,
        "with penalties (12.18)": _track + objective.L1Penalty(1e-4, target=X0) + objective.MarketImpact(1e-4),
    }
    tracked = {_name: optimize(model, _goal, _long_only, initial_weights=X0) for _name, _goal in _goals.items()}

    def _tracking_error(weights):
        """Tracking error ``||R w - r_bm||``: with the 1/sqrt(T-1) scaling, the root-mean-square one-year gap."""
        _w = np.array([weights[_a] for _a in ASSETS])
        return float(np.linalg.norm(tracking_returns @ _w - tracking_benchmark))

    _table = pd.DataFrame({_name: _r.weights for _name, _r in tracked.items()})
    _table["cookbook 12.3"] = COOKBOOK_12_3
    _summary = pd.DataFrame(
        {
            _name: {"tracking error": _tracking_error(_r.weights), "turnover from 1/N": _r.turnover}
            for _name, _r in tracked.items()
        }
    )
    mo.vstack(
        [
            mo.md("### Weights"),
            _table.round(4) + 0.0,
            _summary.round(4),
            mo.md(
                r"""
                At $\lambda_1 = \lambda_2 = 10^{-4}$ the penalties are small next to the
                tracking error: they pull the portfolio only slightly towards
                $x_0 = \mathbf 1/N$, and turnover drops a little. The weights differ from
                the cookbook's last column, because the scenarios do. Like the cookbook's,
                they give the least weight to stock 5, which has the highest specific
                risk.
                """
            ),
        ]
    )
    return (tracked,)


@app.cell
def tracking_checks(tracked):
    """The tracking portfolios are long-only, fully invested, and the penalties cut turnover."""
    for _result in tracked.values():
        assert abs(sum(_result.weights.values()) - 1.0) < 1e-6
        assert min(_result.weights.values()) > -1e-6
    _plain, _penalised = tracked["tracking error only"], tracked["with penalties (12.18)"]
    assert _penalised.turnover <= _plain.turnover + 1e-6
    return


if __name__ == "__main__":
    app.run()
