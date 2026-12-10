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

    from pymosek import constraint, objective, optimize, risk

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

        | Cookbook | Penalty | pyMosek |
        |---|---|---|
        | 12.2.1.1 ridge | $\lambda \lVert x - x_0\rVert_2^2$ | `objective.L2Penalty(lam, target=x0)` |
        | 12.2.1.2 LASSO | $\lambda \lVert x - x_0\rVert_1$ | `objective.L1Penalty(lam, target=x0)` |
        | 12.2.1.3 3/2 | $\lambda \sum_i \lvert x_i - x_{0,i}\rvert^{3/2}$ | `objective.MarketImpact(lam)` |

        `MarketImpact` measures the trade from `initial_weights=x0`, which `optimize`
        takes. Section 12.2.2 uses the last two as trading costs charged in the objective
        rather than in the budget, unlike chapter 6. In pyMosek a penalty is
        subtracted from a maximised objective, e.g.
        `objective.MeanVariance(mu, delta) - objective.L1Penalty(lam, target=x0)`.

        **Not covered yet:** the objective of the cookbook's example (12.3), which
        minimises the tracking error $\lVert R^\top x - r_{bm}\rVert_2^2$ to SPY over return
        scenarios. pyMosek has no scenario-based tracking objective. So this notebook
        attaches the same penalties, with the same starting point $x_0 = \mathbf{1}/N$,
        to the long-only mean-variance problem of chapter 2 with $\delta = 2$.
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


if __name__ == "__main__":
    app.run()
