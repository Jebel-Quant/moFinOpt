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

    from mofinopt import constraint, estimate, objective, optimize, risk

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
    DELTA = 2.0  # the risk aversion of (4.8) used throughout


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 4: shrinking the mean and limiting estimation error with constraints

        Chapter 4 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/estimationerror.html)
        deals with the error in $\hat\mu$ and $\hat\Sigma$. Most of the chapter is
        about estimators. `mofinopt.estimate` has those for the mean (section 4.1:
        `james_stein`, `jorion`, `black_litterman` with `implied_returns`) and for the
        covariance (section 4.2: `ledoit_wolf`, `oas`, `nonlinear_shrinkage`,
        `denoise`); the covariance estimators are compared in the
        `covariance_estimation` notebook. The resampling and clustering methods of
        section 4.4 are not covered.

        This notebook first repeats the cookbook's James-Stein step (section 4.5), then
        covers the section that changes the optimization problem,
        **4.3 Using constraints**. Problem (4.8) bounds a norm of the weights:

        $$
        \max_x \; \mu^\top x - \frac{\delta}{2}\, x^\top \Sigma x
        \quad\text{s.t.}\quad \mathbf{1}^\top x = 1,\; \lVert x\rVert_p^p \le c.
        $$

        | Cookbook 4.3 | moFinOpt |
        |---|---|
        | $p = 1$: $\lVert x\rVert_1 \le c$ | `constraint.MaxLeverage(c)` |
        | $p = 2$: $\lVert x\rVert_2^2 \le c$ | `constraint.MaxConcentration(c)` |
        | $p = 2$ as a penalty $k \lVert x\rVert_2^2$ | `objective.MeanVariance(mu, delta) - objective.L2Penalty(k)` |

        All problems use $\delta = 2$ and the cookbook's section 2.4 data.
        """
    )


@app.cell
def mean_intro():
    """Shrinking the mean (sections 4.1 and 4.5)."""
    mo.md(
        r"""
        ## Shrinking the mean: James-Stein does nothing here

        Section 4.5 applies the James-Stein estimator to the weekly returns of the eight
        stocks, with the Ledoit-Wolf covariance and the mean of means as the target:

        $$
        \mu_\mathrm{JS} = b + (1 - \alpha)(\hat\mu - b), \qquad
        \alpha = \frac{\tilde N - 3}{T\,(\hat\mu - b)^\top \Sigma^{-1} (\hat\mu - b)}, \qquad
        \tilde N = \frac{\operatorname{tr}\Sigma}{\lambda_\max(\Sigma)} .
        $$

        It finds no improvement over the sample mean, because the effective dimension
        $\tilde N$ is too low: one eigenvalue dominates. The cookbook prints the
        eigenvalues, so the first check uses them directly. The cookbook's price data
        isn't shipped here, so the second check draws five years of weekly returns from
        the section 2.4 $\mu$ and $\Sigma$ (seeded) and runs `estimate.james_stein`,
        which returns the sample mean with `shrinkage` 0. Jorion's estimator
        (`estimate.jorion`) doesn't depend on $\tilde N$, so it does shrink.
        """
    )


@app.cell
def mean_shrinkage():
    """James-Stein leaves the sample mean unchanged; Jorion shrinks it."""
    # Section 4.5's eigenvalues of the Ledoit-Wolf covariance, as printed.
    _printed = 1e-3 * np.array([0.3699, 0.4618, 0.4764, 0.5965, 0.6909, 0.9363, 1.0879, 4.4732])
    printed_n_eff = _printed.sum() / _printed.max()
    assert printed_n_eff < 3.0, printed_n_eff  # N_eff - 3 < 0: alpha = 0, no shrinkage

    _weeks = 260
    _rng = np.random.default_rng(0)
    weekly = _rng.multivariate_normal(np.array(list(MU.values())) / 52, SIGMA / 52, size=_weeks)
    _covariance = estimate.ledoit_wolf(weekly, assets=ASSETS)
    js = estimate.james_stein(weekly, covariance=_covariance, assets=ASSETS)
    jorion = estimate.jorion(weekly, assets=ASSETS)
    _sample_mean = weekly.mean(axis=0)
    assert js.effective_dimension is not None
    assert js.effective_dimension < 3.0
    assert js.shrinkage == 0.0
    assert np.allclose(js.vector, _sample_mean, rtol=1e-12, atol=0.0)
    assert jorion.shrinkage is not None
    assert 0.0 < jorion.shrinkage < 1.0
    mean_table = pd.DataFrame(
        {
            "sample mean": 52 * _sample_mean,
            "James-Stein": 52 * js.vector,
            "Jorion": 52 * jorion.vector,
            "section 2.4 mu": list(MU.values()),
        },
        index=ASSETS,
    )
    mo.vstack(
        [
            mo.md(
                f"Printed eigenvalues: $\\tilde N$ = {printed_n_eff:.2f}. Simulated returns: "
                f"$\\tilde N$ = {js.effective_dimension:.2f}, James-Stein shrinkage {js.shrinkage:g}, "
                f"Jorion shrinkage {jorion.shrinkage:.2f}. Annualised (x 52):"
            ),
            mean_table.round(3),
        ]
    )
    return


@app.cell
def risk_model():
    """The covariance as a risk model."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    return (model,)


@app.cell
def one_norm_intro():
    """P = 1."""
    mo.md(
        r"""
        ## $p = 1$: a short-sale budget

        With the budget in place, $\lVert x\rVert_1 \le c$ allows short positions
        worth at most $(c - 1)/2$. So $c = 1$ means no shorting at all (`LongOnly`),
        and $c = 1.6$ gives a 130/30 portfolio, the same as `MaxShort(0.3)`.
        """
    )


@app.cell
def one_norm(model):
    """MaxLeverage(1) is LongOnly; MaxLeverage(1.6) is MaxShort(0.3)."""
    _goal = objective.MeanVariance(MU, DELTA)
    _budget = constraint.FullyInvested()
    _cases = {
        "||x||_1 <= 1": [_budget, constraint.MaxLeverage(1.0)],
        "LongOnly": [_budget, constraint.LongOnly()],
        "||x||_1 <= 1.6": [_budget, constraint.MaxLeverage(1.6)],
        "MaxShort(0.3)": [_budget, constraint.MaxShort(0.3)],
        "||x||_1 <= 3": [_budget, constraint.MaxLeverage(3.0)],
        "budget only": [_budget],
    }
    _results = {_name: optimize(model, _goal, _c) for _name, _c in _cases.items()}
    one_norm_table = pd.DataFrame(
        {
            _name: {"return": _r.expected_return, "volatility": _r.volatility, "gross": _r.gross_leverage, **_r.weights}
            for _name, _r in _results.items()
        }
    ).T
    _w = {_name: np.array(list(_r.weights.values())) for _name, _r in _results.items()}
    assert np.abs(_w["||x||_1 <= 1"] - _w["LongOnly"]).max() < 1e-4
    assert np.abs(_w["||x||_1 <= 1.6"] - _w["MaxShort(0.3)"]).max() < 1e-4
    one_norm_table.round(3) + 0.0
    return


@app.cell
def two_norm_intro():
    """P = 2."""
    mo.md(
        r"""
        ## $p = 2$: a floor on diversification

        $\lVert x\rVert_2^2 = \sum_i x_i^2$ is the Herfindahl index, and its inverse is
        the effective number of holdings. With the budget it is at least $1/N$, and it
        equals $1/N$ only for $x = \mathbf{1}/N$. So `MaxConcentration(1/N)` forces equal
        weights. Raising $c$ releases the portfolio towards the unconstrained
        mean-variance optimum. The cookbook notes that this has the effect of
        Ledoit-Wolf shrinkage of $\Sigma$ towards the identity. The chart sweeps
        $c$ from $1/8$ upwards, with no other constraint.
        """
    )


@app.cell
def two_norm(model):
    """Weights as the concentration limit rises from 1/N."""
    _n = len(ASSETS)
    _goal = objective.MeanVariance(MU, DELTA)
    limits = np.geomspace(1 / _n, 1.0, 25)
    _weights = pd.DataFrame(
        [
            optimize(model, _goal, [constraint.FullyInvested(), constraint.MaxConcentration(_c)]).weights
            for _c in limits
        ],
        index=limits,
    )
    assert np.abs(_weights.iloc[0] - 1 / _n).max() < 1e-3, "c = 1/N must give equal weights"
    fig_two_norm = go.Figure()
    for _asset in _weights.columns:
        fig_two_norm.add_scatter(x=_weights.index, y=_weights[_asset], mode="lines", name=_asset)
    fig_two_norm.update_layout(
        title="Weights under MaxConcentration(c), delta = 2",
        xaxis_title="c (bound on the sum of squared weights)",
        xaxis_type="log",
        yaxis_title="x",
        height=420,
    )
    fig_two_norm
    return


@app.cell
def ridge_intro():
    """The penalty form and its covariance equivalent."""
    mo.md(
        r"""
        ## The penalty form is shrinkage

        Moving the 2-norm into the objective with weight $k$ makes the link to
        shrinkage exact:

        $$
        \mu^\top x - \frac{\delta}{2} x^\top\Sigma x - k\, x^\top x
        = \mu^\top x - \frac{\delta}{2} x^\top \Big(\Sigma + \frac{2k}{\delta} I\Big) x .
        $$

        So `MeanVariance(mu, delta) - L2Penalty(k)` under $\Sigma$ gives the same
        portfolio as plain `MeanVariance(mu, delta)` under the shrunk covariance
        $\Sigma + (2k/\delta) I$. The cell checks this for a few values of $k$.
        """
    )


@app.cell
def ridge(model):
    """L2Penalty(k) equals adding (2k / delta) I to the covariance."""
    _budget = [constraint.FullyInvested()]
    _rows = {}
    for _k in [0.0, 0.05, 0.2, 1.0]:
        _goal = objective.MeanVariance(MU, DELTA)
        _penalised = optimize(model, _goal - objective.L2Penalty(_k) if _k else _goal, _budget)
        _shrunk_model = risk.SampleCovariance(SIGMA + (2 * _k / DELTA) * np.eye(len(ASSETS)), assets=ASSETS)
        _shrunk = optimize(_shrunk_model, objective.MeanVariance(MU, DELTA), _budget)
        _a = np.array(list(_penalised.weights.values()))
        _b = np.array(list(_shrunk.weights.values()))
        assert np.abs(_a - _b).max() < 1e-4, (_k, _a, _b)
        _rows[f"k = {_k:g}"] = {
            "sum of x_i^2": float(_a @ _a),
            "max |difference|": float(np.abs(_a - _b).max()),
            **_penalised.weights,
        }
    ridge_table = pd.DataFrame(_rows).T
    ridge_table.round(3) + 0.0
    return


if __name__ == "__main__":
    app.run()
