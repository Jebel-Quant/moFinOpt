# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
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

    from mofinopt import constraint, objective, optimize, risk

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
    # Cookbook, section 5.5.1: the single-factor (SPY) decomposition G = [beta * s_M, sqrt(theta)].
    MARKET_LOADING = np.array([0.174, 0.189, 0.171, 0.180, 0.274, 0.225, 0.221, 0.191])
    SPECIFIC_VOL = np.array([0.253, 0.205, 0.181, 0.190, 0.314, 0.201, 0.218, 0.213])


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 3: long-short portfolios

        Chapter 3 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/inputdata.html)
        is about input data: scenarios, linear against log returns, and the move from
        weekly log returns to one-year linear returns. moFinOpt takes $\mu$ and $\Sigma$
        as given, so that part is out of scope here. The section 2.4 data used below is
        the result of the cookbook's section 3.4.

        This notebook covers the part of chapter 3 that changes the optimization
        problem: section 3.3.3, long-short portfolios. Once $\mathbf{1}^\top x = 1$
        no longer pins down the portfolio's size, the cookbook bounds it in other ways:

        | Cookbook 3.3.3 | Constraint | moFinOpt |
        |---|---|---|
        | gross exposure | $\lVert x\rVert_1 \le L$ | `MaxLeverage(L)` |
        | margins (Reg T: $m_i = \tfrac12$) | $\sum_i m_i \lvert x_i\rvert \le 1$ | `MaxLeverage(1, margins=m)` |
        | 130/30 | $\mathbf{1}^\top x = 1,\ \lVert x\rVert_1 \le 1.6$ | `FullyInvested()`, `MaxLeverage(1.6)` |
        | dollar neutral | $\mathbf{1}^\top x = 0$ | `CashNeutral()` |
        | factor neutral | $\beta^\top x = 0$ | `factor_model.exposure_bounds({"market": (0, 0)})` |

        Every problem below maximises expected return under a 35% volatility limit,
        high enough that the leverage limits bind.
        """
    )


@app.cell
def models():
    """The sample covariance, and the single-factor model of section 5.5.1 for beta-neutrality."""
    sample = risk.SampleCovariance(SIGMA, assets=ASSETS)
    single_factor = risk.FactorRiskModel(
        MARKET_LOADING[:, None], [[1.0]], SPECIFIC_VOL**2, assets=ASSETS, factors=["market"]
    )
    return sample, single_factor


@app.cell
def long_short_table(sample, single_factor):
    """Each long-short construction of section 3.3.3."""
    _margins = dict.fromkeys(ASSETS, 0.5) | {"S5": 1.0}  # S5, the most volatile, needs full margin
    _cases = {
        "130/30: budget, ||x||_1 <= 1.6": (sample, [constraint.FullyInvested(), constraint.MaxLeverage(1.6)]),
        "Reg T: budget, ||x||_1 <= 2": (sample, [constraint.FullyInvested(), constraint.MaxLeverage(2.0)]),
        "Reg T as margins of 1/2": (
            sample,
            [constraint.FullyInvested(), constraint.MaxLeverage(1.0, margins=dict.fromkeys(ASSETS, 0.5))],
        ),
        "margins, S5 at 100%": (sample, [constraint.FullyInvested(), constraint.MaxLeverage(1.0, margins=_margins)]),
        "dollar neutral, ||x||_1 <= 2": (sample, [constraint.CashNeutral(), constraint.MaxLeverage(2.0)]),
        "beta neutral, ||x||_1 <= 2": (
            single_factor,
            [constraint.MaxLeverage(2.0), single_factor.exposure_bounds({"market": (0.0, 0.0)})],
        ),
    }
    _rows = {}
    for _name, (_model, _constraints) in _cases.items():
        _result = optimize(_model, objective.MaximizeReturn(MU), [*_constraints, _model.max_volatility(0.35)])
        _rows[_name] = {
            "return": _result.expected_return,
            "volatility": _result.volatility,
            "net": _result.net_exposure,
            "gross": _result.gross_leverage,
            "beta": float(MARKET_LOADING @ np.array(list(_result.weights.values()))),
            **_result.weights,
        }
    long_short = pd.DataFrame(_rows).T
    assert np.allclose(long_short.iloc[1], long_short.iloc[2], atol=1e-4), "Reg T forms disagree"
    mo.vstack(
        [
            long_short.round(3) + 0.0,
            mo.md(
                r"""
                `MaxLeverage(2)` and `MaxLeverage(1, margins=0.5)` are the same
                constraint, and they give the same portfolio. Charging `S5` the full
                margin makes it more expensive to hold, so the book holds less of it.
                The beta-neutral book hedges the market with its own short positions,
                so its net exposure is not zero. Its "beta" column is
                $\beta^\top x$ with $\beta$ the market loading of section 5.5.1.
                """
            ),
        ]
    )
    return


@app.cell
def zero_or_full_intro():
    """The cookbook's remark on the quadratic cone."""
    mo.md(
        r"""
        ## Zero or full leverage

        Section 3.3.3 ends with a remark. If $x = 0$ is feasible and risk enters as a
        volatility through a quadratic cone, the optimum is either $x = 0$ or a
        portfolio at the leverage limit. Nothing in between is ever optimal
        (cookbook, section 13.3). A dollar-neutral book with the volatility penalty
        `objective.MeanVolatility` shows this. Both terms of the objective scale with
        $x$, so scaling the book up is either always worth it or never worth it.
        `objective.MeanVariance` penalises variance instead, which grows with the
        square of the size, so it settles in between.
        """
    )


@app.cell
def zero_or_full(sample):
    """Sweep the penalty: MeanVolatility jumps from full leverage to zero, MeanVariance does not."""
    _book = [constraint.CashNeutral(), constraint.MaxLeverage(2.0)]
    _rows = []
    for _delta in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        _vol = optimize(sample, objective.MeanVolatility(MU, _delta), _book)
        _var = optimize(sample, objective.MeanVariance(MU, 4 * _delta), _book)
        _rows.append(
            {
                "delta": _delta,
                "MeanVolatility(delta): gross": _vol.gross_leverage,
                "MeanVariance(4 delta): gross": _var.gross_leverage,
            }
        )
    zero_or_full_table = pd.DataFrame(_rows).set_index("delta")
    assert all(min(abs(_g), abs(_g - 2.0)) < 1e-3 for _g in zero_or_full_table["MeanVolatility(delta): gross"]), (
        "MeanVolatility left the ends"
    )
    zero_or_full_table.round(3) + 0.0
    return


if __name__ == "__main__":
    app.run()
