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

    from mofinopt import constraint, multiperiod, objective, optimize, risk

    # Cookbook, section 2.4: expected returns and covariance of eight US stocks.
    ASSETS = [f"S{i}" for i in range(1, 9)]
    MU = np.array([0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838])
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
    PERIODS = 6
    # The forecast rotates: the section 2.4 means at t = 0, their reverse (S1 <-> S8, ...) at the end.
    MUS = [MU + t / (PERIODS - 1) * (MU[::-1] - MU) for t in range(PERIODS)]
    DELTA = 2.0  # eq. 11.8: delta x' Sigma x, i.e. MeanVariance(mu, 2 * delta)
    LINEAR = 0.005  # a: proportional cost per unit traded
    IMPACT = 0.05  # b: market impact b |trade|^(3/2)
    START = np.full(len(ASSETS), 1 / len(ASSETS))  # current holdings: equal weights


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 11: multi-period optimization

        A single-period optimiser trades today as if tomorrow did not exist. When
        trading costs money and the forecast changes over time, it pays to plan:
        trade early towards where the portfolio will need to be, and spread large
        trades out so that the market impact stays small. Chapter 11 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/multiperiod.html)
        plans all periods in one problem. Its simplified model (eq. 11.5), with the
        costs charged in the objective, is

        $$
        \max_{x_1, \dots, x_T} \sum_{t=1}^T \Big( \mu_t^\top x_t - \delta_t x_t^\top \Sigma_t x_t
        - \sum_i a_{t,i} \lvert x_{t,i} - x_{t-1,i} \rvert
        - \sum_i b_{t,i} \lvert x_{t,i} - x_{t-1,i} \rvert^{3/2} \Big),
        \quad \mathbf{1}^\top x_t = 1,\ x_t \ge 0,
        $$

        with $x_0$ the current holdings. That is the example of section 11.3 (eq.
        11.8). Section 11.2 adds a terminal condition $x_T = x_\text{target}$ (eq.
        11.6). In moFinOpt each period is a `multiperiod.Period`:

        | Cookbook 11 | moFinOpt |
        |---|---|
        | one period, eq. 11.8 | `MeanVariance(mu_t, 2 * delta) - TradingCost(a) - MarketImpact(b)` |
        | the plan, eq. 11.5 | `multiperiod.optimize(periods, initial_weights=x0)` |
        | terminal portfolio, eq. 11.6 | `multiperiod.optimize(..., terminal_weights=target)` |

        Costs in period $t$ are measured on $x_t - x_{t-1}$, which is what couples the
        periods. The chapter prints no data and no results. Below, the section 2.4
        data is used with a forecast that rotates over six periods: at $t = 0$ the
        expected returns are those of section 2.4, and by the last period each asset
        has the return of its mirror image (S1 that of S8, and so on). The notebook
        checks properties the plan must have instead of printed numbers.
        """
    )


@app.cell
def helpers():
    """The model, the per-period objective of eq. 11.8, and the plan's value."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    book = [constraint.FullyInvested(), constraint.LongOnly()]

    def goal(mu, linear=LINEAR, impact=IMPACT):
        """One period of eq. 11.8; a zero cost is left out."""
        _goal = objective.MeanVariance(dict(zip(ASSETS, mu, strict=True)), 2 * DELTA)
        if linear:
            _goal = _goal - objective.TradingCost(linear)
        if impact:
            _goal = _goal - objective.MarketImpact(impact)
        return _goal

    def vector(result):
        """A result's weights in asset order."""
        return np.array([result.weights[a] for a in ASSETS])

    def plan(linear=LINEAR, impact=IMPACT, terminal=None):
        """The weights of every period of the plan (eq. 11.5, with eq. 11.6 if ``terminal``)."""
        _periods = [multiperiod.Period(model, goal(mu, linear, impact), book) for mu in MUS]
        _plan = multiperiod.optimize(
            _periods,
            initial_weights=dict(zip(ASSETS, START, strict=True)),
            terminal_weights=None if terminal is None else dict(zip(ASSETS, terminal, strict=True)),
        )
        return [vector(_result) for _result in _plan.periods]

    def myopic(linear=LINEAR, impact=IMPACT):
        """One period at a time: each optimum pays its costs from the last one, but ignores the future."""
        _held, _path = START, []
        for _mu in MUS:
            _result = optimize(
                model, goal(_mu, linear, impact), book, initial_weights=dict(zip(ASSETS, _held, strict=True))
            )
            _held = vector(_result)
            _path.append(_held)
        return _path

    def trades(path):
        """The turnover of every period, measured from the period before."""
        return [float(np.abs(x - y).sum()) for x, y in zip(path, [START, *path[:-1]], strict=True)]

    def value(path, linear=LINEAR, impact=IMPACT):
        """The objective of eq. 11.8 summed over the periods, evaluated directly."""
        _total = 0.0
        for _mu, _x, _y in zip(MUS, path, [START, *path[:-1]], strict=True):
            _d = np.abs(_x - _y)
            _total += _mu @ _x - DELTA * _x @ SIGMA @ _x - linear * _d.sum() - impact * (_d**1.5).sum()
        return float(_total)

    return book, model, myopic, plan, trades, value, vector, goal


@app.cell
def planned_vs_myopic_intro():
    """Explain the first comparison."""
    mo.md(
        r"""
        ## Planning against trading one period at a time

        The plan solves all six periods at once. The myopic investor solves one period
        at a time: each portfolio pays its costs from the one before, but nothing looks
        ahead. The myopic path is a feasible plan, so the plan's total objective can
        only be higher. The plan trades earlier, moving into S3 and S4 before the
        forecast favours them most, and it leaves less to trade at the end.
        """
    )


@app.cell
def planned_vs_myopic(myopic, plan, trades, value):
    """Weights, turnover and total value of the plan and of the myopic path."""
    planned, greedy = plan(), myopic()
    _rows = {}
    for _name, _path in {"plan": planned, "myopic": greedy}.items():
        for _t, (_x, _turnover) in enumerate(zip(_path, trades(_path), strict=True), start=1):
            _rows[(_name, _t)] = {**dict(zip(ASSETS, _x, strict=True)), "turnover": _turnover}
    paths = pd.DataFrame(_rows).T
    totals = pd.Series({"plan": value(planned), "myopic": value(greedy)}, name="objective (eq. 11.8, summed)")
    assert totals["plan"] >= totals["myopic"] - 1e-8, "the plan is worse than trading myopically"
    assert totals["plan"] - totals["myopic"] > 0.01, "planning should pay here"
    _early = [float(x[2:4].sum() - y[2:4].sum()) for x, y in zip(planned[:-1], greedy[:-1], strict=True)]
    assert min(_early) > 0.0, "the plan should hold more of S3 and S4 than the myopic path before the end"
    mo.vstack([paths.round(3) + 0.0, totals.round(4).to_frame()])
    return


@app.cell
def no_costs_intro():
    """Explain the decoupling check."""
    mo.md(
        r"""
        ## Without costs the periods decouple

        The costs are the only link between the periods. Without them, the plan is
        just each period's own mean-variance optimum, which `mofinopt.optimize` finds
        on its own. A one-period plan is `mofinopt.optimize` too.
        """
    )


@app.cell
def no_costs(book, goal, model, plan, vector):
    """With zero costs every period of the plan is the single-period optimum."""
    _plan = plan(linear=0.0, impact=0.0)
    _single = [vector(optimize(model, goal(mu, 0.0, 0.0), book)) for mu in MUS]
    _gap = max(float(np.abs(x - y).max()) for x, y in zip(_plan, _single, strict=True))
    assert _gap < 1e-3, f"zero-cost plan differs from the single-period optima by {_gap}"
    _one = multiperiod.optimize(
        [multiperiod.Period(model, goal(MUS[0]), book)], initial_weights=dict(zip(ASSETS, START, strict=True))
    )
    _direct = optimize(model, goal(MUS[0]), book, initial_weights=dict(zip(ASSETS, START, strict=True)))
    assert np.allclose(vector(_one.first), vector(_direct), atol=1e-6), "a one-period plan is not optimize"
    mo.md(f"Largest weight difference between the zero-cost plan and the single-period optima: {_gap:.1e}.")
    return


@app.cell
def cost_sweep_intro():
    """Explain the cost sweep."""
    mo.md(
        r"""
        ## Costs damp trading

        Scaling both costs up makes every trade dearer, so the plan follows the
        rotating forecast less closely and trades less in total.
        """
    )


@app.cell
def cost_sweep(plan, trades):
    """Total turnover of the plan as both costs scale together."""
    _rows = []
    for _scale in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        _path = plan(linear=_scale * LINEAR, impact=_scale * IMPACT)
        _rows.append(
            {"cost scale": _scale, "total turnover": sum(trades(_path)), "S3 + S4 at the end": _path[-1][2:4].sum()}
        )
    sweep = pd.DataFrame(_rows).set_index("cost scale")
    _turnover = sweep["total turnover"].to_numpy()
    assert np.all(np.diff(_turnover) <= 1e-6), "turnover should fall as costs rise"
    assert _turnover[-1] < 0.6 * _turnover[0], "higher costs should cut turnover substantially"
    sweep.round(3) + 0.0
    return


@app.cell
def terminal_intro():
    """Explain the terminal portfolio."""
    mo.md(
        r"""
        ## A terminal portfolio (eq. 11.6)

        Section 11.2 fixes the last portfolio, say to a benchmark or to the holdings an
        investor must hand over. Here the plan must end where it started, at equal
        weights. With little market impact it follows the forecast and jumps back in
        the last period. Market impact grows faster than the trade, so with more of it
        the plan spreads the way back over every period and strays less on the way.
        """
    )


@app.cell
def terminal(plan, trades, value):
    """Ending at equal weights, under light and heavy market impact."""
    _rows = {}
    for _impact in [IMPACT, 10 * IMPACT]:
        _free = plan(impact=_impact)
        _path = plan(impact=_impact, terminal=START)
        assert np.allclose(_path[-1], START, atol=1e-7), "the plan does not end at the terminal portfolio"
        assert value(_path, impact=_impact) <= value(_free, impact=_impact) + 1e-8, "the terminal condition is free"
        _rows[f"impact b = {_impact:g}"] = dict(
            zip([f"t = {t}" for t in range(1, PERIODS + 1)], trades(_path), strict=True)
        )
    turnover_by_period = pd.DataFrame(_rows).T
    _light, _heavy = turnover_by_period.to_numpy()
    assert _light[-1] > 2 * _light[-2], "with light impact the way back should come at the end"
    assert _heavy.min() > 0.05, "with heavy impact every period should trade"
    assert _heavy.max() < _light.max() / 2, "heavy impact should spread the trades"
    mo.vstack([mo.md("Turnover per period, ending at equal weights:"), turnover_by_period.round(3) + 0.0])
    return


@app.cell
def not_covered():
    """What the notebook leaves out, and why."""
    mo.md(
        r"""
        ## Not covered

        Costs are charged in the objective here, which is the cookbook's simplification
        in section 11.1.4. Paying them out of the budget period by period (moFinOpt's
        `SelfFinancing`), the exact non-convex wealth dynamics of eq. 11.4 and the
        post-trade cash correction of section 11.1.3 are not covered; see the
        [MOSEK guide](../guide.md).
        """
    )


if __name__ == "__main__":
    app.run()
