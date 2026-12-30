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
    import itertools

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.io as pio

    from mofinopt import constraint, objective, optimize, risk, risk_budgeting

    # Series colours for every notebook (#286): each has a contrast of at least 3:1 on Plotly's
    # background, and neighbours stay distinct for colour-blind readers in this order.
    PALETTE = ["#257de0", "#c9510c", "#00806a", "#946200", "#c2417c", "#0a7d1c", "#6a4ce2", "#c9302f"]
    PALETTE += ["#d21ef0", "#693c78"]
    pio.templates["mofinopt"] = go.layout.Template(layout={"colorway": PALETTE})
    pio.templates.default = "plotly+mofinopt"

    # Cookbook, section 2.4: covariance of yearly returns of eight US stocks, estimated
    # from weekly prices as in section 3.4.2. Section 9.4 uses data collected the same way.
    ASSETS = [f"S{i}" for i in range(1, 9)]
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
        # Portfolio Cookbook, chapter 9: risk budgeting

        This notebook works through chapter 9 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/risk_parity.html)
        with moFinOpt. A risk budgeting portfolio fixes how much of the risk each asset
        carries, not how much capital. With equal budgets it is the risk parity
        portfolio.

        The example of section 9.4 takes its covariance from the data collection of
        section 3.4.2. The cookbook doesn't print that matrix in chapter 9, so this
        notebook uses the covariance of its section 2.4, which comes from the same
        procedure. Section 9.4 shows its results only as figures (9.1 and 9.2) and prints
        no numbers, so there is nothing to compare digit by digit. Instead the notebook
        asserts the property that defines the portfolio: its risk contributions equal
        the budgets.
        """
    )


@app.cell
def risk_model():
    """The covariance as a risk model; it fixes the asset order."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    pd.DataFrame({"volatility": dict(zip(ASSETS, np.sqrt(np.diag(SIGMA)), strict=True))}).T.round(4)
    return (model,)


@app.cell
def contributions_intro():
    """Section 9.1."""
    mo.md(
        r"""
        ## 9.1 Risk contributions

        The portfolio volatility $\sigma(x) = \sqrt{x^\top\Sigma x}$ is homogeneous of
        degree one, so Euler's theorem splits it into one contribution per asset:

        $$
        \sigma(x) = \sum_i x_i \frac{\partial \sigma}{\partial x_i}
        = \sum_i \frac{x_i (\Sigma x)_i}{\sigma(x)}.
        $$

        `model.risk_contributions(w)` returns these terms. Equal weights don't give
        equal contributions: the more volatile and more correlated stocks (`S5`, `S6`,
        `S7`) carry more than their eighth of the risk.
        """
    )


@app.cell
def equal_weight_contributions(model):
    """Risk contributions of the equally weighted portfolio."""
    equal = dict.fromkeys(ASSETS, 1 / len(ASSETS))
    _rc = model.risk_contributions(equal)
    assert abs(sum(_rc.values()) - model.volatility(equal)) < 1e-12
    pd.DataFrame(
        {
            "weight": equal,
            "risk contribution": _rc,
            "share of risk": {_a: _rc[_a] / model.volatility(equal) for _a in ASSETS},
        }
    ).T.round(4)
    return (equal,)


@app.cell
def parity_intro():
    """Sections 9.2, 9.3.2 and 9.4."""
    mo.md(
        r"""
        ## 9.4 The risk parity portfolio

        The budgets $b_i > 0$ ask for $x_i (\Sigma x)_i = b_i$, up to a common scale
        (9.4). Section 9.3.2 finds that point as the minimiser of a convex problem,

        $$
        \min_x \; \tfrac12 x^\top\Sigma x - c\, b^\top \log(z \circ x),
        $$

        whose optimality conditions are the budget equations. It is a rotated quadratic
        cone for the variance and one exponential cone per asset for the logarithm
        (9.8). The cookbook's example takes $b = \mathbf{1}/N$, the positive orthant
        $z = \mathbf{1}$ and $c = 1$, and rescales the solution to
        $\sum_i |x_i| = 1$.

        In moFinOpt that is one call:

        ```python
        parity = risk_budgeting(model)
        ```

        Without `budgets` it uses equal budgets, and without `signs` it is long-only
        with weights summing to one. A few Newton steps after the solve make the
        contributions match to about machine precision, which the cell asserts.
        """
    )


@app.cell
def parity(model):
    """Risk parity, checked against its defining property."""
    parity = risk_budgeting(model)
    _rc = np.array(list(model.risk_contributions(parity.weights).values()))
    _w = np.array(list(parity.weights.values()))
    assert np.all(_w > 0), _w
    assert abs(_w.sum() - 1) < 1e-12, _w.sum()
    assert np.max(np.abs(_rc - parity.volatility / len(ASSETS))) < 1e-12, _rc
    pd.DataFrame(
        {"weight": parity.weights, "share of risk": dict(zip(ASSETS, _rc / parity.volatility, strict=True))}
    ).T.round(4)
    return (parity,)


@app.cell
def comparison_intro():
    """Equal weights, risk parity and minimum variance."""
    mo.md(
        r"""
        ## Equal weights, risk parity and minimum variance

        Section 9.2 places risk parity between two simpler portfolios. Equal weights
        spread the capital evenly; the long-only minimum-variance portfolio equalises
        the *marginal* risk $(\Sigma x)_i$ of the assets it holds. Risk parity spreads
        the risk evenly. Its volatility always lies between the other two (Maillard,
        Roncalli and Teïletche, 2010), which the cell asserts. The cookbook's figures
        9.1 and 9.2 show the weights and contributions of its own run; the charts below
        are the same views for this data.
        """
    )


@app.cell
def comparison(equal, model, parity):
    """Weights, volatility and risk shares of the three portfolios."""
    _min_var = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested(), constraint.LongOnly()])
    _portfolios = {"equal weights": equal, "risk parity": parity.weights, "minimum variance": _min_var.weights}
    _vol = {_name: model.volatility(_w) for _name, _w in _portfolios.items()}
    assert _vol["minimum variance"] < _vol["risk parity"] < _vol["equal weights"], _vol
    _shares = {
        _name: {_a: _c / _vol[_name] for _a, _c in model.risk_contributions(_w).items()}
        for _name, _w in _portfolios.items()
    }

    fig_weights = go.Figure()
    fig_risk = go.Figure()
    for _name, _w in _portfolios.items():
        fig_weights.add_bar(x=ASSETS, y=list(_w.values()), name=_name)
        fig_risk.add_bar(x=ASSETS, y=list(_shares[_name].values()), name=_name)
    fig_weights.update_layout(title="Weights (cf. Fig. 9.1)", yaxis_title="weight", barmode="group", height=360)
    fig_risk.update_layout(
        title="Share of the volatility (cf. Fig. 9.2)",
        yaxis_title="risk contribution / volatility",
        barmode="group",
        height=360,
    )
    # Adding 0.0 turns the solver's -0.0 into 0.0.
    _table = (
        pd.DataFrame({_name: {"volatility": _vol[_name], **_w} for _name, _w in _portfolios.items()}).T.round(4) + 0.0
    )
    mo.vstack([_table, fig_weights, fig_risk])
    return


@app.cell
def budgets_intro():
    """Unequal budgets."""
    mo.md(
        r"""
        ## Unequal budgets

        Any positive budgets work the same way; only their proportions matter. Here
        the first four stocks get twice the risk budget of the last four, so they
        carry two thirds of the risk.
        """
    )


@app.cell
def budgets(model):
    """Risk budgeting with budgets 2:1, checked against the budgets."""
    _budgets = dict(zip(ASSETS, [2, 2, 2, 2, 1, 1, 1, 1], strict=True))
    budgeted = risk_budgeting(model, _budgets)
    _share = {_a: _c / budgeted.volatility for _a, _c in model.risk_contributions(budgeted.weights).items()}
    _target = {_a: _b / sum(_budgets.values()) for _a, _b in _budgets.items()}
    assert max(abs(_share[_a] - _target[_a]) for _a in ASSETS) < 1e-12, _share
    pd.DataFrame({"weight": budgeted.weights, "share of risk": _share, "budget": _target}).T.round(4)
    return


@app.cell
def long_short_intro():
    """Section 9.3.2 in another orthant."""
    mo.md(
        r"""
        ## Long-short risk budgeting

        With short positions the logarithm needs a sign per asset: $z_i = \pm 1$ fixes
        the orthant $z_i x_i > 0$ (9.8), and each orthant has its own solution. Each
        contribution $x_i (\Sigma x)_i$ is still positive and equal to its budget, also
        for the short positions. `signs=` takes the $z$ vector, and the result is
        scaled to gross exposure $\sum_i |x_i| = 1$ as in the cookbook's example.
        Below, `S5` and `S7` are short.
        """
    )


@app.cell
def long_short(model):
    """Risk parity with S5 and S7 short."""
    _signs = dict(zip(ASSETS, [1, 1, 1, 1, -1, 1, -1, 1], strict=True))
    long_short = risk_budgeting(model, signs=_signs)
    _rc = np.array(list(model.risk_contributions(long_short.weights).values()))
    assert all(np.sign(long_short.weights[_a]) == _signs[_a] for _a in ASSETS), long_short.weights
    assert abs(long_short.gross_leverage - 1) < 1e-12, long_short.gross_leverage
    assert np.max(np.abs(_rc - long_short.volatility / len(ASSETS))) < 1e-12, _rc
    (
        pd.DataFrame(
            {
                "weight": long_short.weights,
                "share of risk": dict(zip(ASSETS, _rc / long_short.volatility, strict=True)),
            }
        ).T.round(4)
        + 0.0
    )
    return


@app.cell
def auto_intro():
    """Section 9.3.3."""
    mo.md(
        r"""
        ## 9.3.3 Choosing the orthant

        Section 9.3.3 lets binary variables choose the signs: split
        $x = x^+ - x^-$, allow only one side per asset through big-M constraints (9.9),
        and take the logarithm of $x^+ + x^-$. That is `signs="auto"`. The first asset
        is held long, since $x$ and $-x$ have the same contributions.

        All orthant solutions have the same variance before rescaling,
        $x^\top\Sigma x = \sum_i b_i$, so the objective picks the orthant with the
        largest $\sum_i b_i \log|x_i|$ at that variance. With $N = 8$ and the first sign
        fixed there are only $2^7 = 128$ orthants, so the cell below also solves each of
        them and checks that the mixed-integer problem found the best one. The cookbook
        warns that this search can take long for many assets.
        """
    )


@app.cell
def auto(model):
    """signs="auto" against an enumeration of all 128 orthants."""
    chosen = risk_budgeting(model, signs="auto")

    def _log_score(weights):
        """Sum of b_i log|x_i| with equal budgets, after scaling to unit variance."""
        _x = np.array(list(weights.values()))
        _x = _x / np.sqrt(_x @ SIGMA @ _x)
        return np.mean(np.log(np.abs(_x)))

    _rows = []
    for _tail in itertools.product([1, -1], repeat=len(ASSETS) - 1):
        _signs = (1, *_tail)
        _result = risk_budgeting(model, signs=list(_signs))
        _rows.append(
            {
                "short": ", ".join(_a for _a, _s in zip(ASSETS, _signs, strict=True) if _s < 0) or "none",
                "volatility": _result.volatility,
                "score": _log_score(_result.weights),
            }
        )
    orthants = pd.DataFrame(_rows).sort_values("score", ascending=False, ignore_index=True)
    assert _log_score(chosen.weights) > orthants["score"].iloc[0] - 1e-6, (_log_score(chosen.weights), orthants.head())
    mo.vstack(
        [
            mo.md(
                f"""
                `signs="auto"` holds {sum(_w < 0 for _w in chosen.weights.values())} short
                positions; its score $\\sum_i b_i \\log|x_i|$ is
                {_log_score(chosen.weights):.4f}, the best of the 128 orthants. The table lists
                the five best orthants (weights scaled to gross exposure one).
                """
            ),
            pd.DataFrame({'signs="auto"': chosen.weights}).T.round(4) + 0.0,
            orthants.head().round(4),
        ]
    )
    return


@app.cell
def outro():
    """What this notebook leaves out."""
    mo.md(
        r"""
        ## Notes

        - Section 9.3.1's formulation with quadratic and power cones is not covered. It
          solves the same budget equations, and its asset groups give every member the
          same per-asset budget, which `budgets` already expresses.
        - `risk_budgeting` is a function of its own, not an objective for `optimize`:
          the cookbook notes that adding constraints breaks the budget equations.
        - The cookbook's figures 9.1 and 9.2 come from its own price download, so the
          charts here show the same quantities without reproducing its numbers.
        """
    )


if __name__ == "__main__":
    app.run()
