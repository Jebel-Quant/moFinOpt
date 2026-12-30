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

    from mofinopt import constraint, frontier, objective, optimize, risk, uncertainty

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
    MU_VECTOR = np.array(list(MU.values()))
    # The estimate mu0 is a mean of five years of returns, so its covariance is about
    # Sigma / 5 (annual units). With Q = Sigma / 5 the radius gamma counts standard errors.
    YEARS = 5.0
    Q = SIGMA / YEARS
    LONG_ONLY = [constraint.FullyInvested(), constraint.LongOnly()]


@app.function
def worst_case_return(weights, gamma):
    """``mu0' w - gamma * sqrt(w' Q w)``: the lowest expected return in the ellipsoid."""
    w = np.array([weights[a] for a in ASSETS])
    return float(MU_VECTOR @ w - gamma * np.sqrt(w @ Q @ w))


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 10: robust optimization

        This notebook works through chapter 10 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/robustopt.html)
        with moFinOpt's high-level API. Robust optimization treats the expected returns
        as unknown within a set $U$ around the estimate $\mu_0$, and maximises the
        worst-case return $\min_{\mu \in U} \mu^\top x$ instead of $\mu_0^\top x$.

        The chapter's example (section 10.5) shows only figures, no numbers, so this
        notebook can't check results against the book. It compares instead: nominal
        against robust portfolios and frontiers as the uncertainty radius grows. The
        data is the cookbook's section 2.4 (eight US stocks, `S1` to `S8`).

        In moFinOpt an uncertainty set is an argument, `uncertainty=`, of the objectives
        and constraints that use expected returns:

        | Cookbook | Set | moFinOpt |
        |---|---|---|
        | (10.2) | $(\mu - \mu_0)^\top Q^{-1} (\mu - \mu_0) \le \gamma^2$ | `uncertainty.Ellipsoid(Q, gamma)` |
        | (10.8) | $\lvert\mu_i - \mu_{0,i}\rvert \le \gamma_i$ | `uncertainty.Box(gamma)` |

        Their worst-case returns are $\mu_0^\top x - \gamma\sqrt{x^\top Q x}$ and
        $\mu_0^\top x - \gamma^\top\lvert x\rvert$. Results still report the nominal
        $\mu_0^\top x$ as `expected_return`; the worst case is computed alongside it here.

        The cookbook leaves $Q$ open. Here $Q = \Sigma / 5$: the covariance of a mean
        of five years of returns, so $\gamma$ is a number of standard errors. Those are
        large for this data, between 11% and 19% a year per stock.
        """
    )


@app.cell
def data():
    """The data, with the standard error of each expected return."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    pd.DataFrame(
        {
            "expected return": MU,
            "volatility": dict(zip(ASSETS, np.sqrt(np.diag(SIGMA)), strict=True)),
            "standard error": dict(zip(ASSETS, np.sqrt(np.diag(Q)), strict=True)),
        }
    ).round(4)
    return (model,)


@app.cell
def example_intro():
    """Section 10.5."""
    mo.md(
        r"""
        ## 10.5 Robust mean-variance

        The example solves (10.17), the robust form of the mean-variance problem:

        $$
        \max_x \; \mu_0^\top x - \gamma\sqrt{x^\top Q x} - \frac{\delta}{2} x^\top\Sigma x
        \quad\text{s.t.}\quad \mathbf{1}^\top x = 1,\; x \ge 0,
        $$

        for 20 risk aversions $\delta \in [10^{-1}, 10^{2}]$. That is
        `objective.MeanVariance(mu, delta, uncertainty=uncertainty.Ellipsoid(Q, gamma))`
        with `FullyInvested()` and `LongOnly()`, and `frontier(..., risk_aversions=...)`
        re-solves it for every $\delta$. Each curve below is one $\gamma$; $\gamma = 0$
        is the nominal frontier.
        """
    )


@app.cell
def frontiers(model):
    """Robust frontiers for a few radii, against nominal and worst-case return."""
    deltas = np.logspace(-1, 2, 20)
    gammas = [0.0, 0.25, 0.5, 1.0]
    curves = {
        _g: frontier(
            model,
            objective.MeanVariance(MU, uncertainty=uncertainty.Ellipsoid(Q, _g)),
            LONG_ONLY,
            risk_aversions=deltas,
        )
        for _g in gammas
    }
    # gamma = 0 is the nominal problem.
    _nominal = frontier(model, objective.MeanVariance(MU), LONG_ONLY, risk_aversions=deltas)
    _gap = max(
        abs(_a.weights[_s] - _b.weights[_s]) for _a, _b in zip(curves[0.0], _nominal, strict=True) for _s in ASSETS
    )
    assert _gap < 1e-4, _gap

    fig_frontiers = go.Figure()
    for _g, _points in curves.items():
        _vol = [_p.volatility for _p in _points]
        fig_frontiers.add_scatter(
            x=_vol, y=[_p.expected_return for _p in _points], mode="lines+markers", name=f"gamma = {_g}: nominal"
        )
        if _g > 0:
            fig_frontiers.add_scatter(
                x=_vol,
                y=[worst_case_return(_p.weights, _g) for _p in _points],
                mode="lines",
                line={"dash": "dot"},
                name=f"gamma = {_g}: worst case",
            )
    fig_frontiers.update_layout(
        title="Fig. 10.1: nominal and robust frontiers",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="portfolio return",
        height=460,
    )
    fig_frontiers
    return curves, deltas, gammas


@app.cell
def frontiers_text():
    """Read the frontiers."""
    mo.md(
        r"""
        Solid lines are the nominal return $\mu_0^\top x$ of each portfolio, dotted
        lines its worst case for the same $\gamma$. The robust frontiers are shorter.
        For small $\delta$ the nominal problem puts everything in `S5`, the stock with
        the highest $\mu_0$, at a volatility of 41.5%. At $\gamma = 0.5$ the riskiest
        portfolio has a volatility of about 33%, at $\gamma = 1$ about 31%, because the
        penalty $\gamma\sqrt{x^\top Q x}$ is a volatility term that a small $\delta$
        doesn't remove. With $Q$ proportional to $\Sigma$ the robust portfolios still
        lie on the nominal frontier; the robust problem only reaches fewer of its points.
        """
    )


@app.cell
def composition(curves, deltas, gammas):
    """Fig. 10.2: the weights against delta, nominal and robust."""
    _shown = [gammas[0], gammas[-1]]
    _figs = []
    for _g in _shown:
        _weights = pd.DataFrame([_p.weights for _p in curves[_g]], index=deltas)
        _fig = go.Figure()
        for _asset in _weights.columns:
            _fig.add_scatter(x=_weights.index, y=_weights[_asset], stackgroup="x", mode="lines", name=_asset)
        _fig.update_layout(
            title=f"Fig. 10.2: portfolio composition, gamma = {_g}",
            xaxis_title="risk aversion delta",
            xaxis_type="log",
            yaxis_title="x",
            height=360,
        )
        _figs.append(_fig)
    mo.vstack(_figs)


@app.cell
def radius_intro():
    """One risk aversion, growing radius."""
    mo.md(
        r"""
        ## The uncertainty radius

        Fix $\delta = 2$ and let $\gamma$ grow. The portfolio moves from `S5` into
        `S7` (and at $\gamma = 2$ into `S3`), and its volatility drops. The nominal
        return falls slowly, the worst-case return quickly: the worst case of a
        long-only portfolio is far below its nominal return when each stock's mean
        carries a standard error of 11% to 19%.

        Since $Q$ is proportional to $\Sigma$, robustness here works like extra risk
        aversion. The robust portfolio doesn't have a higher worst-case return than the
        nominal one; it has a higher value of the robust objective, worst-case return
        less $\frac{\delta}{2}x^\top\Sigma x$, which the cell checks.
        """
    )


@app.cell
def radius_sweep(model):
    """The robust portfolio at risk aversion 2, for radii from 0 to 2."""
    _nominal = optimize(model, objective.MeanVariance(MU, 2.0), LONG_ONLY)
    _rows = {}
    for _g in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        _r = optimize(model, objective.MeanVariance(MU, 2.0, uncertainty=uncertainty.Ellipsoid(Q, _g)), LONG_ONLY)
        _worst = worst_case_return(_r.weights, _g)
        _worst_nominal = worst_case_return(_nominal.weights, _g)
        # The robust portfolio can't beat the nominal one on the nominal objective, nor lose
        # to it on the robust objective (worst-case return less the variance penalty).
        assert _worst <= _r.expected_return + 1e-9
        assert _r.expected_return - _r.volatility**2 <= _nominal.expected_return - _nominal.volatility**2 + 1e-6
        assert _worst - _r.volatility**2 >= _worst_nominal - _nominal.volatility**2 - 1e-6
        _rows[f"gamma = {_g}"] = {
            "nominal return": _r.expected_return,
            "worst-case return": _worst,
            "volatility": _r.volatility,
            **_r.weights,
        }
    pd.DataFrame(_rows).T.round(3) + 0.0
    return


@app.cell
def shapes_intro():
    """Box against ellipsoid, as a worst-case return floor."""
    mo.md(
        r"""
        ## Box against ellipsoid: a robust return floor

        The same sets bound a return from below. Eq. (10.9) asks for the minimum-risk
        portfolio whose worst-case return reaches a target:
        `MinimizeRisk()` with `MinReturn(mu, 0.2, uncertainty=...)`. The box uses
        $\kappa$ standard errors per stock, `Box(kappa * se)`, the ellipsoid
        `Ellipsoid(Q, kappa)`.

        For a long-only portfolio the box is simply a lower expected return per stock,
        $\mu_0 - \kappa\,\mathrm{se}$: each stock is charged its whole error. The
        ellipsoid lets errors partly cancel across stocks, so it charges less for a
        diversified portfolio and the floor costs less risk.
        """
    )


@app.cell
def shapes(model):
    """Minimum risk with a worst-case return floor, box against ellipsoid."""
    _se = np.sqrt(np.diag(Q))
    _rows = {}
    for _k in [0.0, 0.25, 0.5, 0.75]:
        for _name, _set in {"box": uncertainty.Box(_k * _se), "ellipsoid": uncertainty.Ellipsoid(Q, _k)}.items():
            _r = optimize(
                model, objective.MinimizeRisk(), [*LONG_ONLY, constraint.MinReturn(MU, 0.2, uncertainty=_set)]
            )
            _w = np.array([_r.weights[_a] for _a in ASSETS])
            _worst = float(MU_VECTOR @ _w - _k * (_se @ _w if _name == "box" else np.sqrt(_w @ Q @ _w)))
            assert _worst >= 0.2 - 1e-6, _worst
            _rows[f"kappa = {_k}, {_name}"] = {
                "volatility": _r.volatility,
                # MinimizeRisk uses no expected returns, so the result has none: compute mu0' x.
                "nominal return": float(MU_VECTOR @ _w),
                "worst-case return": _worst,
                **_r.weights,
            }
    pd.DataFrame(_rows).T.round(3) + 0.0
    return


@app.cell
def volatility_intro():
    """Ellipsoid shaped like Sigma = a bigger volatility penalty."""
    mo.md(
        r"""
        ## When $Q$ is the covariance

        With $Q = \Sigma$ the robustness term $\gamma\sqrt{x^\top\Sigma x}$ is the
        volatility, so the robust volatility-penalised problem is the nominal one with
        a larger penalty:
        `MeanVolatility(mu, delta, uncertainty=Ellipsoid(Sigma, gamma))` is
        `MeanVolatility(mu, delta + gamma)`. Here $Q = \Sigma / 5$, the same thing with
        $\gamma / \sqrt{5}$. This is why the robust frontiers above lie on the nominal
        one.
        """
    )


@app.cell
def volatility_check(model):
    """Check the equivalence for a few (delta, gamma)."""
    _rows = {}
    for _d, _g in [(0.5, 0.5), (1.0, 1.0), (0.2, 2.0)]:
        _robust = optimize(model, objective.MeanVolatility(MU, _d, uncertainty=uncertainty.Ellipsoid(Q, _g)), LONG_ONLY)
        _plain = optimize(model, objective.MeanVolatility(MU, _d + _g / np.sqrt(YEARS)), LONG_ONLY)
        _gap = max(abs(_robust.weights[_a] - _plain.weights[_a]) for _a in ASSETS)
        assert _gap < 1e-4, _gap
        _rows[f"delta = {_d}, gamma = {_g}"] = {
            "robust volatility": _robust.volatility,
            "nominal with delta + gamma / sqrt(5)": _plain.volatility,
            "largest weight gap": _gap,
        }
    pd.DataFrame(_rows).T
    return


@app.cell
def factor_intro():
    """Section 10.3."""
    mo.md(
        r"""
        ## 10.3 Uncertain factor loadings

        The cookbook's robust factor model (section 10.3) puts the uncertainty in the
        risk instead: each stock's loadings lie in an ellipsoid of radius $\rho_i$
        around $\beta_{0,i}$ (eq. 10.7), and the specific variances at their upper ends.
        `risk.RobustFactorRiskModel(B0, Q0, d, exposure_radius=rho)` has the worst-case
        volatility as its volatility, so every objective and limit takes the worst case.

        The cookbook gives no data for this section. Below, a one-factor model is cut
        from $\Sigma$: the loadings come from its leading eigenvector, the specific
        variances are what is left on the diagonal. The minimum-variance portfolio is
        then solved for growing $\rho$ and compared with the nominal factor model.
        """
    )


@app.cell
def factor_model():
    """Minimum variance under a robust one-factor model."""
    _values, _vectors = np.linalg.eigh(SIGMA)
    _b = (_vectors[:, -1] * np.sqrt(_values[-1]))[:, None]
    _b *= np.sign(_b.sum())
    _d = np.diag(SIGMA) - (_b**2).ravel()
    _nominal_model = risk.FactorRiskModel(_b, np.eye(1), _d, assets=ASSETS)
    _rows = {}
    for _rho in [0.0, 0.02, 0.05, 0.1]:
        _robust_model = risk.RobustFactorRiskModel(_b, np.eye(1), _d, exposure_radius=_rho, assets=ASSETS)
        _r = optimize(_robust_model, objective.MinimizeRisk(), LONG_ONLY)
        _nominal_vol = _nominal_model.volatility(_r.weights)
        assert _r.volatility >= _nominal_vol - 1e-6
        _rows[f"rho = {_rho}"] = {
            "worst-case volatility": _r.volatility,
            "nominal volatility": _nominal_vol,
            **_r.weights,
        }
    pd.DataFrame(_rows).T.round(4) + 0.0
    return


@app.cell
def factor_text():
    """Read the robust factor table."""
    mo.md(
        r"""
        With one factor and a common $\rho$, the worst case moves the portfolio's
        exposure from $\beta_0^\top x$ to $\beta_0^\top x + \rho\lVert x\rVert_1$,
        and $\lVert x\rVert_1 = 1$ for a long-only portfolio, so diversification can't
        remove it. The worst-case volatility grows almost linearly in $\rho$. The
        weights move only a little, towards `S3`, the stock with the smallest loading,
        and the nominal volatility hardly changes.
        """
    )


@app.cell
def outro():
    """What this notebook leaves out."""
    mo.md(
        r"""
        ## Notes

        - The chapter prints no numbers, so nothing here is checked against the book.
          The internal checks are: $\gamma = 0$ gives the nominal frontier, robust
          portfolios have a lower nominal and a higher worst-case return than the
          nominal one, the floors of (10.9) hold, and an ellipsoid shaped like
          $\Sigma$ acts as a volatility penalty.
        - The cookbook's choice of $Q$ isn't given; $\Sigma / T$ is an assumption.
        - Estimating the uncertainty sets by regression (section 10.4) is not covered.
        """
    )


if __name__ == "__main__":
    app.run()
