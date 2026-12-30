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
    # Section 7.5: the benchmark is the equally weighted portfolio of the eight stocks.
    BENCHMARK = dict.fromkeys(ASSETS, 1 / len(ASSETS))


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 7: benchmark relative portfolio optimization

        Chapter 7 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/benchmarkrel.html)
        measures a portfolio $x$ against a benchmark $x_{bm}$. What counts is the
        active holding $x_a = x - x_{bm}$, its active return $R_{x_a} = x_a^\top R$
        and the tracking error

        $$
        \sigma_{x_a} = \sqrt{(x - x_{bm})^\top \Sigma\, (x - x_{bm})}.
        $$

        The data is the cookbook's section 2.4 data, the same eight stocks `S1` to
        `S8` as in chapter 2. As in the chapter's example (section 7.5), the benchmark
        is the equally weighted portfolio.

        The chapter prints no numbers, only two figures. So this notebook asserts
        nothing against the cookbook. It shows the results and checks a few
        identities the chapter states, such as the tracking-error decomposition and
        the passive portfolio being the benchmark.
        """
    )


@app.cell
def single_factor_intro():
    """Section 7.2."""
    mo.md(
        r"""
        ## 7.2 Alpha and beta against the benchmark

        The cookbook regresses each stock on the benchmark, $R = \beta R_{x_{bm}} + \theta$,
        with $\mathrm{E}(\theta_i) = \alpha_i$. Its example estimates $\hat\alpha$ and
        $\hat\beta$ from simulated scenarios and does not print them. Here they come
        straight from $\mu$ and $\Sigma$, which is what that regression estimates:

        $$
        \beta = \frac{\Sigma x_{bm}}{x_{bm}^\top \Sigma x_{bm}}, \qquad
        \alpha = \mu - \beta\, \mu^\top x_{bm}.
        $$

        The benchmark then has $\beta^\top x_{bm} = 1$ and $\alpha^\top x_{bm} = 0$, and
        the active return of $x$ is $\alpha^\top x + (\beta^\top x - 1)\, \mu^\top x_{bm}$.
        """
    )


@app.cell
def alpha_beta():
    """Benchmark betas and alphas from mu and Sigma."""
    _bm = np.array(list(BENCHMARK.values()))
    _mu = np.array(list(MU.values()))
    bm_variance = float(_bm @ SIGMA @ _bm)
    bm_return = float(_mu @ _bm)
    beta = dict(zip(ASSETS, SIGMA @ _bm / bm_variance, strict=True))
    alpha = {_a: MU[_a] - beta[_a] * bm_return for _a in ASSETS}
    assert abs(sum(beta[_a] * BENCHMARK[_a] for _a in ASSETS) - 1) < 1e-12
    assert abs(sum(alpha[_a] * BENCHMARK[_a] for _a in ASSETS)) < 1e-12
    mo.vstack(
        [
            pd.DataFrame({"expected return": MU, "beta": beta, "alpha": alpha}).T.round(4),
            mo.md(
                f"Benchmark: expected return {bm_return:.4f}, volatility {np.sqrt(bm_variance):.4f}. "
                "`S5`, `S6` and `S7` have positive alpha; the other five have negative alpha."
            ),
        ]
    )
    return alpha, beta, bm_return, bm_variance


@app.cell
def risk_models(beta, bm_variance):
    """The covariance as a risk model, and the single-factor model on the benchmark."""
    model = risk.SampleCovariance(SIGMA, assets=ASSETS)
    _beta = np.array(list(beta.values()))
    # Sigma_theta = Sigma - beta beta' sigma_bm^2; a factor model keeps only its diagonal.
    sigma_theta = SIGMA - np.outer(_beta, _beta) * bm_variance
    factor_model = risk.FactorRiskModel(
        _beta[:, None], [[bm_variance]], np.diag(sigma_theta), assets=ASSETS, factors=["benchmark"]
    )
    return factor_model, model, sigma_theta


@app.cell
def decomposition_intro():
    """The tracking-error decomposition."""
    mo.md(
        r"""
        The cookbook splits the squared tracking error into a part from the active beta
        $\beta_x - 1$ and the residual risk $\omega_x^2 = \mathrm{Var}(\theta_x)$:

        $$
        \sigma_{x_a}^2 = (\beta_x - 1)^2 \sigma_{x_{bm}}^2 + \omega_x^2 .
        $$

        `model.tracking_error(x, benchmark_weights)` gives the left side under any risk
        model. With the full residual covariance $\Sigma_\theta$ the split is exact,
        which the cell below checks for a portfolio that holds only `S5` to `S8`. The
        single-factor model keeps only the diagonal of $\Sigma_\theta$ (its
        off-diagonal entries are not zero here), so its tracking error differs a bit.
        """
    )


@app.cell
def decomposition(beta, bm_variance, factor_model, model, sigma_theta):
    """Check the decomposition for one portfolio, and compare the two risk models."""
    _x = dict(zip(ASSETS, [0, 0, 0, 0, 0.25, 0.25, 0.25, 0.25], strict=True))
    _w = np.array(list(_x.values()))
    _active_beta = sum(beta[_a] * _x[_a] for _a in ASSETS) - 1
    _residual = float(_w @ sigma_theta @ _w)
    _te = model.tracking_error(_x, BENCHMARK)
    assert abs(_te**2 - (_active_beta**2 * bm_variance + _residual)) < 1e-12
    mo.md(
        f"""
        | | value |
        |---|---|
        | active beta $\\beta_x - 1$ | {_active_beta:.4f} |
        | beta part $(\\beta_x - 1)\\sigma_{{x_{{bm}}}}$ | {abs(_active_beta) * np.sqrt(bm_variance):.4f} |
        | residual risk $\\omega_x$ | {np.sqrt(_residual):.4f} |
        | tracking error, sample covariance | {_te:.4f} |
        | tracking error, single-factor model | {factor_model.tracking_error(_x, BENCHMARK):.4f} |
        """
    )
    return


@app.cell
def optimization_intro():
    """Sections 7.3 and 7.5."""
    mo.md(
        r"""
        ## 7.3 Maximising alpha under a tracking-error limit

        Problem (7.1) maximises the alpha subject to a tracking-error limit, bounds on
        the active holdings and bounds on the active beta:

        $$
        \max_x\; \hat\alpha^\top x \quad\text{s.t.}\quad
        \sigma_{x_a} \le \gamma_{TE},\;
        l_h \le x - x_{bm} \le u_h,\;
        l_\beta \le \hat\beta^\top x - 1 \le u_\beta,\;
        x \in \mathcal F .
        $$

        | Cookbook | moFinOpt |
        |---|---|
        | $\max \hat\alpha^\top x$ | `objective.MaximizeReturn(alpha)` |
        | $\sigma_{x_a} \le \gamma_{TE}$ | `model.max_tracking_error(benchmark, gamma_te)` |
        | $l_h \le x - x_{bm} \le u_h$ | `constraint.PositionBounds(lower=bm + l_h, upper=bm + u_h)` |
        | $l_\beta \le \hat\beta^\top x - 1 \le u_\beta$ | `constraint.BetaBounds(beta, 1 + l_beta, 1 + u_beta)` |

        The example in section 7.5 is long-only and fully invested, with
        $-0.5 \le x - x_{bm} \le 0.5$ and $-0.5 \le \hat\beta^\top x - 1 \le 0.5$. It
        traces the frontier by penalising the squared tracking error,
        $\max \hat\alpha^\top x - \frac{\delta}{2}\sigma_{x_a}^2$, for 20 values of
        $\delta$. Here we sweep the limit $\gamma_{TE}$ of (7.1) instead, which traces
        the same curve.
        """
    )


@app.cell
def benchmark_frontier(alpha, beta, model):
    """Fig. 7.1 and 7.2: alpha against tracking error."""
    _bm = np.array(list(BENCHMARK.values()))
    base = [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        constraint.PositionBounds(lower=_bm - 0.5, upper=_bm + 0.5),
        constraint.BetaBounds(beta, lower=1 - 0.5, upper=1 + 0.5),
    ]
    _limits = np.linspace(0.005, 0.18, 36)
    points = [
        optimize(model, objective.MaximizeReturn(alpha), [*base, model.max_tracking_error(BENCHMARK, _g)])
        for _g in _limits
    ]
    _te = [model.tracking_error(_p.weights, BENCHMARK) for _p in points]
    # The smallest limit leaves the portfolio close to the benchmark.
    assert max(abs(points[0].weights[_a] - BENCHMARK[_a]) for _a in ASSETS) < 0.05

    fig_frontier = go.Figure()
    fig_frontier.add_scatter(x=_te, y=[_p.expected_return for _p in points], mode="lines+markers", name="alpha")
    fig_frontier.update_layout(
        title="Fig. 7.1: the benchmark relative efficient frontier",
        xaxis_title="tracking error",
        yaxis_title="alpha",
        height=420,
    )
    fig_frontier
    return base, points


@app.cell
def composition(model, points):
    """Fig. 7.2: weights against tracking error."""
    _weights = pd.DataFrame(
        [_p.weights for _p in points], index=[model.tracking_error(_p.weights, BENCHMARK) for _p in points]
    )
    fig_mix = go.Figure()
    for _asset in _weights.columns:
        fig_mix.add_scatter(
            x=_weights.index, y=_weights[_asset].clip(lower=0), stackgroup="x", mode="lines", name=_asset
        )
    fig_mix.update_layout(
        title="Fig. 7.2: portfolio composition along the frontier",
        xaxis_title="tracking error",
        yaxis_title="x",
        height=400,
    )
    fig_mix


@app.cell
def frontier_notes():
    """What the frontier shows."""
    mo.md(
        r"""
        As in the cookbook, the portfolio approaches the equally weighted benchmark as
        the tracking error shrinks. For small limits the alpha grows about one for
        one with the tracking error. Between 10% and 15% the portfolio drops the
        negative-alpha stocks, and the active bound $x_6 \le 0.125 + 0.5$ binds. The
        curve ends at a tracking error of about 17%: no portfolio within the bounds
        earns more alpha.
        """
    )


@app.cell
def variance_intro():
    """Section 7.4.1."""
    mo.md(
        r"""
        ## 7.4.1 A limit on the total risk as well

        Maximising alpha against a benchmark can raise the total volatility. Problem
        (7.2) adds $x^\top\Sigma x \le \gamma^2$ to (7.1). That is a second constraint,
        `model.max_volatility(gamma)`, next to `model.max_tracking_error`. With a
        tracking-error limit of 10% the portfolio has a volatility of about 25.6%,
        against 21.8% for the benchmark. The table caps it at 24% and at 23%. At 24%
        both limits bind and the portfolio moves out of `S5`, the stock with the
        highest beta. At 23% the tracking error no longer binds. The alpha falls
        each time.
        """
    )


@app.cell
def variance_limit(alpha, base, beta, model):
    """Problem (7.2) for three volatility limits."""
    _rows = {}
    for _name, _extra in {
        "tracking error <= 10%": [],
        "and volatility <= 24%": [model.max_volatility(0.24)],
        "and volatility <= 23%": [model.max_volatility(0.23)],
    }.items():
        _r = optimize(
            model, objective.MaximizeReturn(alpha), [*base, model.max_tracking_error(BENCHMARK, 0.10), *_extra]
        )
        _rows[_name] = {
            "alpha": _r.expected_return,
            "tracking error": model.tracking_error(_r.weights, BENCHMARK),
            "volatility": _r.volatility,
            "beta": sum(beta[_a] * _r.weights[_a] for _a in ASSETS),
            **_r.weights,
        }
    pd.DataFrame(_rows).T.round(4) + 0.0
    return


@app.cell
def passive_intro():
    """Section 7.4.2."""
    mo.md(
        r"""
        ## 7.4.2 Passive management

        A passive manager minimises the tracking error, usually with $\alpha_x = 0$.
        That is `objective.MinimizeActiveRisk(benchmark_weights)`. Without further
        constraints the optimum is the benchmark itself. It becomes a real problem
        once some constraint keeps the portfolio away from the benchmark. Below, `S1`
        and `S5` are excluded, which a mandate might require. Under the single-factor
        model the optimum uses only the factor structure (eq. 7.6), and it differs a
        little from the one under the full covariance.
        """
    )


@app.cell
def passive(factor_model, model):
    """Minimum tracking error with and without an exclusion list."""
    _fully = [constraint.FullyInvested(), constraint.LongOnly()]
    _free = optimize(model, objective.MinimizeActiveRisk(BENCHMARK), _fully)
    assert max(abs(_free.weights[_a] - BENCHMARK[_a]) for _a in ASSETS) < 1e-4
    _excluded = constraint.PositionBounds(upper={_a: 0.0 if _a in ("S1", "S5") else 1.0 for _a in ASSETS})
    _rows = {"no exclusions (sample covariance)": _free}
    _rows["S1, S5 excluded (sample covariance)"] = optimize(
        model, objective.MinimizeActiveRisk(BENCHMARK), [*_fully, _excluded]
    )
    _rows["S1, S5 excluded (single-factor model)"] = optimize(
        factor_model, objective.MinimizeActiveRisk(BENCHMARK), [*_fully, _excluded]
    )
    (
        pd.DataFrame(
            {
                _name: {"tracking error": model.tracking_error(_r.weights, BENCHMARK), **_r.weights}
                for _name, _r in _rows.items()
            }
        ).T.round(4)
        + 0.0
    )
    return


@app.cell
def linear_intro():
    """Section 7.4.3."""
    mo.md(
        r"""
        ## 7.4.3 Linear tracking-error measures

        Over $T$ return scenarios $r_k$ the cookbook offers two linear measures of the
        active return $r_k^\top(x - x_{bm})$: its mean absolute value (7.3), and its
        expected shortfall below zero, the first lower partial moment (7.4). Both give
        linear problems. They need scenarios, so they are methods of a
        `risk.ScenarioRiskModel` (here `scenarios`):

        | Cookbook | moFinOpt |
        |---|---|
        | $\frac1T \sum_k \lvert r_k^\top x_a\rvert \le g$ (7.3) | `scenarios.max_absolute_tracking_error(bm, g)` |
        | $\frac1T \sum_k \max(-r_k^\top x_a, 0) \le g$ (7.4) | `scenarios.max_downside_tracking_error(bm, g)` |
        | minimise (7.3) or (7.4) | `MinimizeAbsoluteTrackingError` / `MinimizeDownsideTrackingError` |

        The cookbook's example simulates its scenarios (section 5.5.1) and prints none
        of them. Here we draw 5,000 normal scenarios with mean $\mu$ and covariance
        $\Sigma$, from a fixed seed. As in the cookbook, the measures are not demeaned.
        A portfolio with positive alpha has active returns that are positive on
        average. The absolute measure counts that outperformance as risk, and the
        downside measure ignores it, so the downside measure ends up far below half
        the absolute one.

        The table below maximises alpha under each measure in turn. The first row
        caps the (quadratic) tracking error at 5%. The other two cap the linear
        measures at the values that first portfolio has, 6.6% and 0.27%. The first
        portfolio is feasible for all three problems, so each linear limit earns at
        least as much alpha. It does so by taking more quadratic tracking error.
        """
    )


@app.cell
def scenario_model():
    """5,000 normal scenarios from mu and Sigma."""
    _rng = np.random.default_rng(7)
    scenarios = risk.ScenarioRiskModel(_rng.multivariate_normal(list(MU.values()), SIGMA, size=5000), assets=ASSETS)
    return (scenarios,)


@app.cell
def linear_limits(alpha, base, scenarios):
    """Problem (7.1) with each tracking-error measure as the limit."""
    _limits = {
        "tracking error <= 5%": scenarios.max_tracking_error(BENCHMARK, 0.05),
        "absolute tracking error <= 6.6% (7.3)": scenarios.max_absolute_tracking_error(BENCHMARK, 0.066),
        "downside tracking error <= 0.27% (7.4)": scenarios.max_downside_tracking_error(BENCHMARK, 0.0027),
    }
    _rows = {}
    for _name, _limit in _limits.items():
        _r = optimize(scenarios, objective.MaximizeReturn(alpha), [*base, _limit])
        _rows[_name] = {
            "alpha": _r.expected_return,
            "tracking error": scenarios.tracking_error(_r.weights, BENCHMARK),
            "absolute": scenarios.absolute_tracking_error(_r.weights, BENCHMARK),
            "downside": scenarios.downside_tracking_error(_r.weights, BENCHMARK),
            **_r.weights,
        }
    pd.DataFrame(_rows).T.round(4) + 0.0
    return


@app.cell
def linear_passive(scenarios):
    """Passive management under each measure, with S1 and S5 excluded."""
    _constraints = [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        constraint.PositionBounds(upper={_a: 0.0 if _a in ("S1", "S5") else 1.0 for _a in ASSETS}),
    ]
    _rows = {}
    for _name, _objective in {
        "MinimizeActiveRisk": objective.MinimizeActiveRisk(BENCHMARK),
        "MinimizeAbsoluteTrackingError": objective.MinimizeAbsoluteTrackingError(BENCHMARK),
        "MinimizeDownsideTrackingError": objective.MinimizeDownsideTrackingError(BENCHMARK),
    }.items():
        _r = optimize(scenarios, _objective, _constraints)
        _rows[_name] = {
            "tracking error": scenarios.tracking_error(_r.weights, BENCHMARK),
            "absolute": scenarios.absolute_tracking_error(_r.weights, BENCHMARK),
            "downside": scenarios.downside_tracking_error(_r.weights, BENCHMARK),
            **_r.weights,
        }
    mo.vstack(
        [
            mo.md(
                r"""
                The passive problem of 7.4.2 under each measure, again with `S1` and
                `S5` excluded. Each objective wins on its own measure. The absolute and
                quadratic measures pick nearly the same portfolio. The downside measure
                also rewards a positive mean active return, so it leans towards the
                stocks with higher expected return.
                """
            ),
            pd.DataFrame(_rows).T.round(4) + 0.0,
        ]
    )
    return


@app.cell
def outro():
    """What this notebook leaves out."""
    mo.md(
        r"""
        ## Notes

        - The chapter prints no results, so nothing here is asserted against the
          cookbook. The asserts check identities the chapter states: the benchmark's
          beta is one and its alpha zero, the tracking error splits into a beta part
          and a residual part, a tight limit keeps the portfolio near the benchmark,
          and the unconstrained passive portfolio is the benchmark.
        - The cookbook estimates $\hat\alpha$ and $\hat\beta$ by regression on
          simulated scenarios. Here they are computed exactly from $\mu$ and $\Sigma$,
          so Fig. 7.1 and 7.2 have the shape of the cookbook's figures but not
          exactly its values.
        - The beta shrinkage $\beta_{\text{shrunk}} = (1 - c)\hat\beta + c\mathbf{1}$ of
          section 7.3 is one line of numpy before `BetaBounds`, and is left out.
        """
    )


if __name__ == "__main__":
    app.run()
