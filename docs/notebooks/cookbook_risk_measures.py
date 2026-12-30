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

    # Cookbook, section 2.4: one-year expected linear returns and covariance of eight US stocks.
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
    # Section 8.4: T = 99999 scenarios, confidence 95%, 20 risk aversions from 100 down to 0.1.
    T = 99_999
    CONFIDENCE = 0.95
    DELTAS = np.logspace(-1, 2, 20)[::-1]
    LONG_ONLY = (constraint.LongOnly(), constraint.FullyInvested())


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 8: other risk measures

        Chapter 8 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/riskmeasures.html)
        replaces the variance with risk measures computed from return scenarios or
        from a Gaussian mixture. In moFinOpt they are methods and objectives of two risk
        models:

        | Cookbook | Measure | moFinOpt |
        |---|---|---|
        | 8.1.1.2 | $\alpha$-shortfall | `model.alpha_shortfall`, `objective.MinimizeAlphaShortfall(alpha)` |
        | 8.1.1.3 | mean absolute deviation | `model.mad`, `objective.MinimizeMAD()`, `objective.MeanMAD` |
        | 8.1.1.4 | Huber risk | `model.huber`, `objective.MinimizeHuber(threshold)` |
        | 8.1.2 | semi-deviation (LPM of order 2) | `model.semi_deviation`, `objective.MinimizeSemiDeviation(target)` |
        | 8.2.2 | CVaR | `model.cvar`, `model.max_cvar`, `objective.MinimizeCVaR`, `objective.MeanCVaR` |
        | 8.2.3 | EVaR | `model.evar`, `model.max_evar`, `objective.MinimizeEVaR` |
        | 8.3.1 | expected exponential utility | `risk.GaussianMixture`, `objective.MaximizeExpectedUtility` |
        | 8.3.2 | EVaR of a Gaussian mixture | `GaussianMixture.evar`, `objective.MinimizeEVaR` |

        The scenario measures live on `risk.ScenarioRiskModel(scenarios, probabilities)`,
        one row per scenario. Every `max_*` method returns a constraint, so each measure
        can be a limit as well as an objective.

        **The chapter prints no numbers.** Its only example (8.4) is a mean-CVaR
        frontier, shown as figures 8.1 and 8.2. Its scenarios are drawn without a seed
        from log-return estimates of section 3.4 whose values the cookbook doesn't
        print. So this notebook draws its own seeded scenarios, and its checks are
        properties of the solutions rather than the cookbook's numbers.
        """
    )


@app.cell
def scenarios_intro():
    """Describe the scenario generation."""
    mo.md(
        r"""
        ## 8.4.1 Scenarios

        As in the cookbook, yearly log returns are normal and the scenarios are their
        linear returns $R = e^{R_{\log}} - 1$, each with probability $1/T$, for
        $T = 99\,999$. In place of the section 3.4 estimates, the log-return mean and
        covariance are chosen so that the linear returns have exactly the section 2.4
        mean $\mu$ and covariance $\Sigma$ (the inverse of the cookbook's eq. 3.3):

        $$
        \Sigma^{\log}_{ij} = \log\!\left(1 + \frac{\Sigma_{ij}}{(1 + \mu_i)(1 + \mu_j)}\right),
        \qquad
        \mu^{\log}_i = \log(1 + \mu_i) - \tfrac12 \Sigma^{\log}_{ii}.
        $$
        """
    )


@app.cell
def scenarios():
    """Seeded log-normal scenarios with the section 2.4 moments, as a scenario risk model."""
    _sigma_log = np.log1p(SIGMA / np.outer(1 + MU_VECTOR, 1 + MU_VECTOR))
    _mu_log = np.log1p(MU_VECTOR) - 0.5 * np.diag(_sigma_log)
    _rng = np.random.default_rng(8)
    returns = np.expm1(_rng.multivariate_normal(_mu_log, _sigma_log, T))
    model = risk.ScenarioRiskModel(returns, np.full(T, 1 / T), assets=ASSETS)
    _moments = pd.DataFrame(
        {
            "mu (2.4)": MU_VECTOR,
            "scenario mean": returns.mean(axis=0),
            "vol (2.4)": np.sqrt(np.diag(SIGMA)),
            "scenario vol": returns.std(axis=0),
            "scenario skew": ((returns - returns.mean(axis=0)) ** 3).mean(axis=0) / returns.std(axis=0) ** 3,
        },
        index=ASSETS,
    )
    mo.vstack(
        [
            mo.md("The sample matches the section 2.4 moments; log-normal returns are skewed to the right."),
            _moments.round(4),
        ]
    )
    return model, returns


@app.cell
def scenario_checks(returns):
    """The scenarios reproduce the section 2.4 mean and covariance up to sampling error."""
    assert np.abs(returns.mean(axis=0) - MU_VECTOR).max() < 0.005
    assert np.abs(np.cov(returns, rowvar=False) - SIGMA).max() < 0.005
    return


@app.cell
def cvar_intro():
    """Introduce the mean-CVaR frontier."""
    mo.md(
        r"""
        ## 8.4.2-8.4.3 The mean-CVaR frontier

        The cookbook's problem (8.37) is the long-only Markowitz problem (2.12) with
        CVaR in place of the variance:

        $$
        \max_x\; \mu^\top x - \delta\, \mathrm{CVaR}_{\alpha}(x)
        \quad \text{s.t.}\quad \mathbf 1^\top x = 1,\; x \ge 0,
        $$

        with $\alpha = 0.95$ and 20 values of $\delta$ from 100 down to 0.1. In
        moFinOpt this is `objective.MeanCVaR(mu, delta, confidence)`, built in
        Rockafellar and Uryasev's linear form (8.14): one auxiliary variable per
        scenario.

        ```python
        model = risk.ScenarioRiskModel(returns, probabilities, assets=ASSETS)
        optimize(model, objective.MeanCVaR(MU, delta, 0.95), [constraint.LongOnly(), constraint.FullyInvested()])
        ```
        """
    )


@app.cell
def cvar_frontier(model):
    """Solve (8.37) for each risk aversion and evaluate CVaR with the model."""
    cvar_results = [optimize(model, objective.MeanCVaR(MU, _delta, CONFIDENCE), LONG_ONLY) for _delta in DELTAS]
    cvar_points = pd.DataFrame(
        {
            "delta": DELTAS,
            "return": [MU_VECTOR @ np.array(list(_r.weights.values())) for _r in cvar_results],
            "CVaR": [model.cvar(_r.weights, CONFIDENCE) for _r in cvar_results],
        }
    )
    return cvar_points, cvar_results


@app.cell
def figures(cvar_points, cvar_results):
    """Figures 8.1 and 8.2: the frontier and the portfolio composition along it."""
    _fig_frontier = go.Figure()
    _fig_frontier.add_scatter(x=cvar_points["CVaR"], y=cvar_points["return"], mode="lines+markers", name="mean-CVaR")
    _fig_frontier.update_layout(
        title="Figure 8.1: the CVaR efficient frontier",
        xaxis_title="CVaR at 95%",
        yaxis_title="expected return",
        height=420,
    )
    _fig_weights = go.Figure()
    for _asset in ASSETS:
        _fig_weights.add_scatter(
            x=cvar_points["CVaR"],
            y=[_r.weights[_asset] for _r in cvar_results],
            mode="lines",
            stackgroup="weights",
            name=_asset,
        )
    _fig_weights.update_layout(
        title="Figure 8.2: portfolio composition against CVaR",
        xaxis_title="CVaR at 95%",
        yaxis_title="weight",
        height=420,
    )
    mo.vstack([_fig_frontier, _fig_weights, cvar_points.round(4)])
    return


@app.cell
def cvar_checks(cvar_points, cvar_results, model):
    """Long-only, fully invested; return and CVaR both rise as delta falls; 8.15 gives the same frontier."""
    for _result in cvar_results:
        assert abs(sum(_result.weights.values()) - 1.0) < 1e-6
        assert min(_result.weights.values()) > -1e-6
    assert (np.diff(cvar_points["return"]) > -1e-6).all()
    assert (np.diff(cvar_points["CVaR"]) > -1e-6).all()
    # Problem (8.15): maximum return under a CVaR limit reaches the same point of the frontier.
    _mid = len(DELTAS) // 2
    _limited = optimize(
        model, objective.MaximizeReturn(MU), [*LONG_ONLY, model.max_cvar(cvar_points["CVaR"][_mid], CONFIDENCE)]
    )
    assert abs(MU_VECTOR @ np.array(list(_limited.weights.values())) - cvar_points["return"][_mid]) < 1e-4
    return


@app.cell
def compare_intro():
    """Introduce the comparison with mean-variance."""
    mo.md(
        r"""
        ### Mean-CVaR against mean-variance

        A `ScenarioRiskModel` is also a covariance model (the scenario covariance), so
        the mean-variance frontier of chapter 2 runs on the same scenarios with
        `mofinopt.frontier`. The table takes some of its portfolios and recomputes the
        minimum CVaR at (at least) their return, with `objective.MinimizeCVaR` and
        `constraint.MinReturn`.

        CVaR is a measure of loss, not of deviation: it counts the mean return. A
        higher mean lowers it, so the minimum-CVaR portfolio already earns 36% and
        the mean-CVaR frontier covers only returns from there up. The low-return end
        of the mean-variance frontier, down to the minimum-variance portfolio, has a
        higher CVaR than that portfolio. Where the two frontiers overlap, the returns
        are close to normal and the mean-variance portfolios are nearly CVaR-efficient
        too.
        """
    )


@app.cell
def compare(cvar_points, model):
    """Mean-variance portfolios in the CVaR plane, and the minimum CVaR at their returns."""
    _mv = frontier(model, objective.MeanVariance(MU), LONG_ONLY, risk_aversions=np.logspace(-0.5, 1.5, 15))
    _mv_points = pd.DataFrame(
        {
            "return": [MU_VECTOR @ np.array(list(_r.weights.values())) for _r in _mv],
            "CVaR": [model.cvar(_r.weights, CONFIDENCE) for _r in _mv],
        }
    )
    _rows = []
    for _, _point in _mv_points.iloc[::3].iterrows():
        _best = optimize(
            model,
            objective.MinimizeCVaR(CONFIDENCE),
            [*LONG_ONLY, constraint.MinReturn(MU, float(_point["return"]) - 1e-9)],
        )
        _rows.append(
            {
                "return": _point["return"],
                "CVaR, mean-variance": _point["CVaR"],
                "CVaR, minimised": model.cvar(_best.weights, CONFIDENCE),
            }
        )
    cvar_gap = pd.DataFrame(_rows)
    _fig = go.Figure()
    _fig.add_scatter(x=cvar_points["CVaR"], y=cvar_points["return"], mode="lines+markers", name="mean-CVaR")
    _fig.add_scatter(x=_mv_points["CVaR"], y=_mv_points["return"], mode="markers", name="mean-variance")
    _fig.update_layout(xaxis_title="CVaR at 95%", yaxis_title="expected return", height=420)
    mo.vstack([_fig, cvar_gap.round(5)])
    return (cvar_gap,)


@app.cell
def compare_checks(cvar_gap):
    """At equal return, minimising CVaR never gives a larger CVaR than mean-variance."""
    assert (cvar_gap["CVaR, minimised"] <= cvar_gap["CVaR, mean-variance"] + 1e-6).all()
    return


@app.cell
def measures_intro():
    """Introduce the deviation measures."""
    mo.md(
        r"""
        ## 8.1-8.2 One minimum-risk portfolio per measure

        Each measure of sections 8.1 and 8.2 has its own minimum-risk portfolio. The
        table minimises each one on the same scenarios (long-only, fully invested) and
        evaluates every measure at every portfolio:

        - volatility: `objective.MinimizeRisk()`
        - MAD (8.1.1.3): `objective.MinimizeMAD()`, the mean absolute deviation from the mean;
        - $\alpha$-shortfall (8.1.1.2, eq. 8.4) at $\alpha = 0.05$: `objective.MinimizeAlphaShortfall(0.05)`;
        - Huber risk (8.1.1.4, eq. 8.8) with threshold 0.2: `objective.MinimizeHuber(0.2)`,
          quadratic for deviations up to 0.2 and linear beyond;
        - semi-deviation (8.1.2) below a zero return: `objective.MinimizeSemiDeviation(0.0)`;
        - CVaR and EVaR (8.2.2, 8.2.3) at 95%: `objective.MinimizeCVaR(0.95)`, `objective.MinimizeEVaR(0.95)`.

        Each portfolio has the smallest value of its own measure, so the diagonal holds
        the row minima.
        """
    )


@app.cell
def measures(model):
    """Minimise each measure, then evaluate all of them at each portfolio."""
    _objectives = {
        "volatility": objective.MinimizeRisk(),
        "MAD": objective.MinimizeMAD(),
        "alpha-shortfall": objective.MinimizeAlphaShortfall(0.05),
        "Huber": objective.MinimizeHuber(0.2),
        "semi-deviation": objective.MinimizeSemiDeviation(0.0),
        "CVaR": objective.MinimizeCVaR(CONFIDENCE),
        "EVaR": objective.MinimizeEVaR(CONFIDENCE),
    }
    _evaluate = {
        "volatility": model.volatility,
        "MAD": model.mad,
        "alpha-shortfall": lambda w: model.alpha_shortfall(w, 0.05),
        "Huber": lambda w: model.huber(w, 0.2),
        "semi-deviation": lambda w: model.semi_deviation(w, 0.0),
        "CVaR": lambda w: model.cvar(w, CONFIDENCE),
        "EVaR": lambda w: model.evar(w, CONFIDENCE),
    }
    minimum_risk = {_name: optimize(model, _goal, LONG_ONLY) for _name, _goal in _objectives.items()}
    measure_table = pd.DataFrame(
        {
            _portfolio: {_measure: _f(_result.weights) for _measure, _f in _evaluate.items()}
            for _portfolio, _result in minimum_risk.items()
        }
    )
    _weights = pd.DataFrame({_name: _r.weights for _name, _r in minimum_risk.items()})
    mo.vstack(
        [
            mo.md("### Weights of each minimum-risk portfolio"),
            _weights.round(3) + 0.0,
            mo.md("### Each measure (rows) at each portfolio (columns)"),
            measure_table.round(5),
            mo.md(
                r"""
                The portfolios fall into two groups. Volatility, MAD, the
                $\alpha$-shortfall and the Huber risk measure deviations from the
                portfolio's own mean, so they ignore the expected return, and with
                near-normal returns they pick nearly the same low-volatility portfolio.
                CVaR, EVaR and the semi-deviation below zero measure losses: a higher
                mean lowers them, so they hold the high-return stocks S5, S6 and S7.
                """
            ),
        ]
    )
    return measure_table, minimum_risk


@app.cell
def measure_checks(measure_table, minimum_risk, model):
    """Each portfolio minimises its own measure; EVaR bounds CVaR from above (8.2.4)."""
    for _measure in measure_table.index:
        assert measure_table.loc[_measure, _measure] <= measure_table.loc[_measure].min() + 1e-6, _measure
    for _result in minimum_risk.values():
        assert model.evar(_result.weights, CONFIDENCE) >= model.cvar(_result.weights, CONFIDENCE) - 1e-9
    # The alpha-shortfall is alpha * (mean + CVaR at confidence 1 - alpha).
    _w = minimum_risk["CVaR"].weights
    _mean = model.scenarios @ np.array(list(_w.values()))
    assert abs(model.alpha_shortfall(_w, 0.05) - 0.05 * (_mean.mean() + model.cvar(_w, 0.95))) < 1e-6
    return


@app.cell
def mixture_intro():
    """Introduce the Gaussian mixture example."""
    mo.md(
        r"""
        ## 8.3 Gaussian-mixture returns

        Section 8.3 models returns as a mixture of $K$ Gaussians: with probability
        $p_k$ they are $N(\mu_k, \Sigma_k)$. The mixture can be skewed and fat-tailed,
        and the problems grow with $K$, not with a number of scenarios. The chapter
        gives no data for it, so this notebook builds a two-regime mixture whose mean
        is the section 2.4 $\mu$:

        - a crash regime with probability 0.2, mean $-\mu$ (the high-return stocks
          fall the most) and covariance $2\Sigma$;
        - a calm regime with probability 0.8, mean $1.5\,\mu$ (so the mixture mean is
          $\mu$) and covariance $0.5\,\Sigma$.

        Maximising expected exponential utility $E[1 - e^{-d\, x^\top r}]$ (8.3.1,
        eq. 8.29) is `objective.MaximizeExpectedUtility(d)`. It maximises the
        certainty equivalent $-\log E[e^{-d\, x^\top r}] / d$, which
        `model.certainty_equivalent(w, d)` evaluates. For a single Gaussian it is
        `objective.MeanVariance(mu, d)`. The table compares it with mean-variance on
        the mixture's own mean and covariance, which sees only two moments.
        """
    )


@app.cell
def mixture():
    """The two-regime mixture, its expected-utility portfolios and their mean-variance counterparts."""
    mixture_model = risk.GaussianMixture(
        [0.8, 0.2], [1.5 * MU_VECTOR, -MU_VECTOR], [0.5 * SIGMA, 2.0 * SIGMA], assets=ASSETS
    )
    _moments = risk.SampleCovariance(mixture_model.covariance(), assets=ASSETS)
    _mean = mixture_model.expected_returns()
    utility_rows = []
    for _d in [1.0, 2.0, 4.0, 8.0]:
        _eu = optimize(mixture_model, objective.MaximizeExpectedUtility(_d), LONG_ONLY)
        _mv = optimize(_moments, objective.MeanVariance(_mean, _d), LONG_ONLY)
        utility_rows.append(
            {
                "d": _d,
                "CE, expected utility": mixture_model.certainty_equivalent(_eu.weights, _d),
                "CE, mean-variance": mixture_model.certainty_equivalent(_mv.weights, _d),
                "S5+S6+S7, expected utility": _eu.weights["S5"] + _eu.weights["S6"] + _eu.weights["S7"],
                "S5+S6+S7, mean-variance": _mv.weights["S5"] + _mv.weights["S6"] + _mv.weights["S7"],
            }
        )
    utility_table = pd.DataFrame(utility_rows)
    mo.vstack(
        [
            utility_table.round(4),
            mo.md(
                r"""
                CE is the certainty equivalent under the mixture. The expected-utility
                portfolio always has the larger one, as it must. Mean-variance sees the
                crash regime only through the mixture covariance; expected utility sees
                that S5, S6 and S7 fall the most in it, and from $d = 2$ on holds much
                less of them.
                """
            ),
        ]
    )
    return mixture_model, utility_table


@app.cell
def mixture_checks(mixture_model, utility_table):
    """Expected utility beats mean-variance under the mixture; one component is mean-variance."""
    assert (utility_table["CE, expected utility"] >= utility_table["CE, mean-variance"] - 1e-6).all()
    assert np.allclose(list(mixture_model.expected_returns().values()), MU_VECTOR)
    _single = risk.GaussianMixture([1.0], [MU_VECTOR], [SIGMA], assets=ASSETS)
    _eu = optimize(_single, objective.MaximizeExpectedUtility(2.0), LONG_ONLY)
    _mv = optimize(risk.SampleCovariance(SIGMA, assets=ASSETS), objective.MeanVariance(MU, 2.0), LONG_ONLY)
    assert max(abs(_eu.weights[_a] - _mv.weights[_a]) for _a in ASSETS) < 1e-4
    return


@app.cell
def mixture_evar_intro():
    """Introduce EVaR under the mixture."""
    mo.md(
        r"""
        ### 8.3.2 EVaR from the mixture parameters

        EVaR needs only the loss's moment generating function, which a Gaussian
        mixture has in closed form (eq. 8.33). `objective.MinimizeEVaR` works on
        both models, and `model.evar(w, confidence)` evaluates it. For a single
        Gaussian it is $-\mu^\top x + \sqrt{2 \log(1/(1-\alpha))}\,\sigma(x)$. Below,
        the minimum-EVaR portfolio of the mixture against that of a single Gaussian
        with the same mean and covariance. The two portfolios are similar, but the
        Gaussian approximation understates the mixture's EVaR by about a third.
        """
    )


@app.cell
def mixture_evar(mixture_model):
    """Minimum EVaR under the mixture and under its Gaussian approximation."""
    gaussian = risk.GaussianMixture(
        [1.0], [list(mixture_model.expected_returns().values())], [mixture_model.covariance()], assets=ASSETS
    )
    evar_portfolios = {
        "mixture": optimize(mixture_model, objective.MinimizeEVaR(CONFIDENCE), LONG_ONLY),
        "Gaussian": optimize(gaussian, objective.MinimizeEVaR(CONFIDENCE), LONG_ONLY),
    }
    _table = pd.DataFrame({_name: _r.weights for _name, _r in evar_portfolios.items()})
    _summary = pd.DataFrame(
        {
            _name: {
                "EVaR under the mixture": mixture_model.evar(_r.weights, CONFIDENCE),
                "EVaR under the Gaussian": gaussian.evar(_r.weights, CONFIDENCE),
            }
            for _name, _r in evar_portfolios.items()
        }
    )
    mo.vstack([_table.round(3) + 0.0, _summary.round(4)])
    return evar_portfolios, gaussian


@app.cell
def mixture_evar_checks(evar_portfolios, gaussian, mixture_model):
    """Each portfolio minimises its own model's EVaR; the Gaussian EVaR has its closed form."""
    _mix, _gauss = evar_portfolios["mixture"].weights, evar_portfolios["Gaussian"].weights
    assert mixture_model.evar(_mix, CONFIDENCE) <= mixture_model.evar(_gauss, CONFIDENCE) + 1e-6
    assert gaussian.evar(_gauss, CONFIDENCE) <= gaussian.evar(_mix, CONFIDENCE) + 1e-6
    # The Gaussian approximation understates the mixture's EVaR.
    assert mixture_model.evar(_gauss, CONFIDENCE) > 1.3 * gaussian.evar(_gauss, CONFIDENCE)
    _w = np.array(list(_gauss.values()))
    _closed = -MU_VECTOR @ _w + np.sqrt(2 * np.log(1 / (1 - CONFIDENCE))) * np.sqrt(
        _w @ mixture_model.covariance() @ _w
    )
    assert abs(gaussian.evar(_gauss, CONFIDENCE) - _closed) < 1e-6
    return


if __name__ == "__main__":
    app.run()
