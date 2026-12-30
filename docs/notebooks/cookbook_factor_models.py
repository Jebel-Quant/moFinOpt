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
    import time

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
    # Cookbook, section 5.5.1: G = [beta * s_M, sqrt(diag(Sigma_theta))], the 8 x 9 factor
    # decomposition from regressing each stock on SPY. Column 1 is the market column; the
    # diagonal block holds the specific volatilities.
    G_MARKET = np.array([0.174, 0.189, 0.171, 0.180, 0.274, 0.225, 0.221, 0.191])
    G_SPECIFIC = np.array([0.253, 0.205, 0.181, 0.190, 0.314, 0.201, 0.218, 0.213])


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Portfolio Cookbook, chapter 5: factor models

        Chapter 5 of the
        [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/factormodels.html)
        models returns as $R = \alpha + \beta F + \varepsilon$, so that

        $$
        \Sigma = \beta\, \Sigma_F\, \beta^\top + \Sigma_\theta,
        $$

        with $\Sigma_\theta$ diagonal. The cookbook's sections 5.1 and 5.2 explain how to
        estimate such a model (macroeconomic, fundamental, PCA). That is input
        preparation, outside moFinOpt's scope. Section 5.3 uses the model in the
        optimizer, and section 5.5 has the examples. Both are here.

        In moFinOpt the factor model is `risk.FactorRiskModel(B, F, d)`, with exposures
        $B = \beta$, factor covariance $F = \Sigma_F$ and specific variances
        $d = \operatorname{diag}(\Sigma_\theta)$. The dense $\Sigma$ is never formed.
        """
    )


@app.cell
def models():
    """The cookbook's single-factor model next to the sample covariance."""
    sample = risk.SampleCovariance(SIGMA, assets=ASSETS)
    # G's market column is beta * s_M, so a unit-variance market factor reproduces it.
    single_factor = risk.FactorRiskModel(G_MARKET[:, None], [[1.0]], G_SPECIFIC**2, assets=ASSETS, factors=["market"])
    _gap = np.abs(single_factor.covariance() - SIGMA)
    mo.md(
        rf"""
        ## 5.5.1 A single factor model

        The cookbook regresses each stock on SPY, the S&P 500 ETF, and prints the
        result as the $8 \times 9$ matrix $G = [\beta s_M,\ \Sigma_\theta^{{1/2}}]$ with
        $GG^\top = \beta s_M^2 \beta^\top + \Sigma_\theta$. It has 16 nonzeros.
        As a risk model:

        ```python
        risk.FactorRiskModel(G[:, :1], [[1.0]], np.diag(G[:, 1:]) ** 2, factors=["market"])
        ```

        The implied covariance differs from the sample $\Sigma$ of section 2.4 by at
        most **{_gap.max():.4f}** per entry (mean {_gap.mean():.4f}). The cookbook's
        regression ran on simulated scenarios and $G$ is printed to three decimals,
        so the two can't match exactly.
        """
    )
    return sample, single_factor


@app.cell
def frontiers(sample, single_factor):
    """Fig. 5.1: the efficient frontier with and without the factor model."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    _deltas = np.logspace(-1, 1.5, 20)[::-1]
    curves = {
        _name: [optimize(_model, objective.MeanVolatility(MU, _d), _long_only) for _d in _deltas]
        for _name, _model in {"sample covariance": sample, "single factor model": single_factor}.items()
    }
    fig_frontier = go.Figure()
    for _name, _points in curves.items():
        fig_frontier.add_scatter(
            x=[_p.volatility for _p in _points],
            y=[_p.expected_return for _p in _points],
            mode="lines+markers",
            name=_name,
        )
    fig_frontier.update_layout(
        title="Fig. 5.1: the efficient frontier (MeanVolatility, the cookbook's 20 deltas)",
        xaxis_title="portfolio risk (std. dev., under each model)",
        yaxis_title="portfolio return",
        height=420,
    )
    fig_frontier
    return (curves,)


@app.cell
def composition(curves):
    """Fig. 5.2: composition under the factor model."""
    _points = curves["single factor model"]
    _weights = pd.DataFrame([_p.weights for _p in _points], index=[_p.volatility for _p in _points]).sort_index()
    fig_mix = go.Figure()
    for _asset in _weights.columns:
        fig_mix.add_scatter(x=_weights.index, y=_weights[_asset], stackgroup="x", mode="lines", name=_asset)
    fig_mix.update_layout(
        title="Fig. 5.2: portfolio composition under the single factor model",
        xaxis_title="portfolio risk (std. dev.)",
        yaxis_title="x",
        height=400,
    )
    fig_mix


@app.cell
def risk_terms_intro():
    """Section 5.3.2."""
    mo.md(
        r"""
        ## 5.3.2 Modeling risk terms

        The factor model splits the variance into a factor part
        $x^\top\beta\Sigma_F\beta^\top x$ and a specific part $x^\top\Sigma_\theta x$. The
        cookbook gives each part its own rotated cone, which allows two models:

        - (5.2) minimise factor plus specific variance subject to
          $\mu^\top x \ge r_{\min}$. This is total variance, so it is
          `objective.MinimizeRisk()` with `constraint.MinReturn(mu, r_min)` under the
          factor model.
        - (5.3) maximise return with separate caps $\gamma_1$ on factor and
          $\gamma_2$ on specific volatility. This is `objective.MaximizeReturn(mu)` with
          `model.max_factor_volatility(gamma_1)` and
          `model.max_specific_volatility(gamma_2)`.

        Separate caps of $\gamma_1$ and $\gamma_2$ bound the total volatility by
        $\sqrt{\gamma_1^2 + \gamma_2^2}$.
        """
    )


@app.cell
def risk_terms(single_factor):
    """(5.2) and (5.3) under the single-factor model."""
    _long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    _cases = {
        "(5.2) min variance, return >= 25%": optimize(
            single_factor, objective.MinimizeRisk(), [*_long_only, constraint.MinReturn(MU, 0.25)]
        ),
        "(5.3) factor vol <= 20%, specific vol <= 10%": optimize(
            single_factor,
            objective.MaximizeReturn(MU),
            [*_long_only, single_factor.max_factor_volatility(0.20), single_factor.max_specific_volatility(0.10)],
        ),
        "(5.3) factor vol <= 20%, specific vol <= 15%": optimize(
            single_factor,
            objective.MaximizeReturn(MU),
            [*_long_only, single_factor.max_factor_volatility(0.20), single_factor.max_specific_volatility(0.15)],
        ),
        "total vol <= sqrt(0.2^2 + 0.15^2) = 25%": optimize(
            single_factor, objective.MaximizeReturn(MU), [*_long_only, single_factor.max_volatility(0.25)]
        ),
    }
    risk_terms_table = pd.DataFrame(
        {
            _name: {
                "return": sum(MU[_a] * _w for _a, _w in _r.weights.items()),
                "volatility": _r.volatility,
                "factor vol": single_factor.factor_volatility(_r.weights),
                "specific vol": single_factor.specific_volatility(_r.weights),
                **_r.weights,
            }
            for _name, _r in _cases.items()
        }
    ).T
    mo.vstack(
        [
            risk_terms_table.round(3) + 0.0,
            mo.md(
                r"""
                Loosening the specific cap from 10% to 15% buys return by holding
                fewer stocks: the specific risk diversifies away less. The factor
                volatility stays at its 20% cap. One total cap of 25%, the bound the
                two caps imply, lets the optimizer choose the split itself. It earns
                the most: it takes more factor risk and less specific risk.
                """
            ),
        ]
    )
    return


@app.cell
def large_scale_intro():
    """Section 5.5.2."""
    mo.md(
        r"""
        ## 5.5.2 Large scale factor model

        The cookbook generates random factor models with $K = 10$ factors and
        $N = 2^n$ assets. It solves the long-only problem (2.10) with a risk limit of
        $\gamma^2 = 0.1$ twice: once with a Cholesky factor of the dense sample
        covariance, and once with the factor structure. The cookbook builds the
        factor-structured cone by hand. In moFinOpt, switching between the two is
        switching the risk model:

        ```python
        risk.SampleCovariance(S)               # dense: an N x N factor in the cone
        risk.FactorRiskModel(B, S_F, diag_S_theta)  # y = B'x, then K + N entries in the cone
        ```

        The cookbook goes up to $N = 2^{14}$. This notebook stops at $2^{11}$ to keep
        it quick. The times cover building and solving the model, measured with
        `time.perf_counter`.
        """
    )


@app.cell
def large_scale():
    """The cookbook's random_factor_model, and both risk models on it."""

    def random_factor_model(n_assets, n_factors, n_obs):
        """Section 5.5.2's generator, unchanged apart from the names."""
        factor_cov = np.diag(range(1, n_factors + 1))
        rng = np.random.default_rng(seed=1)
        factors = rng.multivariate_normal(np.zeros(n_factors), factor_cov, n_obs).T
        loadings = rng.normal(size=(n_assets, n_factors))
        alpha = rng.normal(loc=1, size=(n_assets, 1))
        noise = rng.multivariate_normal(np.zeros(n_assets), np.eye(n_assets), n_obs).T
        returns = alpha + loadings @ factors + noise
        return np.mean(returns, axis=1), np.cov(returns), loadings, factor_cov, np.diag(np.cov(noise))

    _rows = []
    for _n in range(5, 12):
        _size = 2**_n
        _m, _s, _b, _s_f, _d = random_factor_model(_size, 10, _size + 2 ** (_n - 1))
        _row = {"N": _size}
        for _name, _make in {
            "sample covariance": lambda _s=_s: risk.SampleCovariance(_s),
            "factor model": lambda _b=_b, _s_f=_s_f, _d=_d: risk.FactorRiskModel(_b, _s_f, _d),
        }.items():
            _start = time.perf_counter()
            _model = _make()
            _result = optimize(
                _model,
                objective.MaximizeReturn(_m),
                [constraint.FullyInvested(), constraint.LongOnly(), _model.max_volatility(np.sqrt(0.1))],
            )
            _row[f"{_name} (s)"] = time.perf_counter() - _start
            _row[f"{_name}: return"] = _result.expected_return
        _rows.append(_row)
    runtimes = pd.DataFrame(_rows).set_index("N")

    fig_runtime = go.Figure()
    for _name in ["sample covariance", "factor model"]:
        fig_runtime.add_scatter(x=runtimes.index, y=runtimes[f"{_name} (s)"], mode="lines+markers", name=_name)
    fig_runtime.update_layout(
        title="Fig. 5.3: runtimes with and without a factor model",
        xaxis_title="number of assets N",
        yaxis_title="seconds (build + solve)",
        xaxis_type="log",
        yaxis_type="log",
        height=420,
    )
    mo.vstack(
        [
            fig_runtime,
            runtimes.round(4),
            mo.md(
                """
                The two optimal returns differ slightly because the sample covariance
                of the simulated returns is not exactly $B\\Sigma_F B^\\top + \\Sigma_\\theta$.
                The time gap grows quickly with $N$.
                """
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
