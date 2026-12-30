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

    from mofinopt import constraint, estimate, objective, optimize

    # Series colours for every notebook (#286): each has a contrast of at least 3:1 on Plotly's
    # background, and neighbours stay distinct for colour-blind readers in this order.
    PALETTE = ["#257de0", "#c9510c", "#00806a", "#946200", "#c2417c", "#0a7d1c", "#6a4ce2", "#c9302f"]
    PALETTE += ["#d21ef0", "#693c78"]
    pio.templates["mofinopt"] = go.layout.Template(layout={"colorway": PALETTE})
    pio.templates.default = "plotly+mofinopt"

    N_ASSETS = 60
    N_PERIODS = 600
    WINDOW = 120
    STEP = 20
    ASSETS = [f"S{i:02d}" for i in range(1, N_ASSETS + 1)]
    # CM-IEWMA candidates: (volatility, correlation) half-lives; the correlations need enough
    # effective periods for 60 assets, so their half-lives stay long.
    CM_PAIRS = [(10, 60), (20, 60), (60, 120)]


@app.cell
def intro():
    """Introduce the notebook."""
    mo.md(
        r"""
        # Covariance estimation and out-of-sample risk

        A minimum-variance portfolio is only as good as its covariance. With $n$
        assets and $T$ periods, the sample covariance has $n(n+1)/2$ entries
        estimated from $nT$ numbers. When $n/T$ isn't small, the optimiser puts its
        largest weights exactly where the estimation error is largest (Michaud's
        "error maximisation"). `mofinopt.estimate` turns a returns table into a risk
        model with less error (sections of the Portfolio Cookbook in brackets):

        | Estimator | Risk model |
        |---|---|
        | `estimate.sample(R)` | `SampleCovariance`, the baseline |
        | `estimate.ledoit_wolf(R, target=...)` | shrunk to the identity, constant correlation or one factor (4.2.1) |
        | `estimate.oas(R)` | oracle approximating shrinkage towards the identity |
        | `estimate.pca_factor_model(R, k)` | `FactorRiskModel` on the $k$ leading principal components (5.2.2) |
        | `estimate.ewma(R, halflife)` | exponentially weighted, recent periods count more (RiskMetrics) |
        | `estimate.iewma(R, vol_hl, cor_hl)` | iterated EWMA: separate half-lives for volatilities and correlations |
        | `estimate.cm_iewma(R, pairs)` | several IEWMAs mixed with weights fitted by maximum likelihood |
        | `estimate.nonlinear_shrinkage(R)` | each eigenvalue shrunk on its own (Ledoit & Wolf, 2020) |
        | `estimate.denoise(R)` | correlation eigenvalues below the Marchenko-Pastur edge clipped (4.2.2) |
        | `estimate.gerber(R)` | correlations from co-movements beyond half a standard deviation (Gerber et al., 2022) |
        | `estimate.detone(R)` | the market mode removed; singular, for clustering, not minimised here |

        For expected returns, `estimate.ewma_mean(R, halflife)` weights the periods as `ewma` does.

        The test below is the one of Jagannathan & Ma (2003) and DeMiguel, Garlappi &
        Uppal (2009). Estimate on a rolling window, hold the minimum-variance
        portfolio for the next periods, and measure the volatility it actually
        realises. The returns are simulated from a three-factor model with
        $n = 60$ assets, so the true covariance is known. The window is
        $T = 120$ periods ($n/T = 0.5$), and the portfolio is rebalanced every 20.
        """
    )


@app.cell
def simulate():
    """Seeded returns from a three-factor model; the true covariance is known."""
    _rng = np.random.default_rng(7)
    _exposures = np.column_stack(
        [_rng.uniform(0.5, 1.5, N_ASSETS), _rng.normal(0.0, 0.5, N_ASSETS), _rng.normal(0.0, 0.5, N_ASSETS)]
    )
    _factor_vol = np.array([0.025, 0.012, 0.010])
    _specific_vol = _rng.uniform(0.01, 0.04, N_ASSETS)
    returns = (_rng.standard_normal((N_PERIODS, 3)) * _factor_vol) @ _exposures.T
    returns = returns + _rng.standard_normal((N_PERIODS, N_ASSETS)) * _specific_vol
    true_covariance = _exposures @ np.diag(_factor_vol**2) @ _exposures.T + np.diag(_specific_vol**2)
    return returns, true_covariance


@app.cell
def backtest(returns, true_covariance):
    """Rolling minimum-variance portfolios: realised and true volatility per estimator."""
    estimators = {
        "sample": lambda r: estimate.sample(r, assets=ASSETS),
        "Ledoit-Wolf (identity)": lambda r: estimate.ledoit_wolf(r, assets=ASSETS),
        "Ledoit-Wolf (single factor)": lambda r: estimate.ledoit_wolf(r, target="single_factor", assets=ASSETS),
        "OAS": lambda r: estimate.oas(r, assets=ASSETS),
        "PCA, 3 factors": lambda r: estimate.pca_factor_model(r, 3, assets=ASSETS),
        "EWMA (half-life 60)": lambda r: estimate.ewma(r, 60, assets=ASSETS),
        "IEWMA (half-lives 20, 60)": lambda r: estimate.iewma(r, 20, 60, assets=ASSETS),
        "CM-IEWMA": lambda r: estimate.cm_iewma(r, CM_PAIRS, assets=ASSETS),
        "nonlinear shrinkage": lambda r: estimate.nonlinear_shrinkage(r, assets=ASSETS),
        "de-noised": lambda r: estimate.denoise(r, assets=ASSETS),
    }
    books = {
        "fully invested": [constraint.FullyInvested()],
        "long-only": [constraint.FullyInvested(), constraint.LongOnly()],
    }
    rows = []
    for _book, _constraints in books.items():
        for _name, _make in estimators.items():
            _held, _true = [], []
            for _start in range(WINDOW, N_PERIODS, STEP):
                _model = _make(returns[_start - WINDOW : _start])
                _w = np.array(list(optimize(_model, objective.MinimizeRisk(), _constraints).weights.values()))
                _held.append(returns[_start : _start + STEP] @ _w)
                _true.append(float(np.sqrt(_w @ true_covariance @ _w)))
            rows.append(
                {
                    "book": _book,
                    "estimator": _name,
                    "realised volatility": float(np.std(np.concatenate(_held), ddof=1)),
                    "true volatility": float(np.mean(_true)),
                }
            )
    _equal = np.full(N_ASSETS, 1 / N_ASSETS)
    rows.append(
        {
            "book": "1/N",
            "estimator": "none",
            "realised volatility": float(np.std(returns[WINDOW:] @ _equal, ddof=1)),
            "true volatility": float(np.sqrt(_equal @ true_covariance @ _equal)),
        }
    )
    results = pd.DataFrame(rows)
    return (results,)


@app.cell
def show(results):
    """The out-of-sample volatilities as a chart and a table."""
    fig = go.Figure()
    for _book in ["fully invested", "long-only"]:
        _part = results[results["book"] == _book]
        fig.add_bar(x=_part["estimator"], y=_part["true volatility"], name=_book)
    fig.add_hline(
        y=float(results.loc[results["book"] == "1/N", "true volatility"].iloc[0]),
        line_dash="dot",
        annotation_text="1/N",
    )
    fig.update_layout(
        title="True volatility of the rolling minimum-variance portfolio (per period)",
        yaxis_title="volatility",
        barmode="group",
        height=420,
    )
    mo.vstack(
        [
            fig,
            (results.set_index(["book", "estimator"]) * 100).round(3).rename(columns=lambda c: f"{c} (%)"),
            mo.md(
                r"""
                *True volatility* is $\sqrt{w^\top \Sigma w}$ under the simulated
                covariance, averaged over the rebalances. *Realised volatility* is the
                standard deviation of the returns the portfolios actually earned out of
                sample, which adds sampling noise.

                Fully invested with short sales allowed, the sample covariance does
                worst: its errors are what the optimiser bets on. Shrinking towards the
                identity (Ledoit-Wolf, OAS) cuts that risk by about an eighth. The
                single-factor target and the three-factor PCA model cut it by more than
                a quarter, and they come out almost level, because both match the
                factor structure of the data. Nonlinear shrinkage, which moves each
                eigenvalue on its own, does a little better than shrinking them all
                towards the identity. De-noising does better still: the Marchenko-Pastur
                edge keeps the three factor eigenvalues and flattens the rest, which is
                close to what a factor model assumes, but without fixing the number of
                factors in advance. Long-only, the estimators land within a
                few percent of each other. As Jagannathan & Ma show, a no-short
                constraint works like shrinking the covariance, so the estimator
                matters less.

                EWMA, the iterated EWMA and their fitted combination (CM-IEWMA, which
                mixes three IEWMAs with weights that maximise the likelihood of the
                last ten returns) come out level with the sample covariance, within a
                few percent, and behind every shrinkage and factor estimator.
                That is what this test should show: the simulated market never
                changes, so down-weighting old periods only shrinks the effective
                sample, and there is no change for them to adapt to. Their use is a
                market whose volatility moves, where an equal-weight window reacts late.
                """
            ),
        ]
    )
    return


@app.cell
def checks(results):
    """Shrinkage and factors beat the sample, nonlinear beats linear shrinkage; the EWMAs are level with it."""
    _invested = results[results["book"] == "fully invested"].set_index("estimator")["true volatility"]
    for _name in [
        "Ledoit-Wolf (identity)",
        "Ledoit-Wolf (single factor)",
        "OAS",
        "PCA, 3 factors",
        "nonlinear shrinkage",
        "de-noised",
    ]:
        assert _invested[_name] < _invested["sample"], _name
    # Shrinking each eigenvalue on its own beats pulling them all towards one target.
    assert _invested["nonlinear shrinkage"] < min(_invested["Ledoit-Wolf (identity)"], _invested["OAS"])
    for _factor in ["Ledoit-Wolf (single factor)", "PCA, 3 factors"]:
        assert _invested[_factor] < min(_invested["Ledoit-Wolf (identity)"], _invested["OAS"]), _factor
    for _adaptive in ["EWMA (half-life 60)", "IEWMA (half-lives 20, 60)", "CM-IEWMA"]:
        assert abs(_invested[_adaptive] / _invested["sample"] - 1) < 0.05, _adaptive
        assert _invested[_adaptive] > max(_invested["Ledoit-Wolf (identity)"], _invested["OAS"]), _adaptive
    _long_only = results[results["book"] == "long-only"]["true volatility"]
    assert _long_only.max() / _long_only.min() < 1.05
    return


if __name__ == "__main__":
    app.run()
