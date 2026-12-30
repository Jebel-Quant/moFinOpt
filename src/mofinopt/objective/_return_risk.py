# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Return, risk and benchmark objectives (mean-variance, mean-volatility, tracking)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._problem import check_labels, labels
from mofinopt._worst_case import check_uncertainty, nominal_repr, worst_case_return
from mofinopt.objective._base import Objective, check_benchmark
from mofinopt.risk import GaussianMixture

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Labels, Problem, Vector
    from mofinopt.uncertainty import UncertaintySet


@dataclass(frozen=True, eq=False, repr=False)
class MaximizeReturn(Objective):
    """Maximise expected return ``mu' w``.

    ``expected_returns`` is a mapping from asset to expected return (matched by
    label), or an array in the risk model's asset order.

    Pair it with a risk or leverage limit (e.g. ``model.max_volatility(0.10)``),
    otherwise the optimum is unbounded.

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) it maximises the
    worst-case return over that set instead (MOSEK Portfolio Cookbook, chapter 10).
    """

    expected_returns: Vector
    uncertainty: UncertaintySet | None = None

    __repr__ = nominal_repr

    def __post_init__(self) -> None:
        """Require ``uncertainty`` to be an uncertainty set or ``None``."""
        check_uncertainty("MaximizeReturn", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w`` (plus ``rate * cash`` with a cash position), less the worst-case shortfall."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        return worst_case_return(problem, mu, self.uncertainty)


@dataclass(frozen=True)
class MinimizeRisk(Objective):
    """Minimise portfolio volatility (equivalently, variance).

    Penalties added to it (``MinimizeRisk() + objective.L1Penalty(0.01)``) are added to
    the volatility, so their strength is in units of volatility.

    >>> from mofinopt import constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> result = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])
    >>> {asset: round(weight, 3) for asset, weight in result.weights.items()}
    {'a': 0.727, 'b': 0.273}
    """

    def _maximizes(self) -> bool:
        """Risk is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the volatility bound ``t``."""
        return problem.volatility()


@dataclass(frozen=True, eq=False)
class MinimizeActiveRisk(Objective):
    """Minimise the ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))``.

    Passive management against a benchmark (MOSEK Portfolio Cookbook, section 7.4.2):
    the volatility of the active weights under the risk model being optimised, so a
    factor model keeps its factor structure (eq. 7.6). ``benchmark_weights`` is a
    mapping from asset to benchmark weight (every asset required) or an array in
    asset order. With no other constraints the optimum is the benchmark itself.

    Not to be confused with :class:`MinimizeTrackingError`, which fits a benchmark's
    return history by least squares over scenarios (chapter 12). Cap the tracking
    error instead with ``model.max_tracking_error(benchmark_weights, limit)``.

    >>> from mofinopt import objective
    >>> objective.MinimizeActiveRisk({"a": 0.6, "b": 0.4}).benchmark_weights
    {'a': 0.6, 'b': 0.4}
    >>> objective.MinimizeActiveRisk({"a": 0.6, "b": float("nan")})
    Traceback (most recent call last):
        ...
    ValueError: MinimizeActiveRisk: benchmark_weights must be a non-empty, finite vector
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        check_benchmark("MinimizeActiveRisk", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``t`` with ``t >= sigma(w - w_bm)``."""
        return problem.tracking_error(problem.align(self.benchmark_weights, "MinimizeActiveRisk.benchmark_weights"))


@dataclass(frozen=True, eq=False)
class MinimizeTrackingError(Objective):
    """Track a benchmark over return scenarios: minimise ``||R w - r_bm||^2``.

    Index tracking as constrained least squares (MOSEK Portfolio Cookbook, section
    12.1.3, eq. 12.9). ``scenarios`` is a ``T x n`` array of asset returns, one row
    per scenario (a date, say) and one column per asset; ``benchmark`` holds the
    benchmark's return in each of the ``T`` scenarios. ``assets`` labels the columns
    and is matched against the risk model's assets (every asset required); without
    it the columns are taken in the risk model's order. A cash position earns its
    rate in every scenario.

    The objective is the plain sum of squares, as in the cookbook. Divide both
    ``scenarios`` and ``benchmark`` by ``sqrt(T - 1)`` to make it a sample tracking
    variance, which keeps penalty strengths comparable across sample sizes. Add
    penalties with ``+``: ``MinimizeTrackingError(R, r) + L1Penalty(lam, target=x0) +
    MarketImpact(lam)`` is the cookbook's eq. 12.18 (with ``initial_weights=x0``).

    The risk model only defines the assets and reports the volatility: the scenarios
    alone decide the portfolio.

    >>> from mofinopt import objective
    >>> scenarios = [[0.01, 0.03], [-0.02, 0.01], [0.02, 0.00]]
    >>> goal = objective.MinimizeTrackingError(scenarios, [0.02, -0.01, 0.01], assets=["a", "b"])
    >>> goal.assets
    ('a', 'b')
    >>> objective.MinimizeTrackingError(scenarios, [0.02, -0.01])
    Traceback (most recent call last):
        ...
    ValueError: MinimizeTrackingError: benchmark must have one return per scenario (3), got shape (2,)
    """

    scenarios: ArrayLike
    benchmark: ArrayLike
    assets: Iterable[Hashable] | None = None

    def __post_init__(self) -> None:
        """Require a finite ``T x n`` scenario matrix, a matching benchmark and unique labels."""
        scenarios = np.asarray(self.scenarios, dtype=np.float64)
        if scenarios.ndim != 2 or 0 in scenarios.shape:
            msg = f"MinimizeTrackingError: scenarios must be a non-empty T x n matrix, got shape {scenarios.shape}"
            raise ValueError(msg)
        benchmark = np.asarray(self.benchmark, dtype=np.float64)
        if benchmark.shape != (scenarios.shape[0],):
            msg = (
                f"MinimizeTrackingError: benchmark must have one return per scenario ({scenarios.shape[0]}), "
                f"got shape {benchmark.shape}"
            )
            raise ValueError(msg)
        if not (np.isfinite(scenarios).all() and np.isfinite(benchmark).all()):
            msg = "MinimizeTrackingError: scenarios and benchmark must be finite"
            raise ValueError(msg)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "benchmark", benchmark)
        if self.assets is not None:
            object.__setattr__(self, "assets", labels(self.assets, scenarios.shape[1], "MinimizeTrackingError: asset"))

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _columns(self, problem: Problem) -> NDArray[np.float64]:
        """The scenario matrix with its columns in the risk model's asset order."""
        scenarios = cast("NDArray[np.float64]", self.scenarios)
        n = len(problem.assets)
        if self.assets is None:
            if scenarios.shape[1] != n:
                msg = f"MinimizeTrackingError: scenarios must have one column per asset ({n}), got {scenarios.shape[1]}"
                raise ValueError(msg)
            return scenarios
        given = cast("Labels", self.assets)
        check_labels(given, problem.assets, "MinimizeTrackingError.assets")
        column = {label: index for index, label in enumerate(given)}
        return scenarios[:, [column[asset] for asset in problem.assets]]

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``s`` with ``s >= ||R w - r_bm||^2`` (a rotated quadratic cone)."""
        benchmark = cast("NDArray[np.float64]", self.benchmark)
        residual = mf.Expr.sub(problem.scenario_returns(self._columns(problem)), benchmark)
        return problem.squared_norm(residual)


def _gaussian_mixture(problem: Problem, who: str) -> GaussianMixture:
    """``problem``'s risk model if it is a ``risk.GaussianMixture``; refuse any other."""
    model = problem.risk_model
    if not isinstance(model, GaussianMixture):
        msg = f"{who} needs a risk.GaussianMixture, got {type(model).__name__}"
        raise TypeError(msg)
    return model


@dataclass(frozen=True)
class MaximizeExpectedUtility(Objective):
    """Maximise expected exponential utility ``E[1 - exp(-risk_aversion * R)]`` (Cookbook, section 8.3.1).

    Needs a ``risk.GaussianMixture``: the problem is then conic (eq. 8.29), with one
    exponential cone per mixture component. The objective is the certainty equivalent
    ``-log E[exp(-d R)] / d``, which ``model.certainty_equivalent`` evaluates and which
    ranks portfolios exactly as the expected utility does; it is in units of return, so
    penalties subtract as usual. For a single Gaussian it is mean-variance with the same
    risk aversion. Pair it with a budget: like ``MeanVariance`` it scales quadratically.

    >>> from mofinopt import objective
    >>> objective.MaximizeExpectedUtility(risk_aversion=4.0)
    MaximizeExpectedUtility(risk_aversion=4.0)
    >>> objective.MaximizeExpectedUtility(risk_aversion=0.0)
    Traceback (most recent call last):
        ...
    ValueError: MaximizeExpectedUtility: risk_aversion must be positive and finite, got 0.0
    """

    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require a positive, finite risk aversion."""
        if not (0 < self.risk_aversion < math.inf):
            msg = f"MaximizeExpectedUtility: risk_aversion must be positive and finite, got {self.risk_aversion!r}"
            raise ValueError(msg)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``-z / d`` with ``z`` bounding the cumulant generating function from above."""
        model = _gaussian_mixture(problem, "MaximizeExpectedUtility")
        d = float(self.risk_aversion)
        return mf.Expr.mul(-1.0 / d, model._utility(problem, d))


@dataclass(frozen=True, eq=False, repr=False)
class MeanVariance(Objective):
    """Maximise ``mu' w - (risk_aversion / 2) * variance``.

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) the worst-case
    return over that set replaces ``mu' w``: with ``uncertainty.Ellipsoid(Q, gamma)``
    this is robust mean-variance, ``mu' w - gamma * sqrt(w' Q w) - (risk_aversion / 2)
    * variance`` (MOSEK Portfolio Cookbook, eq. 10.3).
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    uncertainty: UncertaintySet | None = None

    __repr__ = nominal_repr

    def __post_init__(self) -> None:
        """Require positive risk aversion and an uncertainty set or ``None``."""
        if not self.risk_aversion > 0:
            msg = "MeanVariance: risk_aversion must be positive"
            raise ValueError(msg)
        check_uncertainty("MeanVariance", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - (gamma / 2) v`` with ``v >= variance``.

        Inside ``frontier(..., risk_aversions=...)``, ``gamma`` is the swept parameter
        instead of ``risk_aversion``.
        """
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        swept = problem.parameters.get("risk_aversion")
        if swept is None:
            penalty = mf.Expr.mul(0.5 * self.risk_aversion, problem.variance())
        else:
            penalty = mf.Expr.mul(0.5, mf.Expr.mul(swept, problem.variance()))
        return mf.Expr.sub(worst_case_return(problem, mu, self.uncertainty), penalty)


@dataclass(frozen=True, eq=False, repr=False)
class MeanVolatility(Objective):
    """Maximise ``mu' w - risk_aversion * volatility``.

    The penalty is on volatility, not variance (MOSEK Portfolio Cookbook, eq. 2.4 and its
    conic form 2.9). For normally distributed returns with ``risk_aversion`` a z-score
    (1.645 for 95%), the objective is a return quantile, minus the value at risk.

    Every optimum is also a :class:`MeanVariance` optimum, with risk aversion
    ``risk_aversion / volatility``. Both terms scale linearly with the weights, though,
    which has two consequences. If some allowed direction earns more than
    ``risk_aversion`` per unit of volatility, the optimum is unbounded unless a
    leverage, position or risk limit stops it. And with
    :class:`~mofinopt.constraint.Cash` the optimum is at an end: all cash, or as much in
    risky assets as the other constraints allow (Cookbook, section 13.3). Use
    :class:`MeanVariance` to trade off cash against risky assets.
    ``risk_aversion=0`` is :class:`MaximizeReturn`. With ``uncertainty=`` (a set from
    :mod:`mofinopt.uncertainty`) the worst-case return over that set replaces ``mu' w``.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    uncertainty: UncertaintySet | None = None

    __repr__ = nominal_repr

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and an uncertainty set or ``None``."""
        if not (self.risk_aversion >= 0 and math.isfinite(self.risk_aversion)):
            msg = "MeanVolatility: risk_aversion must be finite and non-negative"
            raise ValueError(msg)
        check_uncertainty("MeanVolatility", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the (worst-case) return ``mu' w`` less ``delta t``, with ``t >= volatility``."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        wc_return = worst_case_return(problem, mu, self.uncertainty)
        return mf.Expr.sub(wc_return, mf.Expr.mul(float(self.risk_aversion), problem.volatility()))
