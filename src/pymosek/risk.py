"""Risk models, used as ``risk.SampleCovariance(cov)`` or ``risk.FactorRiskModel(B, F, d)``.

A risk model knows how risky a portfolio is. It also owns the risk-related limits,
which it hands out as constraints for :func:`pymosek.optimize`:

- ``model.max_volatility(0.10)``: expected standard deviation at most 10%;
- ``model.max_tracking_error(benchmark, 0.02)``: volatility of ``w - benchmark`` at most 2%;
- ``factor_model.exposure_bounds({"market": (0, 0)})``: factor exposure limits;
- ``scenario_model.max_cvar(0.05)``: conditional value at risk at most 5%;
- ``mixture_model.max_evar(0.08)``: entropic value at risk at most 8%.

Matrices are plain arrays; name their rows with ``assets=`` (and ``factors=``), or
leave them out to get ``0 .. n-1``. Per-asset vectors are a mapping from asset to
value, or an array in asset order.

>>> import numpy as np
>>> from pymosek import risk
>>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
>>> round(model.volatility([0.5, 0.5]), 4)
0.1803
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Mapping
from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from pymosek._bounds import (
    Bound,
    bounded,
    check_bound,
    check_exposures,
    check_factor_covariance,
    check_specific_variance,
)
from pymosek._linalg import psd_factor
from pymosek._problem import Labels, Vector, align, labelled, labels
from pymosek.constraint import Constraint

if TYPE_CHECKING:
    from pymosek._problem import Problem


class RiskModel(ABC):
    """Base class for risk models.

    A subclass provides :meth:`covariance` and the private ``_risk_vector`` hook: an
    affine expression in the weights whose Euclidean norm is the portfolio volatility.
    """

    def __init__(self, assets: Labels) -> None:
        """Remember the asset labels (already validated by :func:`labels`)."""
        self._assets = assets

    @property
    def assets(self) -> Labels:
        """The asset labels, in the model's order."""
        return self._assets

    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return len(self._assets)

    def _weights(self, weights: Vector) -> NDArray[np.float64]:
        """Align portfolio weights onto the model's assets."""
        return align(weights, self._assets, "weights")

    @abstractmethod
    def covariance(self) -> NDArray[np.float64]:
        """The full asset covariance matrix, rows and columns in :attr:`assets` order."""

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``w' Sigma w``."""
        w = self._weights(weights)
        return float(w @ self.covariance() @ w)

    def volatility(self, weights: Vector) -> float:
        """Portfolio volatility (expected standard deviation) ``sqrt(w' Sigma w)``."""
        return float(np.sqrt(max(self.variance(weights), 0.0)))

    def risk_contributions(self, weights: Vector) -> dict[Hashable, float]:
        """Each asset's share of the volatility, ``w_i (Sigma w)_i / volatility``.

        The contributions add up to the volatility (Euler's decomposition). A zero
        portfolio contributes nothing.

        >>> import numpy as np
        >>> from pymosek import risk
        >>> model = risk.SampleCovariance(np.diag([0.04, 0.09]), assets=["a", "b"])
        >>> {k: round(v, 3) for k, v in model.risk_contributions([0.6, 0.4]).items()}
        {'a': 0.085, 'b': 0.085}
        """
        w = self._weights(weights)
        marginal = self.covariance() @ w
        volatility = self.volatility(w)
        if volatility == 0.0:
            return labelled(np.zeros_like(w), self._assets)
        return labelled(w * marginal / volatility, self._assets)

    def max_volatility(self, limit: float) -> Constraint:
        """Constraint: the portfolio's volatility under this model is at most ``limit``."""
        return _MaxVolatility(self, limit)

    def _benchmark(self, benchmark_weights: Vector) -> NDArray[np.float64]:
        """Align benchmark weights onto the model's assets; they must be finite."""
        benchmark = align(benchmark_weights, self._assets, "benchmark_weights")
        if not np.all(np.isfinite(benchmark)):
            msg = "benchmark_weights must be finite"
            raise ValueError(msg)
        return benchmark

    def tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))`` (Cookbook, section 7.2).

        The volatility of the active weights ``w - w_bm``: how far the portfolio's
        return is expected to stray from the benchmark's.

        >>> import numpy as np
        >>> from pymosek import risk
        >>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
        >>> round(model.tracking_error([0.6, 0.4], [0.5, 0.5]), 4)
        0.0361
        """
        return self.volatility(self._weights(weights) - self._benchmark(benchmark_weights))

    def max_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: the tracking error (see :meth:`tracking_error`) is at most ``limit`` (Cookbook, eq. 7.5)."""
        return _MaxTrackingError(self, benchmark_weights, limit)

    @abstractmethod
    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """Affine expression in ``problem.weights`` whose norm is the volatility."""

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Affine expression whose norm is the volatility of ``w - benchmark``.

        This default factors :meth:`covariance` (a dense ``n x n`` factor), so a new
        risk model needs nothing more than ``covariance`` and ``_risk_vector``; the
        built-in models override it to reuse their own structure.
        """
        g = psd_factor(self.covariance())
        return mf.Expr.mul(mf.Matrix.dense(g.T), mf.Expr.sub(problem.weights, benchmark))


class _MaxVolatility(Constraint):
    """``volatility <= limit``, bound to the risk model that created it."""

    #: The method name that made it, for messages and the repr.
    _name = "max_volatility"

    def __init__(self, model: RiskModel, limit: float) -> None:
        """Require a positive limit."""
        if not limit > 0:
            msg = f"{self._name}: limit must be positive"
            raise ValueError(msg)
        self.model = model
        self.limit = limit

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.{self._name}({self.limit!r})"

    def _check_model(self, problem: Problem) -> None:
        """Refuse a limit made by a different model."""
        if problem.risk_model is not self.model:
            msg = f"{self._name} was created by a different risk model than the one being optimised"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Cap the volatility; refuse a limit made by a different model."""
        self._check_model(problem)
        problem.cap_volatility(self.limit)


class _MaxTrackingError(_MaxVolatility):
    """``tracking error <= limit``, bound to the risk model that created it."""

    _name = "max_tracking_error"

    def __init__(self, model: RiskModel, benchmark_weights: Vector, limit: float) -> None:
        """Require a positive limit and benchmark weights that match the model's assets."""
        super().__init__(model, limit)
        self.benchmark = model._benchmark(benchmark_weights)

    def __repr__(self) -> str:
        """Read like the call that made it, the benchmark shortened to ``...``."""
        return f"{type(self.model).__name__}.{self._name}(..., {self.limit!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the tracking error; refuse a limit made by a different model."""
        self._check_model(problem)
        problem.cap_tracking_error(self.benchmark, self.limit)


class SampleCovariance(RiskModel):
    """Risk from a full covariance matrix.

    Args:
        covariance: The ``n x n`` covariance matrix, symmetric PSD.
        assets: Labels for its rows (and columns), e.g. tickers; ``0 .. n-1`` if omitted.

    """

    def __init__(self, covariance: ArrayLike, assets: Iterable[Hashable] | None = None) -> None:
        """Validate the matrix (square, symmetric, PSD) and factor it."""
        sigma = np.asarray(covariance, dtype=np.float64)
        if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or sigma.shape[0] == 0:
            msg = f"covariance must be a non-empty square matrix, got shape {sigma.shape}"
            raise ValueError(msg)
        super().__init__(labels(assets, sigma.shape[0], "asset"))
        self._sigma = sigma
        self._g = psd_factor(sigma)

    def covariance(self) -> NDArray[np.float64]:
        """The covariance matrix (a copy), rows and columns in :attr:`assets` order."""
        return self._sigma.copy()

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``Sigma = G G'``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``G' (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), mf.Expr.sub(problem.weights, benchmark))


class FactorRiskModel(RiskModel):
    """Risk from a factor model ``Sigma = B F B' + diag(d)``.

    Args:
        exposures: Factor exposures ``B``, an ``n x k`` array (assets x factors).
        factor_covariance: Factor covariance ``F`` (``k x k``, in ``factors`` order),
            symmetric PSD.
        specific_variance: Idiosyncratic variances ``d`` (one per asset, >= 0): a
            mapping from asset to variance, or an array in asset order.
        assets: Labels for the rows of ``B``, e.g. tickers; ``0 .. n-1`` if omitted.
        factors: Labels for the columns of ``B``, e.g. ``["market", "value"]``;
            ``0 .. k-1`` if omitted.

    The covariance is never formed when optimising: factor exposures ``y = B' w`` get
    their own variables, so ``B`` stays sparse and only the small ``k x k`` factor
    block enters the risk term.

    """

    def __init__(
        self,
        exposures: ArrayLike,
        factor_covariance: ArrayLike,
        specific_variance: Vector,
        assets: Iterable[Hashable] | None = None,
        factors: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate and align the inputs."""
        b = np.asarray(exposures, dtype=np.float64)
        check_exposures(b)
        n, k = b.shape
        super().__init__(labels(assets, n, "asset"))
        self._factors = labels(factors, k, "factor")

        f = np.asarray(factor_covariance, dtype=np.float64)
        check_factor_covariance(f, k)

        d = align(specific_variance, self.assets, "specific_variance")
        check_specific_variance(d, n)

        self._b, self._f, self._d = b, f, d
        self._chol_t = psd_factor(f, "factor_covariance").T  # L', with F = L L'

    @property
    def factors(self) -> Labels:
        """The factor labels, in the model's order."""
        return self._factors

    def covariance(self) -> NDArray[np.float64]:
        """The implied dense covariance ``B F B' + diag(d)``, in :attr:`assets` order."""
        return self._b @ self._f @ self._b.T + np.diag(self._d)

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``y' F y + w' diag(d) w`` with ``y = B' w``."""
        w = self._weights(weights)
        y = self._b.T @ w
        return float(y @ self._f @ y + self._d @ w**2)

    def factor_exposures(self, weights: Vector) -> dict[Hashable, float]:
        """Net factor exposures ``B' w`` of a portfolio, as ``{factor: exposure}``."""
        return labelled(self._b.T @ self._weights(weights), self._factors)

    def factor_volatility(self, weights: Vector) -> float:
        """The volatility from factor risk alone, ``sqrt(y' F y)`` with ``y = B' w``."""
        y = self._b.T @ self._weights(weights)
        return float(np.sqrt(max(float(y @ self._f @ y), 0.0)))

    def specific_volatility(self, weights: Vector) -> float:
        """The volatility from specific (idiosyncratic) risk alone, ``sqrt(sum(d * w^2))``."""
        w = self._weights(weights)
        return float(np.sqrt(self._d @ w**2))

    def max_factor_volatility(self, limit: float) -> Constraint:
        """Constraint: the factor part of the volatility, ``sqrt(y' F y)``, is at most ``limit``.

        Total variance is factor variance plus specific variance, so this caps the
        risk the portfolio takes through its factor exposures while leaving the
        stock-specific bets free (MOSEK Portfolio Cookbook, section 5.3.2).
        """
        return _MaxFactorVolatility(self, limit)

    def max_specific_volatility(self, limit: float) -> Constraint:
        """Constraint: the specific part of the volatility, ``sqrt(sum(d * w^2))``, is at most ``limit``.

        Caps the stock-specific (idiosyncratic) risk, which factor exposures cannot
        hedge, while leaving the factor bets free (MOSEK Portfolio Cookbook, section 5.3.2).
        """
        return _MaxSpecificVolatility(self, limit)

    def exposure_bounds(self, bounds: Mapping[object, Bound]) -> Constraint:
        """Constraint: limits on factor exposures, e.g. ``{"market": (0, 0), "value": (None, 0.1)}``.

        Each value is ``(lower, upper)``; either side may be ``None`` (open).
        """
        return _ExposureBounds(self, dict(bounds))

    def _factor_exposure(self, problem: Problem) -> mf.Variable:
        """The shared ``y = B' w`` variables of ``problem``."""

        def build() -> mf.Variable:
            """Create ``y`` and the linear constraint ``y = B' w``."""
            y = problem.model.variable(problem.name("factor_exposure"), len(self._factors), mf.Domain.unbounded())
            problem.model.constraint(
                mf.Expr.sub(y, mf.Expr.mul(mf.Matrix.dense(self._b.T), problem.weights)),
                mf.Domain.equalsTo(0.0),
            )
            return y

        return problem.cached("factor_exposure", build)

    def _factor_risk_vector(self, problem: Problem) -> mf.Expression:
        """``L' y`` with ``y = B' w`` and ``F = L L'``: its norm is the factor volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._chol_t), self._factor_exposure(problem))

    def _specific_risk_vector(self, problem: Problem) -> mf.Expression:
        """``sqrt(d) * w``: its norm is the specific volatility."""
        return mf.Expr.mulElm(np.sqrt(self._d), problem.weights)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``(L' y, sqrt(d) * w)``: the factor and specific parts stacked."""
        return mf.Expr.vstack(self._factor_risk_vector(problem), self._specific_risk_vector(problem))

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``(L' (y - B' w_bm), sqrt(d) * (w - w_bm))``: the active factor and specific parts (Cookbook, eq. 7.6)."""
        active_exposure = mf.Expr.sub(self._factor_exposure(problem), self._b.T @ benchmark)
        return mf.Expr.vstack(
            mf.Expr.mul(mf.Matrix.dense(self._chol_t), active_exposure),
            mf.Expr.mulElm(np.sqrt(self._d), mf.Expr.sub(problem.weights, benchmark)),
        )


class _MaxFactorVolatility(_MaxVolatility):
    """``factor volatility <= limit``, bound to the factor model that created it."""

    _name = "max_factor_volatility"

    def _apply(self, problem: Problem) -> None:
        """Cap ``||L' y||``; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("FactorRiskModel", self.model)
        problem.cap_norm(model._factor_risk_vector(problem), self.limit)


class _MaxSpecificVolatility(_MaxVolatility):
    """``specific volatility <= limit``, bound to the factor model that created it."""

    _name = "max_specific_volatility"

    def _apply(self, problem: Problem) -> None:
        """Cap ``||sqrt(d) * w||``; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("FactorRiskModel", self.model)
        problem.cap_norm(model._specific_risk_vector(problem), self.limit)


class _ExposureBounds(Constraint):
    """Factor exposure limits, bound to the factor model that created them."""

    def __init__(self, model: FactorRiskModel, bounds: dict[object, Bound]) -> None:
        """Validate factor names and bounds immediately."""
        if not bounds:
            msg = "exposure_bounds: name at least one factor"
            raise ValueError(msg)
        unknown = [factor for factor in bounds if factor not in model.factors]
        if unknown:
            msg = f"exposure_bounds: unknown factors {unknown}; the model has {list(model.factors)}"
            raise ValueError(msg)
        for factor, bound in bounds.items():
            check_bound(f"exposure_bounds[{factor!r}]", bound)
        self.model = model
        self.bounds = bounds

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"FactorRiskModel.exposure_bounds({self.bounds!r})"

    def _apply(self, problem: Problem) -> None:
        """Bound each named factor's exposure; refuse bounds made by a different model."""
        if problem.risk_model is not self.model:
            msg = "exposure_bounds was created by a different risk model than the one being optimised"
            raise ValueError(msg)
        y = self.model._factor_exposure(problem)
        for factor, bound in self.bounds.items():
            bounded(problem, y.index(self.model.factors.index(factor)), bound)


def _target(name: str, target: float | None) -> float | None:
    """Require a finite target return, or ``None`` for the portfolio's mean."""
    if target is None:
        return None
    if not np.isfinite(target):
        msg = f"{name}: target must be a finite return or None (the portfolio mean), got {target!r}"
        raise ValueError(msg)
    return float(target)


def _confidence(name: str, confidence: float) -> float:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{name}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)
    return float(confidence)


def _alpha(name: str, alpha: float) -> float:
    """Require an alpha-shortfall level strictly between 0 and 1."""
    if not 0 < alpha < 1:
        msg = f"{name}: alpha must be between 0 and 1, got {alpha!r}"
        raise ValueError(msg)
    return float(alpha)


def _threshold(name: str, threshold: float) -> float:
    """Require a positive, finite Huber threshold."""
    if not 0 < threshold < float("inf"):
        msg = f"{name}: threshold must be positive and finite, got {threshold!r}"
        raise ValueError(msg)
    return float(threshold)


class ScenarioRiskModel(RiskModel):
    """Risk from return scenarios: ``T`` joint outcomes of the ``n`` asset returns.

    The scenarios are the rows of a ``T x n`` array, each with a probability (equal if
    ``probabilities`` is omitted): a historical sample, a bootstrap or a Monte Carlo
    simulation. Like every risk model it has a covariance, here the
    probability-weighted scenario covariance, so ``objective.MinimizeRisk`` and
    :meth:`max_volatility` work as usual. It also knows the conditional value at risk
    (MOSEK Portfolio Cookbook, section 8.2.2): :meth:`cvar` evaluates it,
    :meth:`max_cvar` limits it, and ``objective.MinimizeCVaR`` and
    ``objective.MeanCVaR`` optimise it. Likewise the downside (semi-)deviation below a
    target return (section 8.1.2): :meth:`semi_deviation`, :meth:`max_semi_deviation`,
    ``objective.MinimizeSemiDeviation`` and ``objective.MeanSemiDeviation``. The deviation
    measures of section 8.1.1 work the same way: :meth:`mad` (mean absolute deviation),
    :meth:`alpha_shortfall` and :meth:`huber`, each with a ``max_*`` limit and
    ``objective.Minimize*`` objectives.
    The entropic value at risk (section 8.2.3), an upper bound on the CVaR, works the same
    way: :meth:`evar`, :meth:`max_evar` and ``objective.MinimizeEVaR``.
    Against a benchmark, the linear tracking-error measures of section 7.4.3 are
    :meth:`absolute_tracking_error` and :meth:`downside_tracking_error`, each with a
    ``max_*`` limit and an ``objective.Minimize*`` objective.

    Args:
        scenarios: The ``T x n`` scenario returns, one row per scenario and one column
            per asset; finite.
        probabilities: ``T`` non-negative scenario probabilities adding up to one;
            ``1/T`` each if omitted.
        assets: Labels for the columns, e.g. tickers; ``0 .. n-1`` if omitted.

    >>> from pymosek import risk
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.cvar([0.5, 0.5], confidence=0.75), 4)
    0.015

    """

    def __init__(
        self,
        scenarios: ArrayLike,
        probabilities: ArrayLike | None = None,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the scenarios and probabilities."""
        r = np.asarray(scenarios, dtype=np.float64)
        if r.ndim != 2 or 0 in r.shape:
            msg = f"ScenarioRiskModel: scenarios must be a non-empty T x n matrix, got shape {r.shape}"
            raise ValueError(msg)
        if not np.isfinite(r).all():
            msg = "ScenarioRiskModel: scenarios must be finite"
            raise ValueError(msg)
        t = r.shape[0]
        if probabilities is None:
            p = np.full(t, 1.0 / t)
        else:
            p = np.asarray(probabilities, dtype=np.float64)
            if p.shape != (t,):
                msg = f"ScenarioRiskModel: probabilities must have one entry per scenario ({t}), got shape {p.shape}"
                raise ValueError(msg)
            if not (np.isfinite(p).all() and (p >= 0).all() and abs(p.sum() - 1.0) <= 1e-9):
                msg = "ScenarioRiskModel: probabilities must be non-negative and add up to one"
                raise ValueError(msg)
        super().__init__(labels(assets, r.shape[1], "asset"))
        self._scenarios = r
        self._probabilities = p
        self._centred = np.sqrt(p)[:, None] * (r - p @ r)

    @property
    def scenarios(self) -> NDArray[np.float64]:
        """The ``T x n`` scenario returns (a copy), columns in :attr:`assets` order."""
        return self._scenarios.copy()

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The scenario probabilities (a copy)."""
        return self._probabilities.copy()

    def expected_returns(self) -> dict[Hashable, float]:
        """The probability-weighted mean return of each asset, ``p' R``."""
        return labelled(self._probabilities @ self._scenarios, self._assets)

    def covariance(self) -> NDArray[np.float64]:
        """The probability-weighted scenario covariance, ``sum_s p_s (r_s - m)(r_s - m)'``."""
        return self._centred.T @ self._centred

    def cvar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Conditional value at risk: the expected loss ``-r' w`` in the worst ``1 - confidence`` of outcomes.

        Losses are negative returns, so a positive CVaR is a loss. The tail holds
        exactly ``1 - confidence`` of probability: a scenario straddling the cut counts
        in part (Rockafellar and Uryasev's definition for discrete distributions).
        """
        level = _confidence("cvar", confidence)
        losses = -(self._scenarios @ self._weights(weights))
        order = np.argsort(-losses, kind="stable")
        p = self._probabilities[order]
        before = np.cumsum(p) - p
        tail = 1.0 - level
        taken = np.clip(tail - before, 0.0, p)
        return float(taken @ losses[order] / tail)

    def max_cvar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's CVaR (see :meth:`cvar`) is at most ``limit`` (Cookbook, eq. 8.15)."""
        return _MaxCVaR(self, limit, confidence)

    def semi_deviation(self, weights: Vector, target: float | None = None) -> float:
        """Downside deviation ``sqrt(sum_k p_k max(tau - r_k' w, 0)^2)`` (Cookbook, section 8.1.2).

        Only returns below ``tau`` count: ``tau`` is ``target``, or the portfolio's mean
        return when ``target`` is ``None``. It is in units of return, like the
        volatility, and for scenarios symmetric about the mean it is the volatility
        divided by ``sqrt(2)``.
        """
        tau = _target("semi_deviation", target)
        returns = self._scenarios @ self._weights(weights)
        reference = self._probabilities @ returns if tau is None else tau
        shortfall = np.maximum(reference - returns, 0.0)
        return float(np.sqrt(self._probabilities @ shortfall**2))

    def max_semi_deviation(self, limit: float, target: float | None = None) -> Constraint:
        """Constraint: the portfolio's downside deviation (see :meth:`semi_deviation`) is at most ``limit``."""
        return _MaxSemiDeviation(self, limit, target)

    def _semi_deviation(self, problem: Problem, target: float | None) -> mf.Variable:
        """Upper bound on the downside deviation below ``target``, built once per target."""
        return problem.semi_deviation(self._scenarios, self._probabilities, target)

    def evar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic value at risk of the loss ``-r' w`` (MOSEK Portfolio Cookbook, section 8.2.3).

        ``EVaR = inf_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))``, the
        tightest upper bound on the value at risk that the Chernoff inequality gives.
        It is never below :meth:`cvar`, and is at most the worst loss (its limit as
        ``z -> 0``). For normally distributed losses with mean ``m`` and standard
        deviation ``s`` it is ``m + s sqrt(-2 log(1 - confidence))``.
        """
        level = _confidence("evar", confidence)
        keep = self._probabilities > 0
        losses = -(self._scenarios[keep] @ self._weights(weights))
        return _evar(losses, self._probabilities[keep], level)

    def max_evar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EVaR (see :meth:`evar`) is at most ``limit``."""
        return _MaxEVaR(self, limit, confidence)

    def _evar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the EVaR at ``confidence`` (exponential cones), built once per level."""
        return problem.evar(self._scenarios, self._probabilities, confidence)

    def _cvar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the CVaR at ``confidence`` (Rockafellar-Uryasev), built once per level."""
        return problem.cvar(self._scenarios, self._probabilities, confidence)

    def _portfolio_returns(self, weights: Vector) -> NDArray[np.float64]:
        """The portfolio return ``r_s' w`` in every scenario."""
        return self._scenarios @ self._weights(weights)

    def mad(self, weights: Vector) -> float:
        """Mean absolute deviation ``sum_s p_s |y_s - p' y|`` of the portfolio return ``y = R w``.

        The deviation is from the mean (Konno and Yamazaki's L1 risk; MOSEK Portfolio
        Cookbook, section 8.1.1.3). For normal returns it is ``sqrt(2 / pi)`` times the
        volatility. The median-based variant is ``alpha_shortfall(w, alpha=0.5)``.
        """
        y = self._portfolio_returns(weights)
        p = self._probabilities
        return float(p @ np.abs(y - p @ y))

    def max_mad(self, limit: float) -> Constraint:
        """Constraint: the portfolio's mean absolute deviation (see :meth:`mad`) is at most ``limit``."""
        return _MaxMAD(self, limit)

    def _mad(self, problem: Problem) -> mf.Expression:
        """Upper bound on the mean absolute deviation, built once."""
        return problem.mad(self._scenarios - self._probabilities @ self._scenarios, self._probabilities)

    def alpha_shortfall(self, weights: Vector, alpha: float = 0.05) -> float:
        """The alpha-shortfall ``min_q E[alpha (y - q)^+ + (1 - alpha) (q - y)^+]`` of ``y = R w``.

        An asymmetric deviation (MOSEK Portfolio Cookbook, section 8.1.1.2): returns
        below the alpha-quantile ``q`` weigh ``(1 - alpha) / alpha`` times more than
        those above it. It equals ``alpha * (mean + CVaR at confidence 1 - alpha)``,
        the mean's distance from the worst ``alpha`` of outcomes; ``alpha = 0.5`` gives
        half the mean absolute deviation from the median.
        """
        level = _alpha("alpha_shortfall", alpha)
        y = self._portfolio_returns(weights)
        order = np.argsort(y, kind="stable")
        y, p = y[order], self._probabilities[order]
        # The objective is convex and piecewise linear in q with kinks at the y_s, so
        # its minimum is at one of them: f(y_k) = alpha (E y - y_k) + sum_{s <= k} p_s (y_k - y_s).
        below = np.cumsum(p) * y - np.cumsum(p * y)
        return float(np.min(level * (p @ y - y) + below))

    def max_alpha_shortfall(self, limit: float, alpha: float = 0.05) -> Constraint:
        """Constraint: the portfolio's alpha-shortfall (see :meth:`alpha_shortfall`) is at most ``limit``."""
        return _MaxAlphaShortfall(self, limit, alpha)

    def _alpha_shortfall(self, problem: Problem, alpha: float) -> mf.Expression:
        """Upper bound on the alpha-shortfall at ``alpha`` (cookbook eq. 8.4), built once per level."""
        return problem.alpha_shortfall(self._scenarios, self._probabilities, alpha)

    def huber(self, weights: Vector, threshold: float) -> float:
        """Huber risk ``min_q sum_s p_s h(y_s - q)`` of ``y = R w``.

        ``h(z) = z^2`` for ``|z| <= threshold`` and ``2 threshold |z| - threshold^2``
        beyond (MOSEK Portfolio Cookbook, section 8.1.1.4): the variance for small
        deviations, linear in the tails, so outlying scenarios weigh less. It is in
        units of squared return: when no scenario deviates from the mean by more than
        the threshold, it equals the variance.
        """
        c = _threshold("huber", threshold)
        y = self._portfolio_returns(weights)
        p = self._probabilities
        # The objective is convex and differentiable in q; its derivative,
        # -2 sum_s p_s clip(y_s - q, -c, c), increases in q. Bisect for its zero.
        low, high = float(np.min(y)), float(np.max(y))
        for _ in range(200):
            q = 0.5 * (low + high)
            if p @ np.clip(y - q, -c, c) > 0:
                low = q
            else:
                high = q
        z = np.abs(y - 0.5 * (low + high))
        return float(p @ np.where(z <= c, z**2, 2 * c * z - c**2))

    def max_huber(self, limit: float, threshold: float) -> Constraint:
        """Constraint: the portfolio's Huber risk (see :meth:`huber`) is at most ``limit``."""
        return _MaxHuber(self, limit, threshold)

    def _huber(self, problem: Problem, threshold: float) -> mf.Expression:
        """Upper bound on the Huber risk at ``threshold`` (cookbook eq. 8.8), built once per threshold."""
        return problem.huber(self._scenarios, self._probabilities, threshold)

    def absolute_tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|`` (Cookbook, section 7.4.3).

        A linear alternative to :meth:`tracking_error`, less sensitive to outlying
        scenarios. It is not demeaned: a constant gap to the benchmark counts in full.

        >>> from pymosek import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.02, 0.01]])
        >>> round(model.absolute_tracking_error([1.0, 0.0], [0.5, 0.5]), 4)
        0.0125
        """
        active = self._scenarios @ (self._weights(weights) - self._benchmark(benchmark_weights))
        return float(self._probabilities @ np.abs(active))

    def max_absolute_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: :meth:`absolute_tracking_error` is at most ``limit`` (Cookbook, eq. 7.3)."""
        return _MaxAbsoluteTrackingError(self, benchmark_weights, limit)

    def downside_tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)`` (Cookbook, section 7.4.3).

        The first lower partial moment of the active return: only scenarios in which
        the portfolio trails the benchmark count. For active returns symmetric about
        zero it is half the :meth:`absolute_tracking_error`.
        """
        active = self._scenarios @ (self._weights(weights) - self._benchmark(benchmark_weights))
        return float(self._probabilities @ np.maximum(-active, 0.0))

    def max_downside_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: :meth:`downside_tracking_error` is at most ``limit`` (Cookbook, eq. 7.4)."""
        return _MaxDownsideTrackingError(self, benchmark_weights, limit)

    def _absolute_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the mean absolute active return, built once per benchmark."""
        return problem.absolute_tracking_error(self._scenarios, self._probabilities, benchmark)

    def _downside_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the expected shortfall below the benchmark, built once per benchmark."""
        return problem.downside_tracking_error(self._scenarios, self._probabilities, benchmark)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) w``, whose norm is the scenario volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), mf.Expr.sub(problem.weights, benchmark))


class _MaxAbsoluteTrackingError(_MaxTrackingError):
    """``mean absolute active return <= limit``, bound to the scenario model that created it."""

    _name = "max_absolute_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._absolute_tracking_error(problem, self.benchmark)
        problem.model.constraint(bound, mf.Domain.lessThan(float(self.limit)))


class _MaxDownsideTrackingError(_MaxTrackingError):
    """``expected shortfall below the benchmark <= limit``, bound to the scenario model that created it."""

    _name = "max_downside_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._downside_tracking_error(problem, self.benchmark)
        problem.model.constraint(bound, mf.Domain.lessThan(float(self.limit)))


class _MaxMAD(_MaxVolatility):
    """``MAD <= limit``, bound to the scenario model that created it."""

    _name = "max_mad"

    def _apply(self, problem: Problem) -> None:
        """Cap the MAD bound; refuse a limit made by a different model."""
        self._check_model(problem)
        mad = cast("ScenarioRiskModel", self.model)._mad(problem)
        problem.model.constraint(mad, mf.Domain.lessThan(float(self.limit)))


class _MaxAlphaShortfall(_MaxVolatility):
    """``alpha-shortfall <= limit`` at a level ``alpha``, bound to the scenario model that created it."""

    _name = "max_alpha_shortfall"

    def __init__(self, model: ScenarioRiskModel, limit: float, alpha: float) -> None:
        """Require a positive limit and ``alpha`` in (0, 1)."""
        super().__init__(model, limit)
        self.alpha = _alpha("max_alpha_shortfall", alpha)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_alpha_shortfall({self.limit!r}, alpha={self.alpha!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the alpha-shortfall bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._alpha_shortfall(problem, self.alpha)
        problem.model.constraint(bound, mf.Domain.lessThan(float(self.limit)))


class _MaxHuber(_MaxVolatility):
    """``Huber risk <= limit`` at a threshold, bound to the scenario model that created it."""

    _name = "max_huber"

    def __init__(self, model: ScenarioRiskModel, limit: float, threshold: float) -> None:
        """Require a positive limit and a positive, finite threshold."""
        super().__init__(model, limit)
        self.threshold = _threshold("max_huber", threshold)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_huber({self.limit!r}, threshold={self.threshold!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the Huber bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._huber(problem, self.threshold)
        problem.model.constraint(bound, mf.Domain.lessThan(float(self.limit)))


def _evar(losses: NDArray[np.float64], p: NDArray[np.float64], confidence: float) -> float:
    """``min_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))`` for losses ``L``.

    The function is convex in ``z``, so it is unimodal in ``log z``: a golden-section
    search over a wide bracket around the losses' scale finds its minimum. Its limit as
    ``z -> 0`` is the worst loss, which bounds the result from above.
    """
    worst = float(np.max(losses))
    spread = float(worst - np.min(losses))
    if spread == 0.0:
        return worst
    k = -np.log(1.0 - confidence)
    log_p = np.log(p)

    def value(s: float) -> float:
        """The objective at ``z = exp(s)``, with a stable log-sum-exp."""
        z = np.exp(s)
        return float(z * (worst / z + np.log(np.exp(log_p + (losses - worst) / z).sum()) + k))

    golden = (np.sqrt(5.0) - 1.0) / 2.0
    lo, hi = np.log(spread) - 30.0, np.log(spread) + 30.0
    a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fa, fb = value(a), value(b)
    for _ in range(200):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = hi - golden * (hi - lo)
            fa = value(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + golden * (hi - lo)
            fb = value(b)
    return min(fa, fb, worst)


class _MaxEVaR(_MaxVolatility):
    """``EVaR <= limit`` at a confidence level, bound to the scenario or mixture model that created it."""

    _name = "max_evar"

    def __init__(self, model: ScenarioRiskModel | GaussianMixture, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1); a negative limit is allowed."""
        if not np.isfinite(limit):
            msg = "max_evar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = _confidence("max_evar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.max_evar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the EVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        evar = cast("ScenarioRiskModel | GaussianMixture", self.model)._evar(problem, self.confidence)
        problem.model.constraint(evar, mf.Domain.lessThan(self.limit))


class _MaxCVaR(_MaxVolatility):
    """``CVaR <= limit`` at a confidence level, bound to the scenario model that created it."""

    _name = "max_cvar"

    def __init__(self, model: ScenarioRiskModel, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1).

        A CVaR can be negative (a portfolio that gains even in its worst outcomes),
        so the limit need not be positive.
        """
        if not np.isfinite(limit):
            msg = "max_cvar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = _confidence("max_cvar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_cvar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the CVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        cvar = cast("ScenarioRiskModel", self.model)._cvar(problem, self.confidence)
        problem.model.constraint(cvar, mf.Domain.lessThan(self.limit))


class _MaxSemiDeviation(_MaxVolatility):
    """``downside deviation <= limit`` below a target, bound to the scenario model that created it."""

    _name = "max_semi_deviation"

    def __init__(self, model: ScenarioRiskModel, limit: float, target: float | None) -> None:
        """Require a positive, finite limit and a finite target (or ``None``)."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_semi_deviation: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.target = _target("max_semi_deviation", target)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_semi_deviation({self.limit!r}, target={self.target!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the downside deviation; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._semi_deviation(problem, self.target)
        problem.model.constraint(bound, mf.Domain.lessThan(self.limit))


class GaussianMixture(RiskModel):
    """Risk from Gaussian-mixture returns: regime ``k`` has probability ``p_k`` and returns ``N(mu_k, S_k)``.

    A mixture of ``K`` Gaussians can be skewed and fat-tailed; each component reads as
    the return distribution in one market regime (MOSEK Portfolio Cookbook, section
    8.3). The optimisation problems grow with ``K``, not with a number of scenarios.
    Like every risk model it has a covariance, here the mixture's (law of total
    variance), so ``objective.MinimizeRisk`` and :meth:`max_volatility` work as usual.
    It also knows the mixture-specific measures:

    - :meth:`certainty_equivalent` evaluates expected exponential utility, and
      ``objective.MaximizeExpectedUtility`` maximises it (section 8.3.1);
    - :meth:`evar` evaluates the entropic value at risk, :meth:`max_evar` limits it and
      ``objective.MinimizeEVaR`` minimises it (section 8.3.2).

    With ``K = 1`` it is a single Gaussian ``N(mu, S)``; with every ``S_k = 0`` it is a
    scenario distribution.

    Args:
        probabilities: The ``K`` component probabilities, positive and adding up to one.
        means: The ``K x n`` component mean returns, one row per component.
        covariances: The ``K x n x n`` component covariance matrices, each symmetric PSD.
        assets: Labels for the columns, e.g. tickers; ``0 .. n-1`` if omitted.

    >>> from pymosek import risk
    >>> calm = ([0.01, 0.01], [[0.01, 0.0], [0.0, 0.02]])
    >>> crash = ([-0.10, -0.02], [[0.09, 0.0], [0.0, 0.04]])
    >>> model = risk.GaussianMixture([0.9, 0.1], [calm[0], crash[0]], [calm[1], crash[1]])
    >>> round(model.evar([0.5, 0.5], confidence=0.95), 2)
    0.35

    """

    def __init__(
        self,
        probabilities: ArrayLike,
        means: ArrayLike,
        covariances: ArrayLike,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the components and factor each covariance."""
        p = np.asarray(probabilities, dtype=np.float64)
        if p.ndim != 1 or p.size == 0:
            msg = f"GaussianMixture: probabilities must be a non-empty vector, got shape {p.shape}"
            raise ValueError(msg)
        if not (np.isfinite(p).all() and (p > 0).all() and abs(p.sum() - 1.0) <= 1e-9):
            msg = "GaussianMixture: probabilities must be positive and add up to one"
            raise ValueError(msg)
        k = p.size
        mu = np.asarray(means, dtype=np.float64)
        if mu.ndim != 2 or mu.shape[0] != k or mu.shape[1] == 0:
            msg = f"GaussianMixture: means must be a K x n matrix with K = {k} components, got shape {mu.shape}"
            raise ValueError(msg)
        n = mu.shape[1]
        sigma = np.asarray(covariances, dtype=np.float64)
        if sigma.shape != (k, n, n):
            msg = f"GaussianMixture: covariances must have shape {(k, n, n)} (K x n x n), got {sigma.shape}"
            raise ValueError(msg)
        if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
            msg = "GaussianMixture: means and covariances must be finite"
            raise ValueError(msg)
        super().__init__(labels(assets, n, "asset"))
        self._p = p
        self._mu = mu
        self._sigma = sigma
        self._factors = [psd_factor(s, f"GaussianMixture: covariance {i}") for i, s in enumerate(sigma)]
        self._mean = p @ mu
        spread = np.sqrt(p)[:, None] * (mu - self._mean)
        self._covariance = np.einsum("k,kij->ij", p, sigma) + spread.T @ spread
        self._g = psd_factor(self._covariance)

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The component probabilities (a copy)."""
        return self._p.copy()

    @property
    def means(self) -> NDArray[np.float64]:
        """The ``K x n`` component means (a copy), columns in :attr:`assets` order."""
        return self._mu.copy()

    @property
    def covariances(self) -> NDArray[np.float64]:
        """The ``K x n x n`` component covariances (a copy)."""
        return self._sigma.copy()

    def expected_returns(self) -> dict[Hashable, float]:
        """The mixture's mean return of each asset, ``sum_k p_k mu_k``."""
        return labelled(self._mean, self._assets)

    def covariance(self) -> NDArray[np.float64]:
        """The mixture covariance ``sum_k p_k S_k + sum_k p_k (mu_k - m)(mu_k - m)'``."""
        return self._covariance.copy()

    def _cgf(self, w: NDArray[np.float64], s: float) -> float:
        """``log E[exp(-s R)]`` for the portfolio return ``R = r' w`` (Cookbook, eq. 8.28)."""
        exponents = np.log(self._p) - s * (self._mu @ w) + 0.5 * s * s * np.einsum("i,kij,j->k", w, self._sigma, w)
        top = float(exponents.max())
        return top + float(np.log(np.exp(exponents - top).sum()))

    def certainty_equivalent(self, weights: Vector, risk_aversion: float = 1.0) -> float:
        """The sure return worth as much as the portfolio under exponential utility.

        With utility ``1 - exp(-d x)`` and ``d = risk_aversion``, the certainty
        equivalent is ``-log E[exp(-d R)] / d``: for a single Gaussian it is
        ``mu' w - d w' S w / 2``. ``objective.MaximizeExpectedUtility`` maximises it.
        """
        d = _risk_aversion("certainty_equivalent", risk_aversion)
        return -self._cgf(self._weights(weights), d) / d

    def evar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic value at risk of the loss ``-r' w``: ``inf_{s > 0} (K(s) - log(1 - confidence)) / s``.

        ``K(s) = log E[exp(-s r' w)]`` is the cumulant generating function of the loss
        (Cookbook, eq. 8.30). EVaR bounds CVaR from above; for a single Gaussian it is
        ``-mu' w + sqrt(2 log(1 / (1 - confidence))) * sigma``. The one-dimensional
        minimisation is convex in ``t = 1/s`` and is solved by golden-section search.
        """
        level = _confidence("evar", confidence)
        w = self._weights(weights)
        c = -float(np.log1p(-level))

        def objective(log_t: float) -> float:
            """``t K(1/t) + t c`` at ``t = exp(log_t)``: convex in ``t``, so unimodal in ``log_t``."""
            t = float(np.exp(log_t))
            return t * self._cgf(w, 1.0 / t) + t * c

        low, high = -40.0, 40.0
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        fa, fb = objective(a), objective(b)
        for _ in range(200):
            if fa <= fb:
                high, b, fb = b, a, fa
                a = high - ratio * (high - low)
                fa = objective(a)
            else:
                low, a, fa = a, b, fb
                b = low + ratio * (high - low)
                fb = objective(b)
        return min(fa, fb)

    def max_evar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EVaR (see :meth:`evar`) is at most ``limit`` (Cookbook, eq. 8.34)."""
        return _MaxEVaR(self, limit, confidence)

    def _utility(self, problem: Problem, risk_aversion: float) -> mf.Variable:
        """Upper bound on ``log E[exp(-d R)]``, built once per risk aversion."""
        return problem.mixture_cgf(self._mu, self._factors, self._p, risk_aversion)

    def _evar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the EVaR at ``confidence``, built once per level."""
        return problem.mixture_evar(self._mu, self._factors, self._p, confidence)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``G G'`` the mixture covariance."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``G' (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), mf.Expr.sub(problem.weights, benchmark))


def _risk_aversion(name: str, risk_aversion: float) -> float:
    """Require a positive, finite risk aversion."""
    if not (0 < risk_aversion < float("inf")):
        msg = f"{name}: risk_aversion must be positive and finite, got {risk_aversion!r}"
        raise ValueError(msg)
    return float(risk_aversion)
