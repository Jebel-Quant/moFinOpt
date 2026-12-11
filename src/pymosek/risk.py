"""Risk models, used as ``risk.SampleCovariance(cov)`` or ``risk.FactorRiskModel(B, F, d)``.

A risk model knows how risky a portfolio is. It also owns the risk-related limits,
which it hands out as constraints for :func:`pymosek.optimize`:

- ``model.max_volatility(0.10)``: expected standard deviation at most 10%;
- ``factor_model.exposure_bounds({"market": (0, 0)})``: factor exposure limits;
- ``scenario_model.max_cvar(0.05)``: conditional value at risk at most 5%.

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

    @abstractmethod
    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """Affine expression in ``problem.weights`` whose norm is the volatility."""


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
            y = problem.model.variable("factor_exposure", len(self._factors), mf.Domain.unbounded())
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
    ``objective.MinimizeSemiDeviation`` and ``objective.MeanSemiDeviation``.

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

    def _cvar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the CVaR at ``confidence`` (Rockafellar-Uryasev), built once per level."""
        return problem.cvar(self._scenarios, self._probabilities, confidence)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) w``, whose norm is the scenario volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), problem.weights)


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
