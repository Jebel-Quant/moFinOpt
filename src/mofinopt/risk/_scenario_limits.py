# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The limits a ``ScenarioRiskModel`` hands out: ``max_cvar``, ``max_drawdown`` and the rest.

They call back into the model that made them, so this module names ``ScenarioRiskModel``
and its base classes in annotations only.

Most set ``model`` and ``limit`` themselves instead of calling ``MaxVolatility.__init__``,
which requires a positive limit: theirs may be negative (a CVaR, a worst loss) or must
also be finite, with a message of their own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._constraint import Constraint
from mofinopt.risk._base import MaxTrackingError, MaxVolatility
from mofinopt.risk._scenario_checks import (
    check_alpha,
    check_confidence,
    check_norm,
    check_radius,
    check_risk_aversion,
    check_target,
    check_threshold,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mofinopt._problem import Problem
    from mofinopt.risk._mixture import GaussianMixture
    from mofinopt.risk._scenario import ScenarioRiskModel
    from mofinopt.risk._scenario_deviation import DeviationMeasures
    from mofinopt.risk._scenario_drawdown import DrawdownMeasures
    from mofinopt.risk._scenario_tail import TailMeasures


class MaxAbsoluteTrackingError(MaxTrackingError):
    """``mean absolute active return <= limit``, bound to the scenario model that created it."""

    _name = "max_absolute_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._absolute_tracking_error(problem, self.benchmark)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxDownsideTrackingError(MaxTrackingError):
    """``expected shortfall below the benchmark <= limit``, bound to the scenario model that created it."""

    _name = "max_downside_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._downside_tracking_error(problem, self.benchmark)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxDrawdown(MaxVolatility):
    """``maximum drawdown <= limit``, bound to the scenario model that created it."""

    _name = "max_drawdown"

    def _apply(self, problem: Problem) -> None:
        """Cap the drawdown bound; refuse a limit made by a different model."""
        self._check_model(problem)
        drawdown = cast("DrawdownMeasures", self.model)._drawdown(problem)
        problem.limit(drawdown, mf.Domain.lessThan(float(self.limit)), "upper")


class MaxMAD(MaxVolatility):
    """``MAD <= limit``, bound to the scenario model that created it."""

    _name = "max_mad"

    def _apply(self, problem: Problem) -> None:
        """Cap the MAD bound; refuse a limit made by a different model."""
        self._check_model(problem)
        mad = cast("DeviationMeasures", self.model)._mad(problem)
        problem.limit(mad, mf.Domain.lessThan(float(self.limit)), "upper")


class MaxAlphaShortfall(MaxVolatility):
    """``alpha-shortfall <= limit`` at a level ``alpha``, bound to the scenario model that created it."""

    _name = "max_alpha_shortfall"

    def __init__(self, model: DeviationMeasures, limit: float, alpha: float) -> None:
        """Require a positive limit and ``alpha`` in (0, 1)."""
        super().__init__(model, limit)
        self.alpha = check_alpha("max_alpha_shortfall", alpha)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_alpha_shortfall({self.limit!r}, alpha={self.alpha!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the alpha-shortfall bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._alpha_shortfall(problem, self.alpha)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxHuber(MaxVolatility):
    """``Huber risk <= limit`` at a threshold, bound to the scenario model that created it."""

    _name = "max_huber"

    def __init__(self, model: DeviationMeasures, limit: float, threshold: float) -> None:
        """Require a positive limit and a positive, finite threshold."""
        super().__init__(model, limit)
        self.threshold = check_threshold("max_huber", threshold)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_huber({self.limit!r}, threshold={self.threshold!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the Huber bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._huber(problem, self.threshold)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxAverageDrawdown(MaxVolatility):
    """``mean drawdown <= limit``, bound to the scenario model that created it."""

    _name = "max_average_drawdown"

    def _apply(self, problem: Problem) -> None:
        """Cap the mean-drawdown bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DrawdownMeasures", self.model)._average_drawdown(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxUlcerIndex(MaxVolatility):
    """``ulcer index <= limit``, bound to the scenario model that created it."""

    _name = "max_ulcer_index"

    def _apply(self, problem: Problem) -> None:
        """Cap the ulcer-index bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DrawdownMeasures", self.model)._ulcer_index(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxDrawdownAtRisk(MaxVolatility):
    """``CDaR <= limit`` or ``EDaR <= limit`` at a confidence level, bound to the scenario model."""

    def __init__(self, model: DrawdownMeasures, limit: float, confidence: float) -> None:
        """Require a positive limit (drawdowns are never negative) and a confidence level in (0, 1)."""
        super().__init__(model, limit)
        self.confidence = check_confidence(self._name, confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.{self._name}({self.limit!r}, confidence={self.confidence!r})"

    #: The model's builder for the bound this limit caps.
    _builder = "_cdar"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = getattr(self.model, self._builder)(problem, self.confidence)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxCDaR(_MaxDrawdownAtRisk):
    """``CDaR <= limit`` at a confidence level."""

    _name = "max_cdar"
    _builder = "_cdar"


class MaxEDaR(_MaxDrawdownAtRisk):
    """``EDaR <= limit`` at a confidence level."""

    _name = "max_edar"
    _builder = "_edar"


class MaxWorstRealization(MaxVolatility):
    """``worst loss <= limit``, bound to the scenario model that created it."""

    _name = "max_worst_realization"

    def __init__(self, model: TailMeasures, limit: float) -> None:
        """Require a finite limit; it may be negative (every scenario must then gain)."""
        if not np.isfinite(limit):
            msg = "max_worst_realization: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)

    def _apply(self, problem: Problem) -> None:
        """Cap the worst-loss bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("TailMeasures", self.model)._worst_realization(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxLowerPartialMoment(MaxVolatility):
    """``expected shortfall below a target <= limit``, bound to the scenario model that created it."""

    _name = "max_lower_partial_moment"

    def __init__(self, model: DeviationMeasures, limit: float, target: float | None) -> None:
        """Require a positive, finite limit and a finite target (or ``None``)."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_lower_partial_moment: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.target = check_target("max_lower_partial_moment", target)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_lower_partial_moment({self.limit!r}, target={self.target!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the expected shortfall; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._lower_partial_moment(problem, self.target)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxGini(MaxVolatility):
    """``Gini mean difference <= limit``, bound to the scenario model that created it."""

    _name = "max_gini"

    def __init__(self, model: DeviationMeasures, limit: float) -> None:
        """Require a positive, finite limit."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_gini: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)

    def _apply(self, problem: Problem) -> None:
        """Cap the Gini bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._gini(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxEVaR(MaxVolatility):
    """``EVaR <= limit`` at a confidence level, bound to the scenario or mixture model that created it."""

    _name = "max_evar"

    def __init__(self, model: TailMeasures | GaussianMixture, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1); a negative limit is allowed."""
        if not np.isfinite(limit):
            msg = "max_evar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = check_confidence("max_evar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.max_evar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the EVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        evar = cast("TailMeasures | GaussianMixture", self.model)._evar(problem, self.confidence)
        problem.limit(evar, mf.Domain.lessThan(self.limit), "upper")


class MaxEntropicRisk(MaxVolatility):
    """``entropic risk <= limit`` at a risk aversion, bound to the scenario model that created it."""

    _name = "max_entropic_risk"

    def __init__(self, model: TailMeasures, limit: float, risk_aversion: float) -> None:
        """Require a finite limit (of any sign) and a positive, finite risk aversion."""
        if not np.isfinite(limit):
            msg = "max_entropic_risk: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.risk_aversion = check_risk_aversion("max_entropic_risk", risk_aversion)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_entropic_risk({self.limit!r}, risk_aversion={self.risk_aversion!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the entropic-risk bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("TailMeasures", self.model)._entropic_risk(problem, self.risk_aversion)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxCVaR(MaxVolatility):
    """``CVaR <= limit`` at a confidence level, bound to the scenario model that created it."""

    _name = "max_cvar"

    def __init__(self, model: TailMeasures, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1).

        A CVaR can be negative (a portfolio that gains even in its worst outcomes),
        so the limit need not be positive.
        """
        if not np.isfinite(limit):
            msg = "max_cvar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = check_confidence("max_cvar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_cvar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the CVaR bound on the model's own scenarios, whichever model is optimised (assets must match)."""
        cvar = cast("TailMeasures", self.model)._cvar(problem, self.confidence)
        problem.limit(cvar, mf.Domain.lessThan(self.limit), "upper")


class MaxAverageCVaR(Constraint):
    """``sum_k c_k CVaR_k <= limit`` over several scenario sets, for any optimised model with their assets."""

    def __init__(
        self,
        models: tuple[ScenarioRiskModel, ...],
        limit: float,
        confidence: float,
        coefficients: NDArray[np.float64],
    ) -> None:
        """Require a finite limit and a confidence level; ``_scenario_sets`` has checked the rest."""
        self.models, self.coefficients = models, coefficients
        if not np.isfinite(limit):
            msg = "max_average_cvar: limit must be finite"
            raise ValueError(msg)
        self.limit = float(limit)
        self.confidence = check_confidence("max_average_cvar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it, the models shortened to their count."""
        return (
            f"ScenarioRiskModel.max_average_cvar(<{len(self.models)} models>, {self.limit!r}, "
            f"confidence={self.confidence!r})"
        )

    def _apply(self, problem: Problem) -> None:
        """Cap the weighted sum of the sets' CVaR bounds in one row; each set has its own variables."""
        terms = [
            mf.Expr.mul(float(c), model._cvar(problem, self.confidence, "max_average_cvar"))
            for model, c in zip(self.models, self.coefficients, strict=True)
        ]
        problem.limit(mf.Expr.add(terms), mf.Domain.lessThan(self.limit), "upper")


class MaxSemiDeviation(MaxVolatility):
    """``downside deviation <= limit`` below a target, bound to the scenario model that created it."""

    _name = "max_semi_deviation"

    def __init__(self, model: DeviationMeasures, limit: float, target: float | None) -> None:
        """Require a positive, finite limit and a finite target (or ``None``)."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_semi_deviation: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.target = check_target("max_semi_deviation", target)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_semi_deviation({self.limit!r}, target={self.target!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the downside deviation; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("DeviationMeasures", self.model)._semi_deviation(problem, self.target)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class MaxRobustCVaR(MaxVolatility):
    """``worst-case CVaR <= limit`` over a Wasserstein ball, bound to the scenario model that created it."""

    _name = "max_robust_cvar"

    def __init__(self, model: TailMeasures, limit: float, confidence: float, radius: float, norm: str) -> None:
        """Require a finite limit (of any sign), a confidence level in (0, 1), a radius and a known norm."""
        if not np.isfinite(limit):
            msg = "max_robust_cvar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = check_confidence("max_robust_cvar", confidence)
        self.radius = check_radius("max_robust_cvar", radius)
        self.norm = check_norm("max_robust_cvar", norm)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return (
            f"ScenarioRiskModel.max_robust_cvar({self.limit!r}, confidence={self.confidence!r}, "
            f"radius={self.radius!r}, norm={self.norm!r})"
        )

    def _apply(self, problem: Problem) -> None:
        """Cap the worst-case CVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("TailMeasures", self.model)
        bound = model._robust_cvar(problem, self.confidence, self.radius, self.norm)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")
