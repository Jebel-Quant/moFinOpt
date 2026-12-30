# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``ScenarioRiskModel``: risk measured on return scenarios (CVaR, EVaR, MAD, drawdown, ...; ch. 7.4.3, 8).

The class is put together from one base class per kind of measure (#307), each in its own module.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._constraint import Constraint
from mofinopt._problem import Vector
from mofinopt.risk._scenario_checks import check_confidence, set_weights
from mofinopt.risk._scenario_deviation import DeviationMeasures
from mofinopt.risk._scenario_drawdown import DrawdownMeasures
from mofinopt.risk._scenario_limits import MaxAverageCVaR
from mofinopt.risk._scenario_tail import TailMeasures


class ScenarioRiskModel(TailMeasures, DeviationMeasures, DrawdownMeasures):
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
    Against a Wasserstein ball of distributions around the scenarios (Mohajerin Esfahani
    and Kuhn 2018), the worst-case CVaR is :meth:`robust_cvar`, with
    :meth:`max_robust_cvar` and ``objective.MinimizeRobustCVaR``.
    The entropic value at risk (section 8.2.3), an upper bound on the CVaR, works the same
    way: :meth:`evar`, :meth:`max_evar` and ``objective.MinimizeEVaR``; so does the
    entropic risk at a fixed risk aversion, :meth:`entropic_risk`,
    :meth:`max_entropic_risk` and ``objective.MinimizeEntropicRisk``.
    :meth:`growth` evaluates the expected log growth that ``objective.MaximizeGrowth``
    (Kelly's criterion) maximises.
    Against a benchmark, the linear tracking-error measures of section 7.4.3 are
    :meth:`absolute_tracking_error` and :meth:`downside_tracking_error`, each with a
    ``max_*`` limit and an ``objective.Minimize*`` objective.
    Read as a time-ordered path, the scenarios also give the maximum drawdown
    (MOSEK Modeling Cookbook, section 2.2.7): :meth:`drawdown`, :meth:`max_drawdown`
    and ``objective.MinimizeMaxDrawdown``. The rest of the drawdown family builds on the
    same running maxima: :meth:`average_drawdown`, :meth:`cdar` (conditional drawdown at
    risk), :meth:`ulcer_index` and :meth:`edar` (entropic drawdown at risk), each with a
    ``max_*`` limit and an ``objective.Minimize*`` objective.
    Three more measures complete the set: :meth:`worst_realization` (the minimax loss),
    :meth:`lower_partial_moment` (the expected shortfall below a target, section 8.1.2)
    and :meth:`gini` (the Gini mean difference), again each with a ``max_*`` limit and
    an ``objective.Minimize*`` objective.

    Args:
        scenarios: The ``T x n`` scenario returns, one row per scenario and one column
            per asset; finite.
        probabilities: ``T`` non-negative scenario probabilities adding up to one;
            ``1/T`` each if omitted.
        assets: Labels for the columns, e.g. tickers; ``0 .. n-1`` if omitted.

    >>> from mofinopt import risk
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.cvar([0.5, 0.5], confidence=0.75), 4)
    0.015

    """

    @staticmethod
    def average_cvar(
        models: Sequence[ScenarioRiskModel],
        weights: Vector,
        confidence: float = 0.95,
        coefficients: ArrayLike | None = None,
    ) -> float:
        """Weighted sum ``sum_k c_k CVaR_k(w)`` of the CVaRs (see :meth:`cvar`) on several scenario sets.

        ``coefficients`` ``c_k`` are non-negative, ``1 / K`` each if omitted (the plain
        average); they need not add up to one. Basel III's stressed market-risk term
        ``(l / 60) sum_s CVaR_s`` takes ``l / 60`` each.

        >>> from mofinopt import risk
        >>> calm = risk.ScenarioRiskModel([[0.01, 0.02], [0.00, -0.01]])
        >>> stressed = risk.ScenarioRiskModel([[-0.05, 0.01], [0.02, -0.04]])
        >>> round(risk.ScenarioRiskModel.average_cvar([calm, stressed], [0.5, 0.5], confidence=0.5), 4)
        0.0125
        """
        level = check_confidence("average_cvar", confidence)
        sets, c = _scenario_sets("average_cvar", models, coefficients)
        return float(sum(ck * model.cvar(weights, level) for model, ck in zip(sets, c, strict=True)))

    @staticmethod
    def max_average_cvar(
        models: Sequence[ScenarioRiskModel],
        limit: float,
        confidence: float = 0.95,
        coefficients: ArrayLike | None = None,
    ) -> Constraint:
        """Constraint: :meth:`average_cvar` over ``models`` is at most ``limit``.

        One Rockafellar-Uryasev LP per scenario set, summed into a single limit row. Like
        :meth:`max_cvar`, it works with any optimised risk model whose assets match the
        sets' (Wen et al. 2013, *Asset Allocation under the Basel Accord Risk Measures*).

        >>> from mofinopt import risk
        >>> calm = risk.ScenarioRiskModel([[0.02, 0.01], [-0.01, 0.00]])
        >>> stressed = risk.ScenarioRiskModel([[-0.05, -0.01], [0.01, -0.03]])
        >>> risk.ScenarioRiskModel.max_average_cvar([calm, stressed], 0.03, confidence=0.9)
        ScenarioRiskModel.max_average_cvar(<2 models>, 0.03, confidence=0.9)
        >>> risk.ScenarioRiskModel.max_average_cvar([calm, stressed], 0.03, coefficients=[1.0, -1.0])
        Traceback (most recent call last):
            ...
        ValueError: max_average_cvar: coefficients must be finite, non-negative and not all zero
        """
        sets, c = _scenario_sets("max_average_cvar", models, coefficients)
        return MaxAverageCVaR(sets, limit, confidence, c)


def _scenario_sets(
    name: str, models: Sequence[ScenarioRiskModel], coefficients: ArrayLike | None
) -> tuple[tuple[ScenarioRiskModel, ...], NDArray[np.float64]]:
    """Check the scenario sets and their coefficients (``1 / K`` each by default); the sets share assets."""
    sets = tuple(models)
    if not sets or not all(isinstance(model, ScenarioRiskModel) for model in sets):
        msg = f"{name}: models must be a non-empty sequence of ScenarioRiskModel"
        raise TypeError(msg)
    first = sets[0].assets
    if any(len(model.assets) != len(first) or set(model.assets) != set(first) for model in sets[1:]):
        msg = f"{name}: every scenario model must have the same assets"
        raise ValueError(msg)
    return sets, set_weights(name, len(sets), coefficients)
