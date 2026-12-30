# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Entropy pooling (Meucci 2008): scenario probabilities that satisfy views at least relative entropy."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._problem import labels, relative_entropy
from mofinopt._solver import _run
from mofinopt.errors import OptimizationError
from mofinopt.risk import ScenarioRiskModel

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Labels

Relation = Literal["==", ">=", "<="]
_RELATIONS = ("==", ">=", "<=")
_INFEASIBLE = (
    mf.ProblemStatus.PrimalInfeasible,
    mf.ProblemStatus.PrimalInfeasibleOrUnbounded,
    mf.ProblemStatus.PrimalAndDualInfeasible,
)
#: Newton steps of the polish, and the residual it must reach to replace the solver's posterior.
_POLISH_STEPS = 50
_POLISH_TOLERANCE = 1e-12


@dataclass(frozen=True)
class View:
    """A view on the posterior: ``sum_s q_s * coefficient_s <relation> value``, its row built from the scenarios.

    Make one with :func:`mean_view`, :func:`variance_view` or :func:`probability_view`;
    a plain ``(coefficients, relation, value)`` tuple works too.

    >>> from mofinopt import estimate
    >>> view = estimate.mean_view("A", ">=", 0.01)
    >>> isinstance(view, estimate.View)
    True
    >>> view.relation, view.value
    ('>=', 0.01)
    """

    text: str
    relation: Relation
    value: float
    build: Callable[[NDArray[np.float64], Labels], NDArray[np.float64]]

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return self.text


def _relation(who: str, relation: str) -> Relation:
    """Require ``==``, ``>=`` or ``<=``."""
    if relation not in _RELATIONS:
        msg = f"{who}: relation must be one of {', '.join(map(repr, _RELATIONS))}, got {relation!r}"
        raise ValueError(msg)
    return relation


def _finite(who: str, value: float) -> float:
    """Require a finite number."""
    if not np.isfinite(value):
        msg = f"{who}: value must be finite, got {value!r}"
        raise ValueError(msg)
    return float(value)


def _column(scenarios: NDArray[np.float64], assets: Labels, asset: Hashable, who: str) -> NDArray[np.float64]:
    """The scenario returns of ``asset``."""
    if asset not in assets:
        msg = f"{who}: unknown asset {asset!r}; the assets are {list(assets)}"
        raise ValueError(msg)
    return scenarios[:, assets.index(asset)]


def mean_view(asset: Hashable, relation: str, value: float) -> View:
    """View: the posterior mean return of ``asset`` is ``==``, ``>=`` or ``<=`` ``value``.

    >>> from mofinopt import estimate
    >>> estimate.mean_view("A", ">=", 0.01)
    mean_view('A', '>=', 0.01)
    """
    rel = _relation("mean_view", relation)
    level = _finite("mean_view", value)
    return View(
        f"mean_view({asset!r}, {rel!r}, {level!r})",
        rel,
        level,
        lambda scenarios, assets: _column(scenarios, assets, asset, "mean_view"),
    )


def variance_view(asset: Hashable, value: float, mean: float, relation: str = "==") -> View:
    """View: the posterior expectation of ``(r - mean)^2`` for ``asset`` is ``value`` (or at most / at least).

    With ``mean`` the posterior mean (fix it with a :func:`mean_view` of the same value)
    this is the posterior variance; the view stays linear in the probabilities because
    ``mean`` is a number, not the unknown posterior mean (Meucci 2008, section 2).

    >>> from mofinopt import estimate
    >>> estimate.variance_view("A", 0.04, mean=0.01)
    variance_view('A', 0.04, mean=0.01, relation='==')
    >>> estimate.variance_view("A", -0.04, mean=0.01)
    Traceback (most recent call last):
        ...
    ValueError: variance_view: value must be non-negative, got -0.04
    """
    rel = _relation("variance_view", relation)
    level = _finite("variance_view", value)
    centre = _finite("variance_view", mean)
    if level < 0:
        msg = f"variance_view: value must be non-negative, got {value!r}"
        raise ValueError(msg)
    return View(
        f"variance_view({asset!r}, {level!r}, mean={centre!r}, relation={rel!r})",
        rel,
        level,
        lambda scenarios, assets: (_column(scenarios, assets, asset, "variance_view") - centre) ** 2,
    )


def probability_view(mask: ArrayLike, relation: str, value: float) -> View:
    """View: the posterior probability of the scenarios where ``mask`` is true is ``==``, ``>=`` or ``<=`` ``value``.

    ``mask`` has one boolean per scenario, e.g. ``returns[:, 0] < -0.05`` for a crash.

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.array([0.02, -0.06, 0.01, 0.04])
    >>> estimate.probability_view(returns < -0.05, ">=", 0.1)
    probability_view(<1 of 4 scenarios>, '>=', 0.1)
    """
    rel = _relation("probability_view", relation)
    level = _finite("probability_view", value)
    flags = np.asarray(mask)
    if flags.ndim != 1 or flags.dtype != np.bool_:
        msg = "probability_view: mask must be a one-dimensional boolean array, one entry per scenario"
        raise ValueError(msg)
    events = int(flags.sum())

    def build(scenarios: NDArray[np.float64], assets: Labels) -> NDArray[np.float64]:  # noqa: ARG001
        """The indicator of the masked scenarios (the assets are not needed)."""
        if flags.size != scenarios.shape[0]:
            msg = f"probability_view: mask has {flags.size} entries for {scenarios.shape[0]} scenarios"
            raise ValueError(msg)
        return flags.astype(np.float64)

    return View(f"probability_view(<{events} of {flags.size} scenarios>, {rel!r}, {level!r})", rel, level, build)


def _as_view(view: object, index: int) -> View:
    """A :class:`View`, or a ``(coefficients, relation, value)`` tuple turned into one."""
    if isinstance(view, View):
        return view
    if not (isinstance(view, tuple) and len(view) == 3):
        msg = f"entropy_pooling: views[{index}] must be a View or a (coefficients, relation, value) tuple"
        raise TypeError(msg)
    coefficients, relation, value = view
    row = np.asarray(coefficients, dtype=np.float64)
    rel = _relation(f"entropy_pooling: views[{index}]", relation)
    level = _finite(f"entropy_pooling: views[{index}]", value)
    return View(f"views[{index}]", rel, level, lambda scenarios, assets: row)  # noqa: ARG005


def _rows(views: Sequence[View], scenarios: NDArray[np.float64], assets: Labels) -> NDArray[np.float64]:
    """The ``k x T`` matrix of the views' coefficients, checked to be finite and one per scenario."""
    t = scenarios.shape[0]
    rows = np.empty((len(views), t))
    for i, view in enumerate(views):
        row = np.asarray(view.build(scenarios, assets), dtype=np.float64)
        if row.shape != (t,) or not np.isfinite(row).all():
            msg = f"entropy_pooling: {view!r} must give {t} finite coefficients, one per scenario"
            raise ValueError(msg)
        rows[i] = row
    return rows


class PosteriorScenarios(ScenarioRiskModel):
    """A :class:`~mofinopt.risk.ScenarioRiskModel` whose probabilities come from :func:`entropy_pooling`.

    It is a scenario model like any other; it also keeps the prior it was pooled from
    and the views' Lagrange multipliers (:attr:`view_multipliers`).

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.array([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> model = estimate.entropy_pooling(returns, views=[estimate.probability_view(returns[:, 0] < 0, "==", 0.4)])
    >>> model.prior_probabilities
    array([0.25, 0.25, 0.25, 0.25])
    >>> model.probabilities.round(3)
    array([0.2, 0.4, 0.2, 0.2])
    >>> round(model.relative_entropy, 4)
    0.0541
    """

    def __init__(
        self,
        scenarios: NDArray[np.float64],
        probabilities: NDArray[np.float64],
        assets: Labels,
        prior: NDArray[np.float64],
        multipliers: NDArray[np.float64] | None = None,
    ) -> None:
        """Store the posterior model, its prior and the views' multipliers."""
        super().__init__(scenarios, probabilities, assets)
        self._prior = prior
        self._multipliers = multipliers

    @property
    def prior_probabilities(self) -> NDArray[np.float64]:
        """The prior scenario probabilities (a copy)."""
        return self._prior.copy()

    @property
    def relative_entropy(self) -> float:
        """``sum_s q_s log(q_s / p_s)``: how far the views moved the posterior ``q`` from the prior ``p``."""
        q = self._probabilities
        used = q > 0
        return float(q[used] @ np.log(q[used] / self._prior[used]))

    @property
    def view_multipliers(self) -> NDArray[np.float64] | None:
        """The views' Lagrange multipliers ``lambda``, one per view in the order given (a copy).

        They tilt the prior into the posterior: ``q_s ∝ p_s exp(sum_k lambda_k a_{k,s})``,
        ``a_k`` the coefficients of view ``k``, i.e. ``log(q_s / p_s) = a_s' lambda + c``
        for every scenario with positive prior (a scenario with zero prior has ``q_s = 0``,
        which the identity also gives). A slack view gets ``0.0``. At the optimum a binding
        ``>=`` view has a multiplier ``>= 0``, a binding ``<=`` view one ``<= 0`` and an
        equality view either sign; the signs are computed, not clipped. With every
        asset's mean excess return viewed ``== 0`` they are the ``theta`` of the
        minimum-entropy SDF ``M_s ∝ exp(theta' R_s)`` (Ghosh, Julliard and Taylor 2016).

        When the Newton polish converges (the usual case) the identity holds to rounding.
        When it does not, or would push a slack view across its bound, the posterior is
        the solver's and the multipliers are the least-squares fit of ``log(q / p)`` on
        the binding views' coefficients, so the identity holds only to the solver's
        accuracy. ``None`` when the solver's posterior gives a scenario with positive
        prior zero probability, so there is no logarithm to fit. Without views it is
        empty.
        """
        return None if self._multipliers is None else self._multipliers.copy()


def _prior(prior_probabilities: ArrayLike | None, t: int) -> NDArray[np.float64]:
    """The prior: ``1/T`` each, or non-negative probabilities adding up to one."""
    if prior_probabilities is None:
        return np.full(t, 1.0 / t)
    p = np.asarray(prior_probabilities, dtype=np.float64)
    if p.shape != (t,) or not (np.isfinite(p).all() and (p >= 0).all() and abs(p.sum() - 1.0) <= 1e-9):
        msg = f"entropy_pooling: prior_probabilities must be {t} non-negative numbers adding up to one"
        raise ValueError(msg)
    return p


def _solve(prior: NDArray[np.float64], rows: NDArray[np.float64], views: Sequence[View]) -> NDArray[np.float64] | None:
    """The posterior on the scenarios with positive prior, or ``None`` if the views are infeasible."""
    with mf.Model("entropy_pooling") as model:
        q = model.variable("q", prior.size, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sum(q), mf.Domain.equalsTo(1.0))
        domains = {"==": mf.Domain.equalsTo, ">=": mf.Domain.greaterThan, "<=": mf.Domain.lessThan}
        for row, view in zip(rows, views, strict=True):
            model.constraint(mf.Expr.dot(row, q), domains[view.relation](view.value))
        model.objective(mf.ObjectiveSense.Minimize, relative_entropy(model, q, prior))
        _run(model)
        if model.getProblemStatus() in _INFEASIBLE:
            return None
        if model.getPrimalSolutionStatus() != mf.SolutionStatus.Optimal:
            msg = f"entropy_pooling: the solver found no optimal posterior ({model.getProblemStatus()})"
            raise OptimizationError(msg)
        return np.clip(np.asarray(q.level()), 0.0, None)


def _newton(
    a: NDArray[np.float64], b: NDArray[np.float64], prior: NDArray[np.float64], lam: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The tilted prior ``q ∝ p exp(a' lambda)`` with ``a q = b`` to :data:`_POLISH_TOLERANCE`, and ``lambda``.

    ``None`` if Newton's method does not get there in :data:`_POLISH_STEPS` steps.
    """
    for _ in range(_POLISH_STEPS + 1):
        logits = np.log(prior) + a.T @ lam
        trial = np.exp(logits - logits.max())
        trial /= trial.sum()
        residual = a @ trial - b
        if np.abs(residual).max(initial=0.0) <= _POLISH_TOLERANCE:
            return trial, lam
        mean = a @ trial
        jacobian = (a * trial) @ a.T - np.outer(mean, mean)
        lam = lam - np.linalg.lstsq(jacobian, residual, rcond=None)[0]
    return None


def _holds(q: NDArray[np.float64], rows: NDArray[np.float64], views: Sequence[View]) -> bool:
    """Whether ``q`` keeps every inequality view (to ``1e-12``); equality views are held by construction."""
    values = rows @ q
    return all(
        (view.relation != ">=" or value >= view.value - 1e-12)
        and (view.relation != "<=" or value <= view.value + 1e-12)
        for value, view in zip(values, views, strict=True)
    )


def _polish(
    q: NDArray[np.float64], prior: NDArray[np.float64], rows: NDArray[np.float64], views: Sequence[View]
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Newton steps on the dual of the binding views, so they hold to machine precision.

    The posterior has the form ``q_s ∝ p_s exp(a_s' lambda)`` over the binding views
    (Meucci 2008, eq. 13); with none binding it is the prior. Starting from a
    least-squares fit of ``log(q / p)``, Newton's method on ``A q(lambda) = b`` sharpens
    the solver's interior-point answer. If it does not converge, or moves a slack view
    across its bound, ``q`` is kept with the least-squares ``lambda``. Returns the
    posterior and one multiplier per view (``0`` for slack ones), or ``None`` for them
    when ``q`` has a zero and so no logarithm.
    """
    if (q <= 0).any():
        return q, None
    gaps = np.abs(rows @ q - np.array([view.value for view in views]))
    binding = [i for i, view in enumerate(views) if view.relation == "==" or gaps[i] <= 1e-7]
    a = rows[binding]
    b = np.array([views[i].value for i in binding])
    design = np.column_stack([a.T, np.ones(q.size)])
    lam = np.linalg.lstsq(design, np.log(q / prior), rcond=None)[0][:-1]
    multipliers = np.zeros(len(views))
    found = _newton(a, b, prior, lam)
    if found is not None and _holds(found[0], rows, views):
        multipliers[binding] = found[1]
        return found[0], multipliers
    multipliers[binding] = lam
    return q, multipliers


def _conflicting(prior: NDArray[np.float64], rows: NDArray[np.float64], views: Sequence[View]) -> list[int]:
    """A set of views that cannot hold together, from which none can be dropped (a deletion filter)."""
    keep = list(range(len(views)))
    for i in range(len(views)):
        trial = [j for j in keep if j != i]
        if _solve(prior, rows[trial], [views[j] for j in trial]) is None:
            keep = trial
    return keep


def entropy_pooling(
    scenarios: ArrayLike,
    prior_probabilities: ArrayLike | None = None,
    *,
    views: Iterable[View | tuple[ArrayLike, str, float]],
    assets: Iterable[Hashable] | None = None,
) -> PosteriorScenarios:
    """New scenario probabilities that satisfy ``views`` and stay as close as possible to the prior.

    Entropy pooling (Meucci 2008, "Fully flexible views: theory and practice", Risk
    21(10)) keeps the scenarios and moves their probabilities: the posterior ``q``
    minimises the relative entropy ``sum_s q_s log(q_s / p_s)`` to the prior ``p``
    subject to every view, each linear in ``q``. Views are made by :func:`mean_view`,
    :func:`variance_view` and :func:`probability_view`, or given as rows
    ``(coefficients, relation, value)`` meaning ``sum_s q_s * coefficients_s <relation>
    value``. The problem is solved with one exponential cone per scenario, then
    polished by Newton's method on its dual, so equality views hold to about ``1e-12``.
    A scenario with zero prior probability keeps zero.

    Args:
        scenarios: The ``T x n`` scenario returns (a ``pd.DataFrame`` lends its column
            names as ``assets``).
        prior_probabilities: ``T`` non-negative prior probabilities adding up to one;
            ``1/T`` each if omitted.
        views: The views, as above; none gives back the prior.
        assets: Labels for the columns; ``0 .. n-1`` if omitted.

    Returns:
        A :class:`PosteriorScenarios`, a ``risk.ScenarioRiskModel`` on the same
        scenarios with probabilities ``q``, which also carries
        ``.prior_probabilities``, ``.relative_entropy`` and ``.view_multipliers``
        (``q_s ∝ p_s exp(sum_k lambda_k a_{k,s})``).

    Raises:
        ValueError: If no probabilities satisfy the views together; the message names a
            smallest conflicting set of them.

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.array([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> model = estimate.entropy_pooling(returns, views=[estimate.mean_view(0, "==", 0.02)])
    >>> round(float(model.probabilities @ returns[:, 0]), 6)
    0.02

    """
    if assets is None and hasattr(scenarios, "columns"):
        assets = list(cast("Iterable[Hashable]", scenarios.columns))  # type: ignore[union-attr]
    r = np.asarray(scenarios, dtype=np.float64)
    if r.ndim != 2 or 0 in r.shape or not np.isfinite(r).all():
        msg = f"entropy_pooling: scenarios must be a finite, non-empty T x n matrix, got shape {r.shape}"
        raise ValueError(msg)
    names = labels(assets, r.shape[1], "asset")
    prior = _prior(prior_probabilities, r.shape[0])
    given = [_as_view(view, i) for i, view in enumerate(views)]
    used = prior > 0
    rows = _rows(given, r, names)[:, used]
    posterior = np.zeros_like(prior)
    multipliers: NDArray[np.float64] | None = np.zeros(0)
    if given:
        q = _solve(prior[used], rows, given)
        if q is None:
            conflict = _conflicting(prior[used], rows, given)
            msg = f"entropy_pooling: no probabilities satisfy these views together: {[given[i] for i in conflict]}"
            raise ValueError(msg)
        posterior[used], multipliers = _polish(q, prior[used], rows, given)
        posterior /= posterior.sum()
    else:
        posterior = prior
    return PosteriorScenarios(r, posterior, names, prior, multipliers)
