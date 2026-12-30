# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Argument checks of the scenario risk measures, and the two measures several of them share."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def check_target(name: str, target: float | None) -> float | None:
    """Require a finite target return, or ``None`` for the portfolio's mean."""
    if target is None:
        return None
    if not np.isfinite(target):
        msg = f"{name}: target must be a finite return or None (the portfolio mean), got {target!r}"
        raise ValueError(msg)
    return float(target)


def check_confidence(name: str, confidence: float) -> float:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{name}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)
    return float(confidence)


#: The norms a Wasserstein ball around the scenarios can be measured in, and their duals on the weights.
WASSERSTEIN_NORMS = {"l1": "max", "linf": "sum", "l2": "l2"}


def check_radius(name: str, radius: float) -> float:
    """Require a finite, non-negative Wasserstein radius."""
    if not 0 <= radius < float("inf"):
        msg = f"{name}: radius must be finite and non-negative, got {radius!r}"
        raise ValueError(msg)
    return float(radius)


def check_norm(name: str, norm: str) -> str:
    """Require one of the norms in :data:`WASSERSTEIN_NORMS`."""
    if norm not in WASSERSTEIN_NORMS:
        msg = f"{name}: norm must be one of {', '.join(map(repr, WASSERSTEIN_NORMS))}, got {norm!r}"
        raise ValueError(msg)
    return norm


def dual_norm(weights: NDArray[np.float64], norm: str) -> float:
    """The dual of ``norm`` applied to ``weights``: ``l1 -> max |w|``, ``linf -> sum |w|``, ``l2 -> ||w||``."""
    dual = WASSERSTEIN_NORMS[norm]
    if dual == "max":
        return float(np.max(np.abs(weights)))
    if dual == "sum":
        return float(np.sum(np.abs(weights)))
    return float(np.linalg.norm(weights))


def check_alpha(name: str, alpha: float) -> float:
    """Require an alpha-shortfall level strictly between 0 and 1."""
    if not 0 < alpha < 1:
        msg = f"{name}: alpha must be between 0 and 1, got {alpha!r}"
        raise ValueError(msg)
    return float(alpha)


def check_risk_aversion(name: str, risk_aversion: float) -> float:
    """Require a positive, finite risk aversion."""
    if not 0 < risk_aversion < float("inf"):
        msg = f"{name}: risk_aversion must be positive and finite, got {risk_aversion!r}"
        raise ValueError(msg)
    return float(risk_aversion)


def check_threshold(name: str, threshold: float) -> float:
    """Require a positive, finite Huber threshold."""
    if not 0 < threshold < float("inf"):
        msg = f"{name}: threshold must be positive and finite, got {threshold!r}"
        raise ValueError(msg)
    return float(threshold)


def set_weights(name: str, count: int, coefficients: ArrayLike | None) -> NDArray[np.float64]:
    """One finite, non-negative coefficient per scenario set, not all zero; ``1 / count`` each by default."""
    if coefficients is None:
        return np.full(count, 1.0 / count)
    c = np.asarray(coefficients, dtype=np.float64)
    if c.shape != (count,):
        msg = f"{name}: coefficients must have one entry per model ({count}), got shape {c.shape}"
        raise ValueError(msg)
    if not (np.isfinite(c).all() and (c >= 0).all() and c.sum() > 0):
        msg = f"{name}: coefficients must be finite, non-negative and not all zero"
        raise ValueError(msg)
    return c


def tail_mean(losses: NDArray[np.float64], p: NDArray[np.float64], confidence: float) -> float:
    """Mean of ``losses`` over their worst ``1 - confidence`` of probability ``p``.

    A loss straddling the cut counts in part (Rockafellar and Uryasev's definition for
    discrete distributions).
    """
    order = np.argsort(-losses, kind="stable")
    q = p[order]
    before = np.cumsum(q) - q
    tail = 1.0 - confidence
    taken = np.clip(tail - before, 0.0, q)
    return float(taken @ losses[order] / tail)


def evar(losses: NDArray[np.float64], p: NDArray[np.float64], confidence: float) -> float:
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
