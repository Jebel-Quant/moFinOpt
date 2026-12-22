# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Chi-square quantiles without scipy, for the estimated uncertainty sets (``uncertainty.*.estimate``).

The chi-square distribution with ``k`` degrees of freedom has the CDF ``P(k/2, x/2)``,
``P`` the regularised lower incomplete gamma function. ``P`` is evaluated by its power
series below ``a + 1`` and by the continued fraction of the upper function ``Q = 1 - P``
above it (Numerical Recipes, section 6.2, with Lentz's method), both to machine
precision; the quantile inverts it by bisection.
"""

from __future__ import annotations

import math

_EPSILON = 1e-16
_TINY = 1e-300
_MAX_TERMS = 10_000


def _lower_series(a: float, x: float) -> float:
    """``P(a, x)`` from its series ``x^a e^-x / Gamma(a + 1) * sum_n x^n / ((a + 1) ... (a + n))``."""
    term = total = 1.0 / a
    denominator = a
    for _ in range(_MAX_TERMS):
        denominator += 1.0
        term *= x / denominator
        total += term
        if abs(term) < abs(total) * _EPSILON:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _upper_fraction(a: float, x: float) -> float:
    """``Q(a, x) = 1 - P(a, x)`` from its continued fraction (modified Lentz)."""
    b = x + 1.0 - a
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, _MAX_TERMS):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = _TINY if abs(d) < _TINY else d
        c = b + an / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPSILON:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def regularized_gamma(a: float, x: float) -> float:
    """The regularised lower incomplete gamma function ``P(a, x)``, for ``a > 0`` and ``x >= 0``."""
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        return _lower_series(a, x)
    return 1.0 - _upper_fraction(a, x)


def chi2_cdf(x: float, degrees: int) -> float:
    """``Pr(X <= x)`` for ``X`` chi-square with ``degrees`` degrees of freedom."""
    return regularized_gamma(degrees / 2.0, x / 2.0)


def chi2_quantile(probability: float, degrees: int) -> float:
    """The ``x`` with ``chi2_cdf(x, degrees) = probability``, for ``0 < probability < 1``.

    The CDF is increasing, so bisection on a bracket doubled until it holds the
    quantile converges to the last representable digit.

    >>> round(chi2_quantile(0.95, 1), 4)
    3.8415
    >>> round(chi2_quantile(0.95, 4), 4)
    9.4877
    """
    if not 0.0 < probability < 1.0:
        msg = f"probability must be between 0 and 1, got {probability!r}"
        raise ValueError(msg)
    lo, hi = 0.0, max(1.0, float(degrees))
    while chi2_cdf(hi, degrees) < probability:
        lo, hi = hi, 2.0 * hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if chi2_cdf(mid, degrees) < probability:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
