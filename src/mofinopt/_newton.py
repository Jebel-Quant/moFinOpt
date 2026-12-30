# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Newton steps that bring a risk-budgeting solution to machine precision."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def polish_weights(
    covariance: NDArray[np.float64], budgets: NDArray[np.float64], w: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Newton steps on ``w' C w / 2 - b' log w`` from the solver's ``w``.

    A relative gap of ``1e-8`` in the objective pins the minimiser down only to about
    ``1e-4``, the square root, which shows in the risk contributions. The objective is
    strongly convex and the start is close, so a few full Newton steps reach the exact
    condition ``w_i (C w)_i = b_i``. A step that would leave ``w > 0`` is not taken.
    """
    for _ in range(5):
        gradient = covariance @ w - budgets / w
        hessian = covariance + np.diag(budgets / w**2)
        step = np.linalg.solve(hessian, gradient)
        if np.any(step >= w):
            break
        w = w - step
    return w
