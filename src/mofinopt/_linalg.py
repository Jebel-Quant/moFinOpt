# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Linear-algebra helpers shared by the optimisation models."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def psd_factor(matrix: NDArray[np.float64], name: str = "covariance") -> NDArray[np.float64]:
    """Return ``G`` with ``G @ G.T == matrix`` for a symmetric PSD matrix.

    An eigendecomposition is used rather than a Cholesky factorisation so that
    singular (positive semi-definite) matrices are accepted too.

    Raises:
        ValueError: If ``matrix`` is not symmetric positive semi-definite.

    """
    if not np.allclose(matrix, matrix.T):
        msg = f"{name} must be symmetric"
        raise ValueError(msg)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)  # ascending order
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
    if smallest < -1e-10 * max(1.0, abs(smallest), abs(largest)):
        msg = f"{name} must be positive semi-definite"
        raise ValueError(msg)
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
