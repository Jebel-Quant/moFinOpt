# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Labelled test data shared by the high-level API tests."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np

from mofinopt import risk


def tickers(n: int) -> list[str]:
    """Ticker-like labels ``A00, A01, ...``."""
    return [f"A{i:02d}" for i in range(n)]


def values(mapping: Mapping[Hashable, float]) -> np.ndarray:
    """The values of a ``{label: float}`` dict as an array, in its order."""
    return np.array(list(mapping.values()), dtype=np.float64)


def factor_data(seed: int = 0, n: int = 12, k: int = 3) -> dict[str, Any]:
    """Random, well-conditioned factor model inputs and expected returns, labelled.

    Matrices are arrays (with ``assets`` and ``factors`` naming their rows and
    columns); per-asset vectors are ``{ticker: value}`` dicts.
    """
    rng = np.random.default_rng(seed)
    names = tickers(n)
    a = rng.normal(size=(k, k))
    return {
        "assets": names,
        "factors": ["market", "value", "momentum", "size", "quality"][:k],
        "exposures": rng.normal(size=(n, k)),
        "factor_covariance": (a @ a.T + np.eye(k)) * 1e-3,
        "specific_variance": dict(zip(names, rng.uniform(0.005, 0.02, n), strict=True)),
        "mean": dict(zip(names, rng.normal(0.0, 0.01, n), strict=True)),
    }


def build_factor_model(data: dict[str, Any]) -> risk.FactorRiskModel:
    """A factor risk model from :func:`factor_data`'s output."""
    return risk.FactorRiskModel(
        data["exposures"],
        data["factor_covariance"],
        data["specific_variance"],
        assets=data["assets"],
        factors=data["factors"],
    )


def factor_model(seed: int = 0, n: int = 12, k: int = 3) -> tuple[risk.FactorRiskModel, dict[str, float]]:
    """A labelled factor risk model and matching expected returns."""
    data = factor_data(seed, n, k)
    return build_factor_model(data), data["mean"]


def sample_model(seed: int = 0, n: int = 8) -> tuple[risk.SampleCovariance, dict[str, float]]:
    """A labelled sample-covariance risk model and matching expected returns."""
    model, mean = factor_model(seed, n, 2)
    return risk.SampleCovariance(model.covariance(), assets=model.assets), mean
