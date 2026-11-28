"""Labelled test data shared by the high-level API tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymosek import risk


def tickers(n: int) -> list[str]:
    """Ticker-like labels ``A00, A01, ...``."""
    return [f"A{i:02d}" for i in range(n)]


def factor_data(seed: int = 0, n: int = 12, k: int = 3) -> dict[str, pd.DataFrame | pd.Series]:
    """Random, well-conditioned factor model inputs and expected returns, labelled."""
    rng = np.random.default_rng(seed)
    names = tickers(n)
    factors = ["market", "value", "momentum", "size", "quality"][:k]
    a = rng.normal(size=(k, k))
    return {
        "exposures": pd.DataFrame(rng.normal(size=(n, k)), index=names, columns=factors),
        "factor_covariance": pd.DataFrame((a @ a.T + np.eye(k)) * 1e-3, index=factors, columns=factors),
        "specific_variance": pd.Series(rng.uniform(0.005, 0.02, n), index=names),
        "mean": pd.Series(rng.normal(0.0, 0.01, n), index=names),
    }


def factor_model(seed: int = 0, n: int = 12, k: int = 3) -> tuple[risk.FactorRiskModel, pd.Series]:
    """A labelled factor risk model and matching expected returns."""
    data = factor_data(seed, n, k)
    model = risk.FactorRiskModel(data["exposures"], data["factor_covariance"], data["specific_variance"])
    return model, data["mean"]


def sample_model(seed: int = 0, n: int = 8) -> tuple[risk.SampleCovariance, pd.Series]:
    """A labelled sample-covariance risk model and matching expected returns."""
    model, mean = factor_model(seed, n, 2)
    return risk.SampleCovariance(model.covariance()), mean
