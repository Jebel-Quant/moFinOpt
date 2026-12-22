# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Data shared by the introduction's examples.

The expected returns and covariance are the MOSEK Portfolio Optimization Cookbook's
section 2.4 example: eight US stocks, one-year linear returns. The single-factor
loadings are its section 5.5.1 regression on the S&P 500. The sectors, scenarios,
prices and histories are synthetic and seeded, so every example is reproducible.
"""

import numpy as np

ASSETS = [f"S{i}" for i in range(1, 9)]
MU = dict(
    zip(
        ASSETS,
        [0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838],
        strict=True,
    )
)
SIGMA = np.array(
    [
        [0.0946, 0.0374, 0.0349, 0.0348, 0.0542, 0.0368, 0.0321, 0.0327],
        [0.0374, 0.0775, 0.0387, 0.0367, 0.0382, 0.0363, 0.0356, 0.0342],
        [0.0349, 0.0387, 0.0624, 0.0336, 0.0395, 0.0369, 0.0338, 0.0243],
        [0.0348, 0.0367, 0.0336, 0.0682, 0.0402, 0.0335, 0.0436, 0.0371],
        [0.0542, 0.0382, 0.0395, 0.0402, 0.1724, 0.0789, 0.0700, 0.0501],
        [0.0368, 0.0363, 0.0369, 0.0335, 0.0789, 0.0909, 0.0536, 0.0449],
        [0.0321, 0.0356, 0.0338, 0.0436, 0.0700, 0.0536, 0.0965, 0.0442],
        [0.0327, 0.0342, 0.0243, 0.0371, 0.0501, 0.0449, 0.0442, 0.0816],
    ]
)
# Section 5.5.1: market loading times market volatility, and specific volatilities.
MARKET = np.array([0.174, 0.189, 0.171, 0.180, 0.274, 0.225, 0.221, 0.191])
SPECIFIC = np.array([0.253, 0.205, 0.181, 0.190, 0.314, 0.201, 0.218, 0.213])
# A made-up sector for each stock, for group limits.
SECTORS = dict(zip(ASSETS, ["tech"] * 3 + ["energy"] * 2 + ["health"] * 3, strict=True))
EQUAL = dict.fromkeys(ASSETS, 1 / 8)  # current holdings, and the benchmark


def mu_vector() -> np.ndarray:
    """The expected returns as an array, in asset order."""
    return np.array([MU[asset] for asset in ASSETS])


def scenarios(count: int = 1000, seed: int = 1) -> np.ndarray:
    """``count x 8`` one-year returns: Student t (4 dof), section 2.4 moments."""
    rng = np.random.default_rng(seed)
    normal = rng.multivariate_normal(np.zeros(8), SIGMA, size=count)
    scale = np.sqrt(rng.chisquare(4, size=(count, 1)) / 2)  # the variance of t(4) is 2
    return mu_vector() + normal / scale


def weekly_path(weeks: int = 260, seed: int = 3) -> np.ndarray:
    """``weeks x 8`` weekly returns in time order, section 2.4 moments scaled."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu_vector() / 52, SIGMA / 52, size=weeks)


def history(periods: int = 60, seed: int = 4) -> np.ndarray:
    """``periods x 8`` monthly returns drawn from the section 2.4 moments."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu_vector() / 12, SIGMA / 12, size=periods)


def vector(weights: dict) -> np.ndarray:
    """A result's weights as an array, in asset order."""
    return np.array([weights[asset] for asset in ASSETS])
