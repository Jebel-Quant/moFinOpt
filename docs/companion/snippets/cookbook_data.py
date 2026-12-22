# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Data shared by the companion's snippets.

The expected returns and covariance are the Portfolio Cookbook's section 2.4 example
(eight US stocks, one-year linear returns); the single-factor loadings are its section
5.5.1 regression on SPY. Everything else (scenarios, benchmark, holdings) is synthetic
and seeded, so every snippet is reproducible.
"""

import numpy as np

N = 8
ASSETS = [f"S{i}" for i in range(1, N + 1)]
MU = np.array([0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838])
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
# Section 5.5.1: market loading times SPY volatility, and the specific volatilities.
G_MARKET = np.array([0.174, 0.189, 0.171, 0.180, 0.274, 0.225, 0.221, 0.191])
G_SPECIFIC = np.array([0.253, 0.205, 0.181, 0.190, 0.314, 0.201, 0.218, 0.213])

EQUAL = np.full(N, 1.0 / N)  # current holdings and benchmark in the examples


def scenarios(count: int = 400, seed: int = 1) -> np.ndarray:
    """``count x N`` one-year returns, normal with the section 2.4 moments."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(MU, SIGMA, size=count)


def benchmark_returns(returns: np.ndarray, seed: int = 2) -> np.ndarray:
    """An index return per scenario: the equal-weight portfolio plus some tracking noise."""
    rng = np.random.default_rng(seed)
    return returns @ EQUAL + 0.02 * rng.standard_normal(len(returns))
