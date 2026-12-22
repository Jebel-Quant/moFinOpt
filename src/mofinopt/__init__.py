# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""moFinOpt: portfolio optimisation with MOSEK, without writing cones.

High-level API::

    from mofinopt import constraint, objective, optimize, risk

``estimate`` turns a ``T x n`` returns table into a risk model (sample, Ledoit-Wolf,
OAS, PCA factor model). ``frontier`` re-solves one model for many risk aversions or volatility limits.
``risk_budgeting`` finds the portfolio whose risk contributions match given budgets.
``uncertainty`` holds the sets of expected returns that robust objectives and
``constraint.MinReturn`` plan against (worst case).
``to_fusion`` writes the model ``optimize`` would solve as a standalone MOSEK Fusion script.
``multiperiod.optimize`` plans the holdings over several periods with trading costs between them.

The cone-level examples ``long_only_markowitz`` and ``cash_neutral_factor_portfolio``
remain available.
"""

import logging

from mofinopt import constraint, estimate, multiperiod, objective, risk, uncertainty
from mofinopt._export import to_fusion
from mofinopt.errors import LicenseError, OptimizationError
from mofinopt.factor import cash_neutral_factor_portfolio
from mofinopt.optimizer import PortfolioResult, frontier, optimize, risk_budgeting
from mofinopt.portfolio import long_only_markowitz

# A library never configures logging; the application adds handlers (see docs/logging.md).
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "LicenseError",
    "OptimizationError",
    "PortfolioResult",
    "cash_neutral_factor_portfolio",
    "constraint",
    "estimate",
    "frontier",
    "long_only_markowitz",
    "multiperiod",
    "objective",
    "optimize",
    "risk",
    "risk_budgeting",
    "to_fusion",
    "uncertainty",
]
