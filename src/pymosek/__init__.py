"""pyMosek: portfolio optimisation with MOSEK, without writing cones.

High-level API::

    from pymosek import constraint, objective, optimize, risk

``estimate`` turns a ``T x n`` returns table into a risk model (sample, Ledoit-Wolf,
OAS, PCA factor model). ``frontier`` re-solves one model for many risk aversions or volatility limits.
``risk_budgeting`` finds the portfolio whose risk contributions match given budgets.
``uncertainty`` holds the sets of expected returns that robust objectives and
``constraint.MinReturn`` plan against (worst case).

The cone-level examples ``long_only_markowitz`` and ``cash_neutral_factor_portfolio``
remain available.
"""

from pymosek import constraint, estimate, objective, risk, uncertainty
from pymosek.errors import LicenseError, OptimizationError
from pymosek.factor import cash_neutral_factor_portfolio
from pymosek.optimizer import PortfolioResult, frontier, optimize, risk_budgeting
from pymosek.portfolio import long_only_markowitz

__all__ = [
    "LicenseError",
    "OptimizationError",
    "PortfolioResult",
    "cash_neutral_factor_portfolio",
    "constraint",
    "estimate",
    "frontier",
    "long_only_markowitz",
    "objective",
    "optimize",
    "risk",
    "risk_budgeting",
    "uncertainty",
]
