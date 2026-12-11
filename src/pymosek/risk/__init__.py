"""Risk models, used as ``risk.SampleCovariance(cov)`` or ``risk.FactorRiskModel(B, F, d)``.

A risk model knows how risky a portfolio is. It also owns the risk-related limits,
which it hands out as constraints for :func:`pymosek.optimize`:

- ``model.max_volatility(0.10)``: expected standard deviation at most 10%;
- ``model.max_tracking_error(benchmark, 0.02)``: volatility of ``w - benchmark`` at most 2%;
- ``factor_model.exposure_bounds({"market": (0, 0)})``: factor exposure limits;
- ``scenario_model.max_cvar(0.05)``: conditional value at risk at most 5%;
- ``mixture_model.max_evar(0.08)``: entropic value at risk at most 8%.

Matrices are plain arrays; name their rows with ``assets=`` (and ``factors=``), or
leave them out to get ``0 .. n-1``. Per-asset vectors are a mapping from asset to
value, or an array in asset order.

>>> import numpy as np
>>> from pymosek import risk
>>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
>>> round(model.volatility([0.5, 0.5]), 4)
0.1803
"""

from __future__ import annotations

from pymosek.risk._base import RiskModel
from pymosek.risk._factor import FactorRiskModel
from pymosek.risk._mixture import GaussianMixture
from pymosek.risk._robust import RobustFactorRiskModel
from pymosek.risk._sample import SampleCovariance
from pymosek.risk._scenario import ScenarioRiskModel

__all__ = [
    "FactorRiskModel",
    "GaussianMixture",
    "RiskModel",
    "RobustFactorRiskModel",
    "SampleCovariance",
    "ScenarioRiskModel",
]
