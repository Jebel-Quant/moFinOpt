"""Eq. 2.3 with pyMosek: the mean-variance trade-off with risk aversion delta."""

# start
import numpy as np
from pymosek import constraint, objective, optimize, risk

from cookbook_data import MU, SIGMA

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=4.0),  # mu'w - (4 / 2) w' Sigma w
    [constraint.FullyInvested(), constraint.LongOnly()],
)
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return - 2.0 * result.volatility**2
