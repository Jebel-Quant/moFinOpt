"""Section 2.4.1, eq. 2.10 with moFinOpt: maximise return, variance at most 0.05."""

# start
import numpy as np
from mofinopt import constraint, objective, optimize, risk

from cookbook_data import ASSETS, MU, SIGMA

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
result = optimize(
    model,
    objective.MaximizeReturn(MU),
    [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        model.max_volatility(np.sqrt(0.05)),  # a volatility, not a variance
    ],
)
print(round(result.expected_return, 4))  # 0.2768; the cookbook prints 0.2767
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return
