# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Expected returns are hard to estimate, and the optimiser trusts every digit."""

# start
import numpy as np
from intro_data import ASSETS, MU, SIGMA, history, mu_vector, vector

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)  # assume the covariance is known
rules = [constraint.LongOnly(), constraint.FullyInvested()]
true_mu = mu_vector()


def true_value(w: np.ndarray) -> float:
    """The mean-variance objective under the true means."""
    return true_mu @ w - 2.0 * w @ SIGMA @ w


ideal = vector(optimize(model, objective.MeanVariance(MU, 4.0), rules).weights)
errors, losses = [], []
for seed in [4, 5, 6]:
    estimated = history(60, seed).mean(axis=0) * 12  # 5 years of monthly data
    w = vector(optimize(model, objective.MeanVariance(estimated, 4.0), rules).weights)
    errors.append(np.max(np.abs(estimated - true_mu)))
    losses.append(true_value(ideal) - true_value(w))
    print(
        f"seed {seed}: largest error in a mean {errors[-1]:.1%}, "
        f"objective {true_value(w):.4f} vs ideal {true_value(ideal):.4f}"
    )
# end

NUMBERS = {
    "meansIdealValue": (true_value(ideal), 3),
    "meansLossMin": (min(losses), 3),
    "meansLossMax": (max(losses), 3),
    "meansErrorMax": (100 * max(errors), 0),
    "meansStandardError": (100 * np.sqrt(SIGMA[4, 4] / 5), 1),
}
