# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Rules of practice: position caps, sector limits and a turnover budget."""

# start
from intro_data import ASSETS, EQUAL, MU, SECTORS, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
goal = objective.MeanVariance(MU, risk_aversion=4.0)
basics = [constraint.LongOnly(), constraint.FullyInvested()]
practice = [
    *basics,
    constraint.PositionBounds(upper=0.25),  # no stock above 25%
    constraint.GroupLimits(SECTORS, {"energy": (0.0, 0.30), "tech": (0.20, 1.0)}),
    constraint.MaxTurnover(0.60),  # trade at most 60% of the portfolio
]
loose = optimize(model, goal, basics, initial_weights=EQUAL)
tight = optimize(model, goal, practice, initial_weights=EQUAL)
for name, r in [("basic", loose), ("practice", tight)]:
    print(
        f"{name}: return {r.expected_return:.2%}, volatility {r.volatility:.2%}, "
        f"turnover {r.turnover:.2f}, largest {max(r.weights.values()):.2%}"
    )
# end

NUMBERS = {
    "rulesLooseReturn": (100 * loose.expected_return, 1),
    "rulesLooseVol": (100 * loose.volatility, 1),
    "rulesLooseTurnover": (loose.turnover, 2),
    "rulesLooseLargest": (100 * max(loose.weights.values()), 1),
    "rulesTightReturn": (100 * tight.expected_return, 1),
    "rulesTightVol": (100 * tight.volatility, 1),
    "rulesTightTurnover": (tight.turnover, 2),
    "rulesTightLargest": (100 * max(tight.weights.values()), 1),
    "rulesTightTech": (
        100 * sum(tight.weights[a] for a in ASSETS if SECTORS[a] == "tech"),
        1,
    ),
}
