# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The book's data: eight stocks, their means, volatilities and correlations."""

# start
import numpy as np
from intro_data import ASSETS, MU, SECTORS, SIGMA

vol = np.sqrt(np.diag(SIGMA))  # volatility: the square root of the variance
corr = SIGMA / np.outer(vol, vol)  # correlation: covariance scaled to [-1, 1]
for i, asset in enumerate(ASSETS):
    print(f"{asset} ({SECTORS[asset]:>6}): mean {MU[asset]:6.2%}, vol {vol[i]:6.2%}")
off_diagonal = corr[~np.eye(len(ASSETS), dtype=bool)]
print(f"correlations between {off_diagonal.min():.2f} and {off_diagonal.max():.2f}")
# end

WORDS = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]
NUMBERS = {f"dataMu{w}": (100 * MU[a], 2) for w, a in zip(WORDS, ASSETS, strict=True)}
NUMBERS |= {f"dataVol{w}": (100 * v, 2) for w, v in zip(WORDS, vol, strict=True)}
NUMBERS |= {
    "dataCorrMin": (off_diagonal.min(), 2),
    "dataCorrMax": (off_diagonal.max(), 2),
}
