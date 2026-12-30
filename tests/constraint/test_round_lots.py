# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``constraint.RoundLots``: trades or holdings in whole lots (Modeling Cookbook 9.1.10)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from api_data import values

from mofinopt import OptimizationError, constraint, multiperiod, objective, optimize, risk

#: MOSEK stops a mixed-integer search within a relative gap of 1e-4 by default.
MIO_GAP = 1e-4
#: MOSEK accepts an integer variable within ``mioTolAbsRelaxInt`` (1e-5) of a whole
#: number, so a solved lot count can be that far off.
INTEGRALITY_NOISE = 1e-5

ASSETS = ("A", "B", "C")
#: Prices and portfolio value chosen so that one lot weighs 0.1, 0.125 and 0.2: a grid
#: small enough to enumerate.
PRICES = {"A": 50.0, "B": 62.5, "C": 100.0}
VALUE = 10_000.0
LOT_SIZES = 20
STEP = np.array([0.1, 0.125, 0.2])
MEAN = {"A": 0.06, "B": 0.08, "C": 0.11}
COVARIANCE = np.array([[0.04, 0.006, 0.01], [0.006, 0.05, 0.012], [0.01, 0.012, 0.09]])
RISK_AVERSION = 3.0
#: Current holdings that are not on the lot grid, so rounding trades differs from rounding holdings.
CURRENT = np.array([0.33, 0.27, 0.31])
BOUNDS = [constraint.LongOnly(), constraint.PositionBounds(upper=1.0), constraint.Cash(), constraint.FullyInvested()]


def model() -> risk.SampleCovariance:
    """The three-asset risk model of these tests."""
    return risk.SampleCovariance(COVARIANCE, assets=ASSETS)


def mean_variance(weights: np.ndarray) -> float:
    """``mu'w - (gamma / 2) w' Sigma w``; cash earns nothing."""
    return float(values(MEAN) @ weights - 0.5 * RISK_AVERSION * weights @ COVARIANCE @ weights)


def brute_force(start: np.ndarray) -> tuple[float, np.ndarray]:
    """The best objective, and its weights, over every ``start + STEP * k`` in ``[0, 1]`` with ``sum <= 1``."""
    ranges = [
        range(int(np.ceil(-s / step - 1e-9)), int(np.floor((1 - s) / step + 1e-9)) + 1)
        for s, step in zip(start, STEP, strict=True)
    ]
    best, best_weights = -np.inf, start
    for counts in product(*ranges):
        weights = start + STEP * np.array(counts)
        if weights.sum() <= 1 + 1e-12:
            value = mean_variance(weights)
            if value > best:
                best, best_weights = value, weights
    return best, best_weights


def lot_counts(amount: np.ndarray) -> np.ndarray:
    """``amount`` in lots."""
    return amount / STEP


def is_whole(counts: np.ndarray) -> bool:
    """Every count within the solver's integrality noise of a whole number."""
    return bool(np.all(np.abs(counts - np.rint(counts)) <= INTEGRALITY_NOISE))


def test_round_lots_validates_its_arguments() -> None:
    """Bad prices, value, lot sizes or ``on`` fail at the call."""
    with pytest.raises(ValueError, match="per asset"):
        constraint.RoundLots(10.0, VALUE)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prices must be finite and positive"):
        constraint.RoundLots({"A": 1.0, "B": 0.0, "C": 1.0}, VALUE)
    with pytest.raises(ValueError, match="prices must be finite and positive"):
        constraint.RoundLots([], VALUE)
    with pytest.raises(ValueError, match="value must be a finite, positive number"):
        constraint.RoundLots(PRICES, 0.0)
    with pytest.raises(ValueError, match="value must be a finite, positive number"):
        constraint.RoundLots(PRICES, float("inf"))
    with pytest.raises(ValueError, match="lot_sizes must be finite and positive"):
        constraint.RoundLots(PRICES, VALUE, lot_sizes=-1)
    with pytest.raises(ValueError, match="on must be 'trades' or 'holdings'"):
        constraint.RoundLots(PRICES, VALUE, on="positions")


def test_lots_counts_whole_lots() -> None:
    """``lots`` turns weights into rounded lot counts, per asset lot sizes included."""
    holdings = constraint.RoundLots([50.0, 62.5, 100.0], VALUE, lot_sizes={"A": 20, "B": 20, "C": 20}, on="holdings")
    assert holdings.lots({"A": 0.3, "B": 0.25, "C": 0.4}) == {"A": 3, "B": 2, "C": 2}
    trades = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES)
    assert trades.lots({"A": 0.43, "B": 0.145, "C": 0.31}, CURRENT) == {"A": 1, "B": -1, "C": 0}
    with pytest.raises(ValueError, match="needs initial_weights"):
        trades.lots({"A": 0.3, "B": 0.3, "C": 0.4})


@pytest.mark.usefixtures("mosek_license")
def test_holdings_match_brute_force() -> None:
    """Rounded holdings: whole lots, and the optimum of enumerating every lot count."""
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES, on="holdings")
    result = optimize(model(), objective.MeanVariance(MEAN, RISK_AVERSION), [*BOUNDS, lots])
    weights = values(result.weights)
    assert is_whole(lot_counts(weights))
    best, best_weights = brute_force(np.zeros(3))
    assert mean_variance(weights) == pytest.approx(best, rel=MIO_GAP)
    assert lots.lots(result.weights) == dict(zip(ASSETS, np.rint(best_weights / STEP).astype(int), strict=True))
    assert result.cash == pytest.approx(1 - best_weights.sum(), abs=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_trades_match_brute_force() -> None:
    """Rounded trades: every trade a whole number of lots, and the enumerated optimum."""
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES)
    result = optimize(model(), objective.MeanVariance(MEAN, RISK_AVERSION), [*BOUNDS, lots], initial_weights=CURRENT)
    weights = values(result.weights)
    assert is_whole(lot_counts(weights - CURRENT))
    best, best_weights = brute_force(CURRENT)
    assert mean_variance(weights) == pytest.approx(best, rel=MIO_GAP)
    expected = dict(zip(ASSETS, np.rint((best_weights - CURRENT) / STEP).astype(int), strict=True))
    assert lots.lots(result.weights, CURRENT) == expected
    assert any(expected.values())


@pytest.mark.usefixtures("mosek_license")
def test_trades_need_the_current_holdings() -> None:
    """``on="trades"`` without ``initial_weights`` names the constraint."""
    with pytest.raises(ValueError, match="RoundLots needs the current holdings"):
        optimize(model(), objective.MeanVariance(MEAN, RISK_AVERSION), [*BOUNDS, constraint.RoundLots(PRICES, VALUE)])


@pytest.mark.usefixtures("mosek_license")
def test_exact_budget_without_cash_points_to_cash() -> None:
    """Off-grid holdings can't trade in lots to an exact budget: the error suggests ``Cash``."""
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES)
    no_cash = [constraint.LongOnly(), constraint.PositionBounds(upper=1.0), constraint.FullyInvested(), lots]
    # CURRENT sums to 0.91 and every lot is a multiple of 0.025, so no trade reaches 1.
    with pytest.raises(OptimizationError, match=r"infeasible.*add constraint\.Cash\(\)"):
        optimize(model(), objective.MeanVariance(MEAN, RISK_AVERSION), no_cash, initial_weights=CURRENT)


@pytest.mark.usefixtures("mosek_license")
def test_infeasible_without_a_budget_gives_no_cash_hint() -> None:
    """The hint is only for an exact budget; other infeasibility keeps the plain message."""
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES, on="holdings")
    # Every holding below its first lot forces all weights to zero, which misses the return target.
    tight = [constraint.LongOnly(), constraint.PositionBounds(upper=0.05), constraint.MinReturn(MEAN, 0.01), lots]
    with pytest.raises(OptimizationError, match="infeasible") as caught:
        optimize(model(), objective.MinimizeRisk(), tight)
    assert "Cash" not in str(caught.value)


@pytest.mark.usefixtures("mosek_license")
def test_grid_point_bound_is_reachable() -> None:
    """A position bound that is itself a whole number of lots stays reachable (no rounding it away)."""
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES, on="holdings")
    capped = [
        constraint.LongOnly(),
        constraint.PositionBounds(upper=0.3),
        constraint.Cash(),
        constraint.FullyInvested(),
    ]
    result = optimize(model(), objective.MaximizeReturn(MEAN), [*capped, lots])
    # The cap of 0.3 is exactly 3 lots of A, but not a whole number of lots of B (0.125) or C (0.2).
    assert lots.lots(result.weights) == {"A": 3, "B": 2, "C": 1}


@pytest.mark.usefixtures("mosek_license")
def test_rounds_every_period_of_a_plan() -> None:
    """In a plan each period's trade is whole lots, and a later period's missing cash is hinted too."""
    goal = objective.MeanVariance(MEAN, RISK_AVERSION)
    lots = constraint.RoundLots(PRICES, VALUE, lot_sizes=LOT_SIZES)
    periods = [multiperiod.Period(model(), goal, [*BOUNDS, lots]) for _ in range(3)]
    plan = multiperiod.optimize(periods, initial_weights=CURRENT)
    previous = CURRENT
    for result in plan.periods:
        weights = values(result.weights)
        assert is_whole(lot_counts(weights - previous))
        previous = weights

    no_cash = [constraint.LongOnly(), constraint.PositionBounds(upper=1.0), constraint.FullyInvested(), lots]
    periods = [multiperiod.Period(model(), goal, BOUNDS), multiperiod.Period(model(), goal, no_cash)]
    off_grid = {"A": 0.333, "B": 0.27, "C": 0.31}
    # The first period may sit anywhere; the second must then trade whole lots to exactly 1.
    plan = multiperiod.optimize(periods, initial_weights=off_grid)
    assert is_whole(lot_counts(values(plan.periods[1].weights) - values(plan.periods[0].weights)))
    with pytest.raises(OptimizationError, match=r"add constraint\.Cash\(\)"):
        multiperiod.optimize(
            [multiperiod.Period(model(), goal, no_cash), multiperiod.Period(model(), goal, no_cash)],
            initial_weights=CURRENT,
        )
