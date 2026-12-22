# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Scenario-tree planning (#189): multiperiod.ScenarioTree and multiperiod.optimize_tree."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, multiperiod, objective, optimize, risk
from mofinopt.errors import OptimizationError


def random_tree(n: int = 3, seed: int = 189) -> multiperiod.ScenarioTree:
    """An unbalanced three-stage tree with its own returns at every node (some leaves at depth 2).

    Its own generator, so the tree doesn't depend on which tests ran before it on a worker.
    """
    rng = np.random.default_rng(seed)
    parents = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6]
    # node 3 -> 8 is a leaf at depth 2; nodes 7 and 8 are leaves; 9..14 at depth 3
    size = len(parents)
    returns = np.vstack([np.zeros(n), rng.normal(0.02, 0.12, size=(size - 1, n))])
    returns[:, 0] = np.r_[0.0, np.full(size - 1, 0.005)]  # a riskless asset
    probabilities = np.ones(size)
    children: dict[int, list[int]] = {}
    for k, p in enumerate(parents[1:], start=1):
        children.setdefault(p, []).append(k)
    for kids in children.values():
        weights = rng.uniform(0.5, 1.5, len(kids))
        probabilities[kids] = weights / weights.sum()
    flows = np.r_[0.0, rng.normal(0.0, 0.05, size - 1)]
    return multiperiod.ScenarioTree(parents, returns, probabilities, flows, assets=["cash", "a", "b"][:n])


def scenario_form(
    tree: multiperiod.ScenarioTree,
    risk_aversion: float,
    confidence: float,
    rate: float,
    upper: float,
    start: np.ndarray,
) -> tuple[float, np.ndarray]:
    """The same plan written per scenario, with explicit non-anticipativity rows: (objective, root holdings)."""
    parents = tree.parents
    leaves = tree.leaves
    gross = 1.0 + np.asarray(tree.returns)
    flows = np.asarray(tree.cash_flows)
    prob = tree.path_probabilities()
    n = gross.shape[1]
    paths = []
    for leaf in leaves:
        path = [leaf]
        while path[-1] != 0:
            path.append(parents[path[-1]])
        paths.append(path[::-1])
    with mf.Model() as m:
        decision: dict[tuple[int, int], mf.Variable] = {}
        owner: dict[int, mf.Variable] = {}
        terminal = []
        for s, path in enumerate(paths):
            previous = None
            for d, node in enumerate(path[:-1]):
                x = m.variable(n, mf.Domain.greaterThan(0.0))
                decision[s, d] = x
                if node in owner:  # non-anticipativity: same node, same decision
                    m.constraint(mf.Expr.sub(x, owner[node]), mf.Domain.equalsTo(0.0))
                else:
                    owner[node] = x
                if previous is None:
                    held = mf.Expr.constTerm(start)
                    value = mf.Expr.constTerm(float(start.sum() + flows[0]))
                else:
                    held = mf.Expr.mulElm(gross[node], previous)
                    value = mf.Expr.add(mf.Expr.sum(held), float(flows[node]))
                t = m.variable(n, mf.Domain.greaterThan(0.0))
                m.constraint(mf.Expr.sub(t, mf.Expr.sub(x, held)), mf.Domain.greaterThan(0.0))
                m.constraint(mf.Expr.add(t, mf.Expr.sub(x, held)), mf.Domain.greaterThan(0.0))
                m.constraint(
                    mf.Expr.sub(mf.Expr.add(mf.Expr.sum(x), mf.Expr.mul(rate, mf.Expr.sum(t))), value),
                    mf.Domain.equalsTo(0.0),
                )
                m.constraint(
                    mf.Expr.sub(x, mf.Expr.mul(upper, mf.Expr.repeat(mf.Expr.sum(x), n, 0))), mf.Domain.lessThan(0.0)
                )
                previous = x
            leaf = path[-1]
            terminal.append(mf.Expr.add(mf.Expr.dot(gross[leaf], previous), float(flows[leaf])))
        wealth = mf.Expr.vstack(terminal)
        p = prob[list(leaves)]
        w0 = float(start.sum() + flows[0])
        tau = m.variable(1)
        u = m.variable(len(leaves), mf.Domain.greaterThan(0.0))
        losses = mf.Expr.sub(mf.Expr.constTerm(len(leaves), w0), wealth)
        m.constraint(
            mf.Expr.sub(u, mf.Expr.sub(losses, mf.Expr.repeat(tau, len(leaves), 0))), mf.Domain.greaterThan(0.0)
        )
        cvar = mf.Expr.add(tau, mf.Expr.mul(1.0 / (1.0 - confidence), mf.Expr.dot(p, u)))
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(p, wealth), mf.Expr.mul(risk_aversion, cvar)))
        m.solve()
        return float(m.primalObjValue()), np.asarray(decision[0, 0].level())


class TestScenarioTreeShape:
    """Validation and helpers of the tree; no license needed."""

    def test_leaves_decisions_probabilities(self) -> None:
        """from_stages builds a full tree with uniform conditional probabilities."""
        tree = multiperiod.ScenarioTree.from_stages([[[0.1], [-0.1]], [[0.2], [0.0], [-0.2]]])
        assert tree.size == 1 + 2 + 6
        assert tree.decisions == (0, 1, 2)
        assert len(tree.leaves) == 6
        np.testing.assert_allclose(tree.path_probabilities()[list(tree.leaves)], 1 / 6)

    def test_from_stages_cash_flows_and_probabilities(self) -> None:
        """Cash flows are per stage, root first; probabilities per stage."""
        tree = multiperiod.ScenarioTree.from_stages([[[0.1], [-0.1]]], [[0.3, 0.7]], cash_flows=[1.0, -0.5])
        np.testing.assert_allclose(tree.cash_flows, [1.0, -0.5, -0.5])
        np.testing.assert_allclose(tree.probabilities, [1.0, 0.3, 0.7])

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"stages": []}, "at least one stage"),
            ({"stages": [[[0.1]]], "probabilities": [[1.0], [1.0]]}, "one probability array per stage"),
            ({"stages": [[[0.1]]], "cash_flows": [0.0]}, "one cash flow per stage"),
            ({"stages": [[[0.1], [0.2]]], "probabilities": [[1.0]]}, "2 outcomes but 1 probabilities"),
        ],
    )
    def test_from_stages_errors(self, kwargs: dict, match: str) -> None:
        """Malformed stage data is refused."""
        with pytest.raises(ValueError, match=match):
            multiperiod.ScenarioTree.from_stages(**kwargs)

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            (([0], [[0.0]], [1.0]), "root"),
            (([-1, 1], [[0.0], [0.1]], [1.0, 1.0]), "parent must come before"),
            (([-1, 0], [[0.0, 0.0], [0.1, 0.1]], [1.0, 1.0], None, ["a"]), "2 labels, got 1"),
            (([-1, 0], [0.0, 0.1], [1.0, 1.0]), "returns must be 2 x n"),
            (([-1, 0], [[0.0], [np.nan]], [1.0, 1.0]), "finite"),
            (([-1, 0], [[0.1], [0.1]], [1.0, 1.0]), "row 0"),
            (([-1, 0], [[0.0], [0.1]], [1.0, -1.0]), "non-negative"),
            (([-1, 0], [[0.0], [0.1]], [0.5, 1.0]), "root's probability"),
            (([-1, 0, 0], [[0.0], [0.1], [0.0]], [1.0, 0.5, 0.4]), "sum to 1 at nodes \\[0\\]"),
            (([-1, 0], [[0.0], [0.1]], [1.0, 1.0], [0.0]), "cash_flows"),
        ],
    )
    def test_invalid(self, args: tuple, match: str) -> None:
        """Every malformed tree is refused at the call site."""
        with pytest.raises(ValueError, match=match):
            multiperiod.ScenarioTree(*args)

    def test_plan_cvar_numpy(self) -> None:
        """TreePlan.cvar splits the probability at the quantile."""
        plan = multiperiod.TreePlan({}, {1: 0.8, 2: 1.0, 3: 1.2}, {1: 0.25, 2: 0.25, 3: 0.5}, 1.0, 0.0)
        assert plan.cvar(0.8) == pytest.approx(0.2)
        assert plan.cvar(0.5) == pytest.approx((0.25 * 0.2 + 0.25 * 0.0) / 0.5)
        assert plan.expected_wealth == pytest.approx(1.05)
        with pytest.raises(ValueError, match="confidence"):
            plan.cvar(1.0)

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda: multiperiod.MeanCVaR(-1.0), "risk_aversion"),
            (lambda: multiperiod.MeanCVaR(1.0, 1.5), "confidence"),
            (lambda: multiperiod.MinimizeCVaR(0.0), "confidence"),
            (lambda: multiperiod.MaxCVaR(np.inf), "limit"),
            (lambda: multiperiod.MaxCVaR(0.1, 1.0), "confidence"),
            (lambda: multiperiod.MinWealth(np.nan), "floor"),
        ],
    )
    def test_arguments(self, make: object, match: str) -> None:
        """Objectives and limits check their arguments when created."""
        with pytest.raises(ValueError, match=match):
            make()  # type: ignore[operator]


TREE = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]] * 2, assets=["stock", "bond"])


class TestOptimizeTreeArguments:
    """Refusals before any solve; no license needed."""

    @pytest.mark.parametrize(
        "item",
        [
            constraint.MaxTurnover(0.5),
            constraint.Budget(0.5),
            constraint.CashNeutral(),
            constraint.MaxPositions(1),
            constraint.Cash(),
            risk.SampleCovariance(np.eye(2), assets=["stock", "bond"]).max_volatility(0.1),
        ],
    )
    def test_refused_constraints(self, item: constraint.Constraint) -> None:
        """Constraints that don't scale with a node's wealth are refused by name."""
        with pytest.raises(TypeError, match="cannot use"):
            multiperiod.optimize_tree(TREE, multiperiod.ExpectedWealth(), [item])

    def test_wrong_types(self) -> None:
        """The tree, objective, limits and constraints are type-checked."""
        with pytest.raises(TypeError, match="ScenarioTree"):
            multiperiod.optimize_tree("tree", multiperiod.ExpectedWealth())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="objective must be"):
            multiperiod.optimize_tree(TREE, objective.MaximizeReturn([0.1, 0.0]))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="terminal_constraints"):
            multiperiod.optimize_tree(TREE, multiperiod.ExpectedWealth(), terminal_constraints=[constraint.LongOnly()])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="constraints must come"):
            multiperiod.optimize_tree(TREE, multiperiod.ExpectedWealth(), ["long only"])  # type: ignore[list-item]

    def test_start_and_rates(self) -> None:
        """One starting point, and non-negative rates."""
        with pytest.raises(ValueError, match="not both"):
            multiperiod.optimize_tree(
                TREE, multiperiod.ExpectedWealth(), initial_wealth=1.0, initial_holdings=[0.5, 0.5]
            )
        with pytest.raises(ValueError, match="trading_cost"):
            multiperiod.optimize_tree(TREE, multiperiod.ExpectedWealth(), trading_cost=-0.01)
        with pytest.raises(ValueError, match="trading_cost"):
            multiperiod.optimize_tree(TREE, multiperiod.ExpectedWealth(), trading_cost={"stock": 0.01})


@pytest.mark.usefixtures("mosek_license")
class TestOptimizeTree:
    """Solved plans, checked against independent formulations."""

    @pytest.mark.parametrize(("risk_aversion", "rate", "upper"), [(0.5, 0.0, 1.0), (2.0, 0.002, 0.6), (5.0, 0.01, 0.8)])
    def test_matches_scenario_form(self, risk_aversion: float, rate: float, upper: float) -> None:
        """Node form = scenario form with non-anticipativity rows, on an unbalanced tree with cash flows and costs."""
        tree = random_tree()
        start = np.array([0.4, 0.3, 0.3])
        plan = multiperiod.optimize_tree(
            tree,
            multiperiod.MeanCVaR(risk_aversion, 0.8),
            [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=upper)],
            initial_holdings=start,
            trading_cost=rate,
        )
        value, root = scenario_form(tree, risk_aversion, 0.8, rate, upper, start)
        assert plan.objective_value == pytest.approx(value, abs=1e-6)
        np.testing.assert_allclose(list(plan.root.holdings.values()), root, atol=1e-5)
        # the reported numbers agree with the objective
        cvar = plan.cvar(0.8)
        assert plan.expected_wealth - risk_aversion * cvar == pytest.approx(value, abs=1e-6)
        for result in plan.nodes.values():
            assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-7)
            # holdings / wealth: the solver's ~1e-7 row tolerance, divided by the node's wealth
            assert max(result.weights.values()) <= upper + 1e-6

    def test_one_stage_mean_cvar_equals_optimize(self) -> None:
        """A one-period tree is the single-period MeanCVaR on the same scenarios."""
        scenarios = np.random.default_rng(256).normal(0.01, 0.1, size=(40, 3))
        tree = multiperiod.ScenarioTree.from_stages([scenarios])
        plan = multiperiod.optimize_tree(tree, multiperiod.MeanCVaR(2.0, 0.9), [constraint.LongOnly()])
        model = risk.ScenarioRiskModel(scenarios)
        single = optimize(
            model,
            objective.MeanCVaR(scenarios.mean(axis=0), 2.0, 0.9),
            [constraint.LongOnly(), constraint.FullyInvested()],
        )
        np.testing.assert_allclose(list(plan.root.weights.values()), list(single.weights.values()), atol=1e-5)

    def test_one_stage_log_equals_kelly(self) -> None:
        """A one-period tree's expected log wealth is objective.MaximizeGrowth."""
        scenarios = np.random.default_rng(269).normal(0.03, 0.2, size=(30, 2))
        tree = multiperiod.ScenarioTree.from_stages([scenarios])
        plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedLogWealth(), [constraint.LongOnly()])
        single = optimize(
            risk.ScenarioRiskModel(scenarios),
            objective.MaximizeGrowth(),
            [constraint.LongOnly(), constraint.FullyInvested()],
        )
        # log growth is flat at its optimum: equal values to ~1e-8 leave the weights ~1e-4 apart
        growth = np.mean(np.log1p(scenarios @ np.array(list(single.weights.values()))))
        assert plan.objective_value == pytest.approx(growth, abs=1e-7)
        np.testing.assert_allclose(list(plan.root.weights.values()), list(single.weights.values()), atol=1e-4)
        expected_log = sum(
            p * np.log(w) for p, w in zip(plan.leaf_probabilities.values(), plan.terminal_wealth.values(), strict=True)
        )
        assert plan.objective_value == pytest.approx(expected_log, abs=1e-6)

    def test_cash_flows_on_a_riskless_tree(self) -> None:
        """Deterministic arithmetic: ((1 * 1.01) - 0.1) * 1.01 + 0.05."""
        tree = multiperiod.ScenarioTree.from_stages([[[0.01]], [[0.01]]], cash_flows=[0.0, -0.1, 0.05])
        plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth())
        assert plan.expected_wealth == pytest.approx((1.01 - 0.1) * 1.01 + 0.05)
        assert plan.nodes[1].wealth == pytest.approx(0.91)

    def test_cost_of_buying_from_cash(self) -> None:
        """Starting from cash, the root pays the rate on what it buys: invested = W0 / (1 + c)."""
        plan = multiperiod.optimize_tree(
            TREE, multiperiod.ExpectedWealth(), [constraint.LongOnly()], initial_wealth=2.0, trading_cost=0.01
        )
        assert plan.root.wealth == pytest.approx(2.0 / 1.01)
        assert plan.root.trading_cost == pytest.approx(2.0 - 2.0 / 1.01)

    def test_costs_per_asset_and_from_holdings(self) -> None:
        """Per-asset rates by label; holding what is optimal already costs nothing."""
        plan = multiperiod.optimize_tree(
            TREE,
            multiperiod.ExpectedWealth(),
            [constraint.LongOnly()],
            initial_holdings={"stock": 1.0, "bond": 0.0},
            trading_cost={"stock": 0.01, "bond": 0.0},
        )
        assert plan.root.trading_cost == pytest.approx(0.0, abs=1e-9)
        assert plan.root.holdings["stock"] == pytest.approx(1.0)

    def test_recourse(self) -> None:
        """Under a CVaR cap the plan reacts: more stock after gains, none after a loss."""
        plan = multiperiod.optimize_tree(
            TREE,
            multiperiod.ExpectedWealth(),
            [constraint.LongOnly()],
            terminal_constraints=[multiperiod.MaxCVaR(0.0, 0.75)],
        )
        assert plan.cvar(0.75) == pytest.approx(0.0, abs=1e-6)
        assert plan.nodes[1].weights["stock"] > plan.root.weights["stock"] > plan.nodes[2].weights["stock"] - 1e-7
        assert plan.nodes[2].weights["stock"] == pytest.approx(0.0, abs=1e-6)

    def test_cvar_limit_is_money(self) -> None:
        """MaxCVaR's limit is in money, not scaled by the root's wealth (here 2)."""
        plan = multiperiod.optimize_tree(
            TREE,
            multiperiod.ExpectedWealth(),
            [constraint.LongOnly()],
            terminal_constraints=[multiperiod.MaxCVaR(0.05, 0.75)],
            initial_wealth=2.0,
        )
        assert plan.cvar(0.75) == pytest.approx(0.05, abs=1e-6)

    def test_minimize_cvar_value(self) -> None:
        """MinimizeCVaR's optimal value is the plan's CVaR."""
        plan = multiperiod.optimize_tree(random_tree(), multiperiod.MinimizeCVaR(0.7), [constraint.LongOnly()])
        assert plan.objective_value == pytest.approx(plan.cvar(0.7), abs=1e-6)

    def test_min_wealth(self) -> None:
        """A floor on every leaf binds where expected wealth would breach it, and too high a floor is infeasible."""
        plan = multiperiod.optimize_tree(
            TREE,
            multiperiod.ExpectedWealth(),
            [constraint.LongOnly()],
            terminal_constraints=[multiperiod.MinWealth(0.98)],
        )
        assert min(plan.terminal_wealth.values()) == pytest.approx(0.98, abs=1e-6)
        with pytest.raises(OptimizationError, match="No optimal plan on the tree"):
            multiperiod.optimize_tree(
                TREE, multiperiod.ExpectedWealth(), terminal_constraints=[multiperiod.MinWealth(2.0)]
            )

    def test_run_id_and_zero_wealth_node(self) -> None:
        """Each plan carries a run id; a node left with no wealth reports undefined weights."""
        tree = multiperiod.ScenarioTree.from_stages([[[0.0, -1.0], [0.0, 1.0]], [[0.0, 0.0]]])
        plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth(), [constraint.LongOnly()])
        assert plan.run_id
        assert plan.nodes[1].wealth == pytest.approx(0.0, abs=1e-7)
        assert all(np.isnan(v) for v in plan.nodes[1].weights.values())
