# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``to_fusion`` writes a Fusion script that solves to exactly what ``optimize`` returns (#175).

The script rebuilds the model ``optimize`` builds, call for call, so the same solver on
the same model gives the same weights: they are compared to 1e-7. Every companion
snippet that calls ``optimize`` is re-exported (its calls are intercepted), and a list
of further problems covers the building blocks the companion leaves out.
"""

from __future__ import annotations

import ast
import runpy
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mosek.fusion as mf
import numpy as np
import pytest

import mofinopt
from mofinopt import constraint, objective, risk, uncertainty
from mofinopt._build import _build

to_fusion = mofinopt.to_fusion

SNIPPETS = Path(__file__).resolve().parents[1] / "docs" / "companion" / "snippets"
TOLERANCE = 1e-7

RNG = np.random.default_rng(7)
N = 6
A = RNG.normal(size=(N, N))
SIGMA = 0.04 * (A @ A.T / N + np.eye(N))
MU = np.linspace(0.03, 0.12, N)
X0 = np.full(N, 1.0 / N)
# Drawn through the Cholesky factor, not RNG.multivariate_normal: its SVD makes the draws
# differ across platforms, which moved the entropic-risk cap below out of reach on Linux.
SCENARIOS = MU + RNG.standard_normal((60, N)) @ np.linalg.cholesky(SIGMA).T
B = RNG.normal(size=(N, 2))
F = np.array([[0.04, 0.01], [0.01, 0.02]])
D = np.full(N, 0.01)


def _exported_weights(source: str) -> np.ndarray:
    """Save an exported script, run it as a user would, and return its weights."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "exported.py"
        path.write_text(source)
        return np.asarray(runpy.run_path(str(path))["weights"])


def _check(risk_model: Any, goal: Any, constraints: list[Any], **kwargs: Any) -> str:
    """Export, run, and compare with ``optimize``; return the source."""
    source = to_fusion(risk_model, goal, constraints, **kwargs)
    expected = np.array(list(mofinopt.optimize(risk_model, goal, constraints, **kwargs).weights.values()))
    np.testing.assert_allclose(_exported_weights(source), expected, atol=TOLERANCE)
    return source


# ---- companion snippets -------------------------------------------------------------------


COMPANION = sorted(p.stem for p in SNIPPETS.glob("ch*_mofinopt.py"))


@pytest.mark.parametrize("name", COMPANION)
def test_companion_snippets_export(name: str, monkeypatch: pytest.MonkeyPatch, mosek_license: None) -> None:
    """Every ``optimize`` call in the companion exports to a script with its weights."""
    calls: list[str] = []
    original = mofinopt.optimize

    def optimize(risk_model: Any, goal: Any, constraints: Any = (), **kwargs: Any) -> Any:
        """Optimise as usual, and check the export of the same call."""
        constraints = list(constraints)
        result = original(risk_model, goal, constraints, **kwargs)
        exportable = {k: v for k, v in kwargs.items() if k in ("initial_weights", "time_limit", "mip_gap")}
        source = to_fusion(risk_model, goal, constraints, **exportable)
        expected = np.array(list(result.weights.values()))
        np.testing.assert_allclose(_exported_weights(source), expected, atol=TOLERANCE)
        calls.append(source)
        return result

    monkeypatch.setattr(mofinopt, "optimize", optimize)
    monkeypatch.syspath_prepend(str(SNIPPETS))
    runpy.run_path(str(SNIPPETS / f"{name}.py"), run_name="__main__")
    if name.startswith(("ch04_shrinkage", "ch09", "ch11")):  # no optimize call: estimation, risk_budgeting, plan
        return
    assert calls, f"{name} made no optimize call"


# ---- building blocks the companion leaves out ----------------------------------------------


SAMPLE = risk.SampleCovariance(SIGMA)
SCENARIO = risk.ScenarioRiskModel(SCENARIOS)
FACTOR = risk.FactorRiskModel(B, F, D)
STRESSED = [risk.ScenarioRiskModel(SCENARIOS * scale - 0.05) for scale in (1.5, 2.0)]
BUDGET = [constraint.FullyInvested(), constraint.LongOnly()]


def _custom(ctx: Any) -> None:
    """A user's Fusion row: the first two weights sum to at most 0.3."""
    ctx.model.constraint(mf.Expr.add(ctx.weights.index(0), ctx.weights.index(1)), mf.Domain.lessThan(0.3))


def _log_growth(ctx: Any) -> Any:
    """A user's objective: the mean log growth over the scenarios, one exponential cone each."""
    n = len(SCENARIOS)
    t = ctx.model.variable(n)
    wealth = mf.Expr.add(mf.Expr.constTerm(n, 1.0), mf.Expr.mul(mf.Matrix.dense(SCENARIOS), ctx.weights))
    ctx.model.constraint(mf.Expr.hstack(wealth, mf.Expr.constTerm(n, 1.0), t), mf.Domain.inPExpCone())
    return mf.Expr.mul(1.0 / n, mf.Expr.sum(t))


CASES: dict[str, tuple[Any, Any, list[Any], dict[str, Any]]] = {
    "max-volatility": (SAMPLE, objective.MaximizeReturn(MU), [*BUDGET, SAMPLE.max_volatility(0.18)], {}),
    "mean-volatility-ellipsoid": (
        SAMPLE,
        objective.MeanVolatility(MU, 1.0, uncertainty=uncertainty.Ellipsoid(SIGMA / 60, 2.0)),
        BUDGET,
        {},
    ),
    "min-return-box": (
        SAMPLE,
        objective.MinimizeRisk(),
        [*BUDGET, constraint.MinReturn(MU, 0.07, uncertainty=uncertainty.Box(0.005))],
        {},
    ),
    "groups-and-bounds": (
        SAMPLE,
        objective.MeanVariance(MU, 3.0),
        [
            constraint.FullyInvested(),
            constraint.PositionBounds(-0.1, 0.4),
            constraint.GroupLimits(["a", "a", "b", "b", "c", "c"], {"a": (None, 0.5)}),
            constraint.MaxLeverage(1.4),
        ],
        {},
    ),
    "linear-constraints": (
        SAMPLE,
        objective.MaximizeSharpe(MU, risk_free=0.01),
        [
            *BUDGET,
            constraint.LinearConstraints(
                [[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, -1, 0], [0.5, 1, 1.5, 1, 0.5, 2]],
                lower=[0.3, -np.inf, 0.9],
                upper=[0.3, 0.2, np.inf],
                names=["ab", "spread", "beta"],
            ),
        ],
        {},
    ),
    "per-asset-min-position": (
        SAMPLE,
        objective.MeanVariance(MU, 2.0),
        [*BUDGET, constraint.PositionBounds(upper=0.6), constraint.MinPosition(np.linspace(0.0, 0.25, N))],
        {"mip_gap": 1e-6},
    ),
    "cash": (SAMPLE, objective.MeanVariance(MU, 6.0), [constraint.Cash(rate=0.02), *BUDGET], {}),
    "penalties": (
        SAMPLE,
        objective.MeanVariance(MU, 3.0)
        - objective.L1Penalty(0.002, target=X0)
        - objective.TradingCost([(0.1, 0.001), (np.inf, 0.004)])
        - objective.MarketImpact(0.01),
        BUDGET,
        {"initial_weights": X0},
    ),
    "self-financing": (
        SAMPLE,
        objective.MeanVariance(MU, 3.0),
        [constraint.Cash(), constraint.LongOnly(), constraint.SelfFinancing(objective.TradingCost(0.002))],
        {"initial_weights": X0},
    ),
    "cardinality": (
        SAMPLE,
        objective.MeanVariance(MU, 2.0),
        [*BUDGET, constraint.PositionBounds(upper=0.6), constraint.MaxPositions(3), constraint.MinPosition(0.05)],
        {"mip_gap": 1e-6},
    ),
    "round-lots": (
        SAMPLE,
        objective.MeanVariance(MU, 3.0),
        [constraint.Cash(), *BUDGET, constraint.RoundLots(np.full(N, 50.0), 10_000.0, on="holdings")],
        {},
    ),
    "factor-limits": (
        FACTOR,
        objective.MeanVariance(MU, 3.0),
        [*BUDGET, FACTOR.exposure_bounds({0: (-0.5, 0.5)}), FACTOR.max_factor_volatility(0.15)],
        {},
    ),
    "diversification": (SAMPLE, objective.MaximizeDiversification(), BUDGET, {}),
    "mean-cvar-drawdown": (
        SCENARIO,
        objective.MeanCVaR(MU, 1.0, confidence=0.9),
        [*BUDGET, SCENARIO.max_drawdown(0.6)],
        {},
    ),
    "foreign-cvar-sets": (
        SAMPLE,
        objective.MaximizeReturn(MU),
        [
            *BUDGET,
            STRESSED[0].max_cvar(0.3, confidence=0.9),
            risk.ScenarioRiskModel.max_average_cvar(STRESSED, 0.35, confidence=0.9, coefficients=[0.5, 0.6]),
        ],
        {},
    ),
    "evar": (SCENARIO, objective.MinimizeEVaR(0.9), BUDGET, {}),
    "gini": (SCENARIO, objective.MinimizeGini(), BUDGET, {}),
    "growth-cash": (SCENARIO, objective.MaximizeGrowth(), [constraint.Cash(rate=0.01), *BUDGET], {}),
    # The ball is on log returns, so every return must stay above -100%: a calmer copy.
    "wasserstein-kelly": (
        risk.ScenarioRiskModel(0.25 * SCENARIOS),
        objective.MaximizeGrowth(radius=0.05, norm="l2"),
        BUDGET,
        {},
    ),
    "entropic-risk": (
        SCENARIO,
        objective.MinimizeEntropicRisk(4.0) + objective.L1Penalty(0.001, target=X0),
        BUDGET,
        {"initial_weights": X0},
    ),
    "growth-entropic-limit": (
        SCENARIO,
        objective.MaximizeGrowth(),
        [*BUDGET, SCENARIO.max_entropic_risk(-0.058, 2.0)],
        {},
    ),
    "custom": (
        SAMPLE,
        objective.MaximizeReturn(MU),
        [*BUDGET, constraint.Custom(_custom), constraint.PositionBounds(upper=0.5)],
        {},
    ),
    "custom-objective": (SCENARIO, objective.Custom(_log_growth) - objective.L2Penalty(0.01), BUDGET, {}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_exported_script_matches_optimize(name: str, mosek_license: None) -> None:
    """The exported script's weights equal ``optimize``'s."""
    risk_model, goal, constraints, kwargs = CASES[name]
    _check(risk_model, goal, constraints, **kwargs)


def test_mixture_expected_utility(mosek_license: None) -> None:
    """A Gaussian mixture's exponential and rotated cones export too."""
    mixture = risk.GaussianMixture([0.7, 0.3], [MU, MU - 0.1], [SIGMA, 2 * SIGMA])
    _check(mixture, objective.MaximizeExpectedUtility(4.0), BUDGET)


def test_ratio_objectives_read_back_y_over_z(mosek_license: None) -> None:
    """``MaximizeSharpe`` scripts divide the homogenised weights by the scale."""
    source = _check(SAMPLE, objective.MaximizeSharpe(MU, risk_free=0.01), BUDGET)
    assert "weights = np.array(w.level()) / scale.level()[0]" in source


# ---- the script's text (no license needed: nothing is solved) ------------------------------


def test_script_names_blocks_and_data() -> None:
    """Comments name each constraint and the objective; known arrays keep their names."""
    source = to_fusion(
        SAMPLE,
        objective.MeanVariance(MU, 4.0),
        [*BUDGET, constraint.MaxTurnover(0.3)],
        initial_weights=X0,
        data={"MU": MU, "X0": X0},
    )
    ast.parse(source)
    assert "# FullyInvested()" in source
    assert "# MaxTurnover(limit=0.3)" in source
    assert "# objective: MeanVariance(expected_returns=MU, risk_aversion=4.0)" in source
    assert "Expr.dot(MU, w)" in source
    assert "trade_size = M.variable(" in source  # helper variables named by what built them
    assert "MU = np.array([" in source
    assert "# SampleCovariance._g\ng = np.array(" in source  # derived arrays say where they come from
    assert "X0 = np.full(6, " in source


def test_data_module_imports_named_arrays() -> None:
    """With ``data_module``, the named arrays are imported rather than written out."""
    source = to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), BUDGET, data={"MU": MU}, data_module="inputs")
    assert "from inputs import MU\n" in source
    assert "MU = " not in source


def test_risk_limit_comment_reads_like_the_call() -> None:
    """Risk limits made by the model are labelled by their call."""
    source = to_fusion(SAMPLE, objective.MaximizeReturn(MU), [*BUDGET, SAMPLE.max_volatility(0.2)])
    assert "# SampleCovariance.max_volatility(0.2)" in source


def test_solver_settings_are_written() -> None:
    """``time_limit`` and ``mip_gap`` become solver parameters."""
    source = to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), BUDGET, time_limit=5.0, mip_gap=1e-3)
    assert "M.setSolverParam('optimizerMaxTime', 5.0)" in source
    assert "M.setSolverParam('mioTolRelGap', 0.001)" in source


def test_other_threads_are_not_recorded() -> None:
    """A problem built in another thread while ``to_fusion`` runs leaves no trace in the script."""

    def build_another() -> None:
        """Build a different problem, as an ``optimize`` call in another thread would."""
        with mf.Model("other") as model:
            limits = [*BUDGET, constraint.PositionBounds(0.0, 0.777)]
            _build(model, SAMPLE, objective.MeanVariance(MU, 4.0), limits, None)

    def script(*, busy: bool) -> str:
        """Export a problem, with or without another thread at work half-way through."""

        def add_nothing(_ctx: Any) -> None:
            """Let the other thread run while the export is recording."""
            if busy:
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(build_another).result()

        return to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), [*BUDGET, constraint.Custom(add_nothing)])

    assert script(busy=True) == script(busy=False)


def test_fusion_is_left_unpatched() -> None:
    """Tracing restores every Fusion function it wrapped, even after an error."""
    before = (mf.Expr.__dict__["sum"], mf.Model.__dict__["constraint"])
    to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), BUDGET)
    with pytest.raises(TypeError):
        to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), ["not a constraint"])  # type: ignore[list-item]
    assert (mf.Expr.__dict__["sum"], mf.Model.__dict__["constraint"]) == before


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"data_module": "inputs"}, "data_module needs data"),
        ({"data": {"MU": MU}, "data_module": "os\nprint(1)\nfrom os"}, "not the dotted name of a module"),
        ({"data": {"MU": MU}, "data_module": "inputs.class"}, "not the dotted name of a module"),
        ({"data": {"MU": MU}, "data_module": ""}, "not the dotted name of a module"),
        ({"data": {"np": MU}}, "not usable"),
        ({"data": {"1x": MU}}, "not usable"),
    ],
)
def test_bad_data_arguments(kwargs: dict[str, Any], match: str) -> None:
    """Data names must be usable Python names, and a module needs names."""
    with pytest.raises(ValueError, match=match):
        to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), BUDGET, **kwargs)


# ---- the tracer's helpers ------------------------------------------------------------------


def test_floats_and_names_render_as_python() -> None:
    """Infinities and NaN are written as Python expressions; names are made identifiers."""
    from mofinopt._export_trace import _float, _identifier

    assert _float(np.inf) == "float('inf')"
    assert _float(-np.inf) == "-float('inf')"
    assert _float(np.nan) == "float('nan')"
    assert _identifier("2nd stage") == "_2nd_stage"
    assert _identifier("class") == "_class"


def test_comparisons_that_cannot_be_decided_count_as_changed() -> None:
    """A field whose ``==`` raises is shown in comments rather than dropped."""
    from mofinopt._export import _same

    class Ambiguous:
        """A value whose comparison raises, like a pandas Series against None."""

        def __eq__(self, other: object) -> bool:
            """Refuse to compare."""
            raise ValueError

        __hash__ = None  # type: ignore[assignment]

    assert not _same(Ambiguous(), None)
    assert not _same(np.zeros(2), None)
    assert _same(1.0, 1.0)


def test_tracer_writes_literals_and_refuses_unknown_objects() -> None:
    """Strings, keyword arguments and 1-tuples render as Python; unknown objects are reported."""
    from mofinopt._export_script import _Renderer
    from mofinopt._export_trace import _Call, _Seq, _Tracer

    with mf.Model() as model:
        tracer = _Tracer(model, {}, frozenset())
        assert tracer.node("x") == "'x'"
        assert tracer.node(None) == "None"
        assert _Renderer(tracer).text(_Seq(("1",), "()")) == "(1,)"
        assert _Renderer(tracer).text(_Call("f", (_Call("k=", ("2",)),))) == "f(k=2)"
        assert tracer.node(object()) == "<object>"
        assert tracer.unrendered == ["object"]


def test_unrenderable_arguments_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """A script with an argument the exporter cannot write is refused, not returned broken."""
    from mofinopt._export_trace import _Tracer

    original = _Tracer.node

    def node(self: Any, value: Any) -> Any:
        """Pretend the turnover limit is an object the exporter cannot write."""
        if isinstance(value, float) and value == 0.3:
            self.unrendered.append("Opaque")
            return "<Opaque>"
        return original(self, value)

    monkeypatch.setattr(_Tracer, "node", node)
    with pytest.raises(NotImplementedError, match="Opaque"):
        to_fusion(SAMPLE, objective.MeanVariance(MU, 4.0), [*BUDGET, constraint.MaxTurnover(0.3)], initial_weights=X0)


def test_nested_fusion_calls_record_only_the_outer_one() -> None:
    """A Fusion call made while another is being traced (Fusion's own internals) is not recorded."""
    from mofinopt._export_trace import _Tracer, _tracing

    with mf.Model() as model:
        tracer = _Tracer(model, {}, frozenset())
        with _tracing(tracer):
            x = model.variable(2)
            tracer.depth += 1
            mf.Expr.sum(x)  # as if called from inside Fusion
            tracer.depth -= 1
        assert len(tracer.statements) == 1


def test_equal_arrays_are_named_once() -> None:
    """Two input fields holding the same values give one array name."""
    from mofinopt._export import _arrays_of

    @dataclass(frozen=True)
    class Pair:
        """Two array fields."""

        first: np.ndarray
        second: np.ndarray

    found = _arrays_of([Pair(MU, MU.copy())], SAMPLE.assets)
    assert list(found) == ["first"]
