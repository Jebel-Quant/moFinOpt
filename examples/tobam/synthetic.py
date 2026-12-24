# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""TOBAM's worked examples, recomputed and compared with the printed numbers.

These need no market data, so they are true replications: every printed number is
checked to its printed precision.

- Choueifaty and Coignard (2008), examples 1 and 2 and equations 4, 6 and 8.
- Choueifaty, Froidure and Reynier (2013), tables 1 to 5, equation 2.2 and the core
  properties of the MDP.
- Froidure, Jalalzai and Choueifaty (2019), equation 7.5 and the matrices of example
  4.9, the objectives of table 1, and propositions 4.5, 5.7, 7.1, 7.2 and 7.3.
- TOBAM dashboard (November 2022), figures 1 and 2.

uv run python examples/tobam/synthetic.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, nnls

from mofinopt import constraint, objective, optimize, risk, risk_budgeting

Array = NDArray[np.float64]
LONG_ONLY = [constraint.FullyInvested(), constraint.LongOnly()]
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one comparison."""
    CHECKS.append((name, bool(ok), detail))
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}")


def close(name: str, got: Array | float, printed: Array | list[float] | float, half_unit: float) -> None:
    """Check ``got`` against a printed value, allowing half a unit in its last digit."""
    gap = float(np.max(np.abs(np.asarray(got, float) - np.asarray(printed, float))))
    check(name, gap <= half_unit * 1.02, f"got {np.round(got, 4)} printed {np.asarray(printed)}")


def covariance(vols: Array | list[float], corr: Array | list[list[float]]) -> Array:
    """Covariance matrix from volatilities and correlations."""
    return np.outer(vols, vols) * np.asarray(corr)


def solve(sigma: Array, name: str) -> Array:
    """Weights of EW, EVW, ERC, MV or MDP."""
    n = len(sigma)
    vols = np.sqrt(np.diag(sigma))
    if name == "EW":
        return np.full(n, 1 / n)
    if name == "EVW":
        return (1 / vols) / (1 / vols).sum()
    model = risk.SampleCovariance(sigma)
    if name == "ERC":
        return np.array(list(risk_budgeting(model).weights.values()))
    goal = {"MV": objective.MinimizeRisk(), "MDP": objective.MaximizeDiversification()}[name]
    return np.array(list(optimize(model, goal, LONG_ONLY).weights.values()))


def exact(sigma: Array, name: str) -> Array:
    """MV or MDP without MOSEK, to machine precision.

    Both minimise ``w' Sigma w / 2 - t'w`` over ``w >= 0`` up to scale, with ``t = 1`` or
    ``t = sigma``: a non-negative least squares problem on the Cholesky factor.
    """
    target = np.ones(len(sigma)) if name == "MV" else np.sqrt(np.diag(sigma))
    lower = np.linalg.cholesky(sigma)
    w, _ = nnls(lower.T, np.linalg.solve(lower, target))
    return w / w.sum()


def vol(sigma: Array, w: Array) -> float:
    """Portfolio volatility."""
    return float(np.sqrt(w @ sigma @ w))


def dr(sigma: Array, w: Array) -> float:
    """Diversification ratio."""
    return float(w @ np.sqrt(np.diag(sigma))) / vol(sigma, w)


def spectrum(sigma: Array, w: Array) -> Array:
    """Correlation of the portfolio with every asset."""
    return sigma @ w / (vol(sigma, w) * np.sqrt(np.diag(sigma)))


def random_covariance(rng: np.random.Generator, n: int) -> Array:
    """A covariance with a market factor, so correlations look like equities'."""
    x = rng.standard_normal((4 * n, n)) + rng.standard_normal((4 * n, 1)) * rng.uniform(0.2, 1.2, n)
    return covariance(rng.uniform(0.1, 0.5, n), np.corrcoef(x.T))


def paper_2008() -> None:
    """Examples 1 and 2, and the unconstrained closed form."""
    print("\nChoueifaty and Coignard (2008)")
    for rho in (-0.5, 0.0, 0.5, 0.9):
        w = solve(covariance([0.15, 0.30], [[1, rho], [rho, 1]]), "MDP")
        close(f"example 1, correlation {rho}", 100 * w, [66.6, 33.3], 0.07)
    w = solve(np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]]), "MDP")
    close("example 2", 100 * w, [25.7, 25.7, 48.6], 0.05)
    rng = np.random.default_rng(0)
    sigma = random_covariance(rng, 8)
    vols = np.sqrt(np.diag(sigma))
    model = risk.SampleCovariance(sigma)
    bounds = [constraint.FullyInvested(), constraint.PositionBounds(-50.0, 50.0)]
    got = np.array(list(optimize(model, objective.MaximizeDiversification(), bounds).weights.values()))
    closed = np.linalg.solve(sigma, vols)
    closed /= closed.sum()
    check("eq. 4: long-short MDP is C^-1 1 / sigma", np.allclose(got, closed, atol=1e-5))
    check("eq. 6: equal correlation with every asset", np.ptp(spectrum(sigma, closed)) < 1e-10)
    p = rng.dirichlet(np.ones(8))
    corr = p @ sigma @ closed / vol(sigma, p) / vol(sigma, closed)
    check("eq. 8: corr(P, M) = D(P) / D(M)", abs(corr - dr(sigma, p) / dr(sigma, closed)) < 1e-10)


def paper_2013() -> None:
    """Tables 1 to 5 and the properties of sections 2 and 3."""
    print("\nChoueifaty, Froidure and Reynier (2013)")
    names = ["EW", "ERC", "MV", "MDP"]
    base = covariance([0.2, 0.1], [[1, 0.5], [0.5, 1]])
    # Exposure of each new asset to the original A and B.
    universes = {
        "base": np.eye(2),
        "duplication": np.array([[1, 0], [1, 0], [0, 1.0]]),
        "leverage": np.array([[0.25, 0], [0, 1.0]]),
        "polico": np.array([[1, 0], [0, 1], [0.5, 0.25]]),
    }
    weights = {
        "base": [[50, 50], [33, 67], [0, 100], [33, 67]],
        "duplication": [[33, 33, 33], [23, 23, 54], [0, 0, 100], [17, 17, 67]],
        "leverage": [[50, 50], [67, 33], [100, 0], [67, 33]],
        "polico": [[33, 33, 33], [21, 46, 34], [0, 69, 31], [33, 67, 0]],
    }
    original = {
        "duplication": [[67, 33], [46, 54], [0, 100], [33, 67]],
        "leverage": [[20, 80], [33, 67], [100, 0], [33, 67]],
        "polico": [[55, 45], [41, 59], [17, 83], [33, 67]],
    }
    compliant = {
        "duplication": [False, False, True, True],
        "leverage": [False, True, False, True],
        "polico": [False, False, False, True],
    }
    contributions = [[71, 29], [50, 50], [0, 100], [50, 50]]
    reference = {}
    for i, name in enumerate(names):
        w = solve(base, name)
        reference[name] = w
        close(f"table 1 weights {name}", 100 * w, weights["base"][i], 0.5)
        close(f"table 1 risk contributions {name}", 100 * w * (base @ w) / (w @ base @ w), contributions[i], 0.5)
    for number, kind in ((2, "duplication"), (3, "leverage"), (4, "polico")):
        exposure = universes[kind]
        sigma = exposure @ base @ exposure.T
        for i, name in enumerate(names):
            w = solve(sigma, name)
            if kind == "duplication" and name == "MDP":  # singular: any split of A's weight is optimal
                w[:2] = w[:2].mean()
            close(f"table {number} weights {name}", 100 * w, weights[kind][i], 0.5)
            back = exposure.T @ w
            back /= back.sum()
            close(f"table {number} original assets {name}", 100 * back, original[kind][i], 0.5)
            same = np.allclose(back, reference[name], atol=1e-3)
            check(f"table 5 {kind} invariance {name}", same == compliant[kind][i], f"invariant: {same}")
    polico = universes["polico"] @ base @ universes["polico"].T
    vols = np.sqrt(np.diag(polico))
    close("section 4.5 polico volatility", 100 * vols[2], 11.46, 0.005)
    close("section 4.5 polico correlations", 100 * polico[:2, 2] / vols[:2] / vols[2], [98.2, 65.5], 0.05)

    rng = np.random.default_rng(1)
    gaps, inside, outside, second = [], [], [], []
    for _ in range(20):
        sigma = random_covariance(rng, 15)
        s = np.sqrt(np.diag(sigma))
        c = sigma / np.outer(s, s)
        w = rng.dirichlet(np.ones(15))
        x = w * s / (w @ s)
        cr = x @ x
        rho = (x @ c @ x - cr) / (1 - cr)
        gaps.append(abs(dr(sigma, w) - (rho * (1 - cr) + cr) ** -0.5))
        m = solve(sigma, "MDP")
        spec = spectrum(sigma, m)
        held = m > 1e-6
        inside.append(np.ptp(spec[held]))
        outside.append(spec[~held].min() - spec[held].max() if (~held).any() else 0.0)
        corr = w @ sigma @ m / vol(sigma, w) / vol(sigma, m)
        second.append(corr - dr(sigma, w) / dr(sigma, m))
    check("eq. 2.2: decomposition of the DR", max(gaps) < 1e-10)
    check("core property 1: held assets equally correlated", max(inside) < 1e-4, f"spread {max(inside):.1e}")
    check("core property 1: others more correlated", min(outside) > -1e-4)
    check("core property 2: corr >= DR ratio", min(second) > -1e-6)
    for n in (4, 7):
        check(
            f"section 2.3: DR^2 of {n} independent factors is {n}",
            abs(dr(np.eye(n), solve(np.eye(n), "EVW")) ** 2 - n) < 1e-9,
        )


def capped_mdp(sigma: Array, r: int) -> Array:
    """MDP with volatility-adjusted weights ``w_i sigma_i <= w' sigma / r`` (2019, section 5.2)."""
    vols = np.sqrt(np.diag(sigma))
    n = len(vols)
    rows = np.diag(vols) - np.outer(np.ones(n), vols) / r
    cap = constraint.LinearConstraints(rows / vols.mean(), upper=0.0)
    result = optimize(risk.SampleCovariance(sigma), objective.MaximizeDiversification(), [*LONG_ONLY, cap])
    return np.array(list(result.weights.values()))


def maximise_spectrum(sigma: Array, score: Callable[[Array], float], rng: np.random.Generator) -> float:
    """Best ``score(rho(w))`` over long-short ``w`` found by local search from many starts."""
    n = len(sigma)
    starts = [*rng.standard_normal((25, n)), *rng.dirichlet(np.ones(n), 25)]
    options = {"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-12}
    return max(
        -minimize(lambda w: -score(spectrum(sigma, w)), s, method="Nelder-Mead", options=options).fun for s in starts
    )


def paper_2019() -> None:
    """Equation 7.5, the matrices of example 4.9, and the propositions behind table 1."""
    print("\nFroidure, Jalalzai and Choueifaty (2019)")
    sigma = np.array([[1, -0.3, -0.4], [-0.3, 1, -0.5], [-0.4, -0.5, 1]])
    # The paper prints (0.31, 0.32, 0.36), which sums to 0.99. Sigma^-1 1 is proportional
    # to (1.80, 1.96, 2.08), so the middle weight is 0.336: 0.32 is a misprint for 0.34.
    by_hand = np.array([1.80, 1.96, 2.08]) / 5.84
    close("eq. 7.5 MDP (paper misprints 0.32 for 0.34)", solve(sigma, "MDP"), by_hand, 1e-4)
    close("eq. 7.5 MV", solve(sigma, "MV"), by_hand, 1e-4)

    s1 = np.array([[1, -0.4, -0.8], [-0.4, 1, 0.7], [-0.8, 0.7, 1]])
    s2 = np.array([[1, 0, -0.7, 0.2], [0, 1, -0.3, -0.6], [-0.7, -0.3, 1, 0.5], [0.2, -0.6, 0.5, 1]])
    rng = np.random.default_rng(2)
    for label, s in (("Sigma_1", s1), ("Sigma_2", s2)):
        low = np.linalg.eigvalsh(s)[0]
        check(f"example 4.9 {label} is positive definite", low > 0, f"smallest eigenvalue {low:.4f}")
        if low <= 0:
            continue
        for name, score in (
            ("EVW", np.mean),
            ("MDP", np.min),
            ("ERC", lambda r: np.log(r).sum() if (r > 0).all() else -1e3 + 1e2 * r.min()),
        ):
            w = exact(s, name) if name == "MDP" else solve(s, name)
            check(
                f"{label}: solver's {name} matches",
                np.allclose(solve(s, name), w, atol=5e-4),
                f"{np.abs(solve(s, name) - w).max():.0e}",
            )
            found = maximise_spectrum(s, score, rng)
            value = score(spectrum(s, w))
            check(
                f"table 1 {label}: {name} maximises its objective", value >= found - 1e-6, f"{value:.6f} vs {found:.6f}"
            )
        long_only = [solve(s, k) for k in ("EVW", "ERC", "MDP")]
        ratios = [dr(s, w) for w in long_only]
        check(
            f"eq. 5.7 {label}: DR(EVW) <= DR(ERC) <= DR(MDP)",
            ratios[0] <= ratios[1] <= ratios[2] + 1e-9,
            str(np.round(ratios, 4)),
        )

    worst = {"4.5": 1.0, "5.5": 0.0, "5.7": 0.0, "7.1": 1.0, "7.2": 1.0, "7.3": 0.0}
    n = 12
    for _ in range(6):
        s = random_covariance(rng, n)
        vols = np.sqrt(np.diag(s))
        evw, mv, mdp = solve(s, "EVW"), exact(s, "MV"), exact(s, "MDP")
        free = np.linalg.solve(s, vols)
        worst["5.5"] = max(worst["5.5"], abs((spectrum(s, mv) * vols).min() - vol(s, mv)) / vol(s, mv))
        corr = mdp @ s @ free / vol(s, mdp) / vol(s, free)
        worst["7.3"] = max(worst["7.3"], abs(dr(s, mdp) - dr(s, free) * corr))
        for r in (2, 4, 8, n):
            w = capped_mdp(s, r)
            spec = spectrum(s, w)
            worst["5.7"] = max(worst["5.7"], abs(np.sort(spec)[:r].mean() - 1 / dr(s, w)))
            worst["4.5"] = min(worst["4.5"], dr(s, w) - dr(s, evw) / (w @ s @ evw / vol(s, w) / vol(s, evw)))
            x = w * vols / (w @ vols)
            full, empty = x > 1 / r - 1e-5, x < 1e-5
            middle = ~full & ~empty
            for a, b in ((empty, middle), (middle, full), (empty, full)):
                if a.any() and b.any():
                    worst["7.1"] = min(worst["7.1"], spec[a].min() - spec[b].max())
            for _ in range(20):
                y = rng.dirichlet(np.ones(n))
                y = y if y.max() <= 1 / r else np.full(n, 1 / n)
                p = y / vols
                corr = p @ s @ w / vol(s, p) / vol(s, w)
                worst["7.2"] = min(worst["7.2"], corr * dr(s, w) - dr(s, p))
    check("prop. 4.5: DR(w) >= DR(EVW) / corr(w, EVW) for capped MDPs", worst["4.5"] > -1e-5)
    check("prop. 5.5: min marginal risk of the MV is its volatility", worst["5.5"] < 1e-5)
    check("prop. 5.7: mean of the r lowest correlations is 1 / DR", worst["5.7"] < 1e-4, f"gap {worst['5.7']:.1e}")
    check("prop. 7.1: first core property of the capped MDP", worst["7.1"] > -1e-3, f"slack {worst['7.1']:.1e}")
    check("prop. 7.2: second core property of the capped MDP", worst["7.2"] > -1e-5)
    check("prop. 7.3: DR(w) = DR(free MDP) * corr", worst["7.3"] < 1e-9)


def dashboard_2022() -> None:
    """Figures 1 and 2: three stocks, before and after stock C's volatility falls."""
    print("\nTOBAM dashboard, November 2022")
    corr = [[1, 0.25, 0.75], [0.25, 1, 0.75], [0.75, 0.75, 1]]
    printed = {
        (0.2, "MDP"): ([50, 50, 0], 15.8, 1.60),
        (0.2, "MV"): ([50, 50, 0], 15.8, 1.60),
        (0.15, "MDP"): ([50, 50, 0], 15.8, 1.60),
        (0.15, "MV"): ([0, 0, 100], 15.0, 1.00),
    }
    for (c_vol, name), (w_printed, vol_printed, dr2_printed) in printed.items():
        sigma = covariance([0.2, 0.2, c_vol], corr)
        w = solve(sigma, name)
        figure = 1 if c_vol == 0.2 else 2
        close(f"figure {figure} weights {name}", 100 * w, w_printed, 0.5)
        close(f"figure {figure} volatility {name}", 100 * vol(sigma, w), vol_printed, 0.05)
        close(f"figure {figure} DR^2 {name}", dr(sigma, w) ** 2, dr2_printed, 0.005)


if __name__ == "__main__":
    paper_2008()
    paper_2013()
    paper_2019()
    dashboard_2022()
    failed = [name for name, ok, _ in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks hold")
    for name in failed:
        print("  FAIL", name)
