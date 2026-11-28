# pyMosek

A Pythonic interface to the MOSEK optimization solver.

[![Release](https://img.shields.io/github/v/release/Jebel-Quant/pyMosek?sort=semver)](https://github.com/Jebel-Quant/pyMosek/releases)

[![rhiza v1.14.2](https://img.shields.io/badge/rhiza-v1.14.2-blue)](https://github.com/jebel-quant/rhiza/releases/tag/v1.14.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python versions](https://img.shields.io/badge/Python-3.11 • 3.12 • 3.13 • 3.14-blue?logo=python)](https://www.python.org/)
[![CI](https://github.com/Jebel-Quant/pyMosek/actions/workflows/rhiza_ci.yml/badge.svg?event=push)](https://github.com/Jebel-Quant/pyMosek/actions/workflows/rhiza_ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg?logo=ruff)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![CodeFactor](https://www.codefactor.io/repository/github/Jebel-Quant/pyMosek/badge)](https://www.codefactor.io/repository/github/Jebel-Quant/pyMosek)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Jebel-Quant/pyMosek/badge)](https://scorecard.dev/viewer/?uri=github.com/Jebel-Quant/pyMosek)

## Installation

pyMosek requires Python 3.11 or newer. Install it from a clone with [uv](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/Jebel-Quant/pyMosek.git
cd pyMosek
make install
```

## Usage

`pymosek.long_only_markowitz(mean, covariance, risk_aversion=1.0)` returns fully
invested, long-only mean-variance weights. It maximises
`mean' w - (risk_aversion / 2) * w' covariance w` subject to `sum(w) = 1` and `w >= 0`,
solved as a conic program with MOSEK Fusion.

`pymosek.cash_neutral_factor_portfolio(mean, exposures, factor_covariance,
specific_variance, max_volatility=0.10, max_leverage=5.0)` maximises expected return
`mean' w` for a cash-neutral portfolio (`sum(w) = 0`) with gross leverage
`sum(|w|) <= max_leverage`. The risk is a hard constraint: the expected standard
deviation `sqrt(w' Σ w)` stays at or below `max_volatility`. Σ comes from a factor model,
`Σ = B F B' + diag(d)`. It is never formed. With `F = L L'`, the risk constraint is a
single quadratic cone, and `formulation` picks one of two equivalent ways to write it:

- `"exposure"` (default): factor exposures are a variable, `y = B' w`, and the cone is
  over `L' y` and `sqrt(d) * w`.
- `"direct"`: the cone is over `L' B' w` and `sqrt(d) * w`.

`examples/compare_factor_formulations.py` compares the two. With dense exposures they
are equivalent. With sparse exposures (industry dummies) `"exposure"` keeps the problem
far smaller: at n=5000, k=80 it has about 51k nonzeros against 435k, and solves in
0.10 s against 0.16 s.

MOSEK needs a license. Point `MOSEKLM_LICENSE_FILE` at your `mosek.lic`, or place the
file at `~/mosek/mosek.lic`. Without one, the solver tests are skipped locally. On CI
they fail.

## Development

Run `make help` to see all available targets:

```
 task              section         needs                  does
 book              Book            test benchmark stress  build the companion
                                   hypothesis-test        book
 book-nav          Book                                   check that every
                                                          mkdocs nav entry
                                                          resolves in the built
                                                          book
 marimo            Book            install                start the Marimo
                                                          editor
 marimo-validate   Book            install                check that every
                                                          Marimo notebook runs
 serve             Book            book                   build the book and
                                                          serve it on port 8000
 clean             Dev                                    remove build
                                                          artifacts and stale
                                                          local branches
 doctor            Dev                                    check local
                                                          prerequisites
 setup             Dev                                    run the repository's
                                                          own environment setup
                                                          hook
 failed-workflows  GitHub Helpers                         list recent failing
                                                          workflow runs
 latest-release    GitHub Helpers                         show information
                                                          about the latest
                                                          GitHub release
 view-issues       GitHub Helpers                         list open issues
 view-prs          GitHub Helpers                         list open pull
                                                          requests
 whoami            GitHub Helpers                         check github auth
                                                          status
 workflow-status   GitHub Helpers                         show recent runs for
                                                          the release workflow
 all               Python          fmt deps test          run every gate, as CI
                                   docs-coverage          does
                                   security license
                                   typecheck rhiza-test
 coverage          Python          install                measure coverage and
                                                          write
                                                          _tests/coverage.xml
 deps              Python          install                run deptry over the
                                                          contributed folders
 dist-check        Python          setup                  build the sdist and
                                                          wheel, and check
                                                          their version and
                                                          licence metadata
 docs-coverage     Python          install                check docstring
                                                          coverage with
                                                          interrogate
 install           Python          setup                  create the venv and
                                                          sync dependencies
 license           Python          install                scan for copyleft
                                                          licences
 security          Python          install                run the bandit
                                                          security scan
 test              Python          install                run all tests
 test-lowest       Python          install                run the tests against
                                                          the oldest
                                                          dependencies the
                                                          manifest allows
 typecheck         Python          install                run ty and/or mypy
                                                          (typechecker = ty |
                                                          mypy | both)
 docs-examples     Quality         install                check the fenced
                                                          examples in the docs
                                                          tree
 fmt               Quality                                run the pre-commit
                                                          hooks over all files
 complexity        Quality                                fail on a block above
                                                          the
                                                          cyclomatic-complexity
                                                          ceiling
 test-pyproject    Quality         install                run the
                                                          pyproject.toml
                                                          structure checks,
                                                          verbosely
 rhiza-test        Quality         install                run the rhiza
                                                          repository checks
 semgrep           Quality                                run the semgrep
                                                          static analysis rules
 todos             Quality                                list every TODO,
                                                          FIXME and HACK
                                                          comment
 update            Template                               sync the rhiza
                                                          template into this
                                                          repository
 benchmark         Testing extras  install                run the performance
                                                          benchmarks
 hypothesis-test   Testing extras  install                run the
                                                          property-based tests
 stress            Testing extras  install                run the stress and
                                                          load tests
```

## License

[MIT](LICENSE)
