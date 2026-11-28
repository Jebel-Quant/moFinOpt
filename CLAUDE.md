# CLAUDE.md

Guidance for Claude Code sessions in this repository.

pyMosek is a Pythonic interface to the MOSEK optimization solver. Python ≥ 3.11, managed with `uv`, built with `uv_build`.

## Commands

The Makefile is a thin shim over `rhiza-task`. Run `make help` for the full list. The main gates:

- `make install`: create `.venv` and sync dependencies
- `make fmt`: run the pre-commit hooks (ruff format + lint, etc.) over all files
- `make typecheck`: run ty and/or mypy
- `make docs-coverage`: check docstring coverage with interrogate
- `make deps`: run deptry for missing, unused or transitive dependencies
- `make security`: run the bandit scan
- `make license`: scan dependencies for copyleft licences
- `make test`: run the test suite
- `make rhiza-test`: run the rhiza repository checks (pyproject shape etc.)
- `make all`: run every gate, as CI does
- `make update`: sync the rhiza template into this repository

Run bare `make <target>`. Never call `.venv/bin/…` directly.

## Architecture

```
src/pymosek/      # the package (src layout)
  portfolio.py    # long-only Markowitz (risk-aversion objective)
  factor.py       # cash-neutral, vol-capped (<=10%), leverage-capped (<=5) portfolio under a factor model;
                  #   formulation="exposure" (y = B'w, default) | "direct" (L'B'w in the cone); build_model() needs no license
  _linalg.py      # psd_factor: PSD square root via eigh (shared)
tests/            # pytest suite (testpaths = tests)
docs/             # MkDocs sources; docs/index.md includes README.md
examples/         # compare_factor_formulations.py: size + timing of both factor formulations (needs a license)
```

## MOSEK license

- Locally, MOSEK reads `MOSEKLM_LICENSE_FILE` or `~/mosek/mosek.lic`. The `mosek_license` fixture in `tests/conftest.py` skips the solver tests when there's no license, and fails them when `CI` is set.
- On CI, `.github/actions/rhiza-setup/action.yml` (repo-owned, not synced) writes the `RHIZA_SETUP_CREDENTIALS` secret, which holds the full `mosek.lic` text, to a file and exports `MOSEKLM_LICENSE_FILE`. The template's CI runs it before every gate when the repo variable `RHIZA_SETUP_ENABLED=true` is set, but it writes the license **only** for the jobs that run tests (CI `test`/`lowest-deps`, BOOK `build`, WEEKLY `dep-compat-test`), keyed on workflow name plus job ID. If another job ever needs MOSEK, add it to the `case` list there. Fork PRs can't use it. There is deliberately no Dependabot copy of the secret, so Dependabot PRs fail CI until you review and merge them.
- Coverage (90% floor) only passes with a license, because without one the solver code never runs.

## Rhiza template split

This repo follows `jebel-quant/rhiza` (pinned in `.rhiza/template.yml`, profile `github-project`).

- **Rhiza-owned:** every path in the `files:` block of `.rhiza/template.lock`. That covers `Makefile`, `ruff.toml`, `pytest.ini`, `.pre-commit-config.yaml`, `.gitignore`, `.python-version`, `cliff.toml`, `.github/**`, `docs/index.md`, `docs/mkdocs-base.yml`, `docs/development/rhiza.md` and `tests/test_rhiza_packaging.py`. The next `/rhiza:update` overwrites them. Gaps or bugs in these files get fixed upstream in the template, not here.
- **Locally owned:** `src/`, `tests/` (apart from the synced file above), `pyproject.toml`, `uv.lock`, `README.md`, `CLAUDE.md`, `mkdocs.yml`, `LICENSE`.
- Repo-specific make targets go in `local.mk`. Never append them to `Makefile`.

## Conventions

- Tests live under `tests/`, named `test_*.py`. `pytest.ini` is strict (`--strict-markers --strict-config`) and needs pytest ≥ 9.1. Register custom markers in `tests/conftest.py` (`pytest_configure`), not in `pytest.ini`.
- Every public module, class and function needs a docstring, because interrogate gates docstring coverage.
- Give every dependency a lower bound (`uv add <pkg>` writes one).
- README code examples are ```` ```pycon ```` doctests with `>>>` prompts, since `make docs-examples` checks them.
