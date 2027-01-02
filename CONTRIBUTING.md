# Contributing to moFinOpt

Bug reports, ideas and pull requests are welcome. Everyone taking part follows the
[code of conduct](https://github.com/Jebel-Quant/moFinOpt/blob/main/CODE_OF_CONDUCT.md).

## Reporting bugs and asking for features

Open an [issue](https://github.com/Jebel-Quant/moFinOpt/issues). For a bug, include:

- the versions of `mofinopt`, MOSEK and Python
- a short script that reproduces it, with made-up data if yours is confidential
- what you expected, and the full error or the result you got instead

Never paste your MOSEK license file. Report security problems privately, as described in
[SECURITY.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/SECURITY.md).

## Making a change

For anything larger than a small fix, open an issue first so the approach can be agreed.
Then fork the repository, create a branch and set it up:

```bash
make install   # create .venv and install the dependencies
make fmt       # format and lint
make test      # run the tests
make all       # every gate CI runs
```

The solver tests need a [MOSEK license](https://www.mosek.com/products/academic-licenses/)
and are skipped without one. CI can't use the project's license for pull requests from
forks, so its test jobs fail there; a maintainer checks those changes separately.

## Requirements for a pull request

- **Tests:** new functionality must come with automated tests, and a bug fix with a test
  that fails without it. CI enforces 100% coverage.
- **Quality tests:** the files in `tests/quality/` and the checks in `make rhiza-test` ask,
  among other things, for a `>>>` example on every public name and limit the
  complexity of the code. A failure says what to change.
- **Public API:** `uvx griffe check mofinopt --search src` lists what changed since the newest
  release in a way that can break users' code. Say in the pull request why it has to.
- **Style:** the code follows [PEP 8](https://peps.python.org/pep-0008/), with the exceptions
  set in `ruff.toml`, and `make fmt` passes. Public modules, classes and functions
  have docstrings, and function arguments have type annotations.
- **Documentation:** user-visible changes are described in `docs/user-guide.md`, and in the
  README only if they change the overview.
- **Sign-off:** every commit is signed off with `git commit -s`. This certifies the
  [Developer Certificate of Origin](https://developercertificate.org/): that you have the
  right to submit the change under the project's license.
- **License header:** every Python file starts with the copyright and
  `SPDX-License-Identifier: MIT` lines. Copy them from any existing file.
- **Title:** it follows [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, ...), because it becomes the changelog entry.
- **Template files:** files listed in `.rhiza/template.lock` come from
  [rhiza](https://github.com/Jebel-Quant/rhiza) and are overwritten by the next sync.
  Propose changes to them there.

Contributions are released under the project's
[MIT license](https://github.com/Jebel-Quant/moFinOpt/blob/main/LICENSE).

## How changes are reviewed

Reviews happen in public, on the pull request. The maintainer reviews every contribution, and
anyone else is welcome to comment. A maintainer's own changes are reviewed by another
maintainer or contributor when one is available. Until then they are merged on passing CI.

The reviewer checks that:

- the change is worth having and fits the
  [roadmap](https://github.com/Jebel-Quant/moFinOpt/blob/main/ROADMAP.md)
- the formulation is correct, with a reference for the mathematics where it isn't obvious
- the tests would fail without the change, and compare results with an independent calculation
  or a published number where possible
- wrong inputs raise a clear error, and nothing in the
  [security design](https://jebel-quant.github.io/moFinOpt/security-design/) is weakened
- the public API follows the existing names and conventions, and breaking changes are marked
- the requirements above are met

A change is acceptable when CI passes, the reviewer has approved it and every question raised in
the review is settled. Automated reviews and AI assistance can help, but don't replace the
approval of a person.

## How the project is run

- [GOVERNANCE.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/GOVERNANCE.md): who decides what
- [ROADMAP.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/ROADMAP.md): what is planned
- [ACCESSIBILITY.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/ACCESSIBILITY.md): making the documentation work for everyone
- [Architecture](https://jebel-quant.github.io/moFinOpt/architecture/): how the code is organised
