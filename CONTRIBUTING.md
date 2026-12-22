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
  that fails without it. CI enforces a 90% coverage floor.
- **Style:** the code follows [PEP 8](https://peps.python.org/pep-0008/), with the exceptions
  set in `ruff.toml`, and `make fmt` passes. Public modules, classes and functions
  have docstrings, and function arguments have type annotations.
- **Documentation:** user-visible changes are described in `docs/user-guide.md`, and in the
  README only if they change the overview.
- **Sign-off:** every commit is signed off with `git commit -s`. This certifies the
  [Developer Certificate of Origin](https://developercertificate.org/): that you have the
  right to submit the change under the project's license.
- **Title:** it follows [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, ...), because it becomes the changelog entry.
- **Template files:** files listed in `.rhiza/template.lock` come from
  [rhiza](https://github.com/Jebel-Quant/rhiza) and are overwritten by the next sync.
  Propose changes to them there.

Contributions are released under the project's
[MIT license](https://github.com/Jebel-Quant/moFinOpt/blob/main/LICENSE).

## How the project is run

- [GOVERNANCE.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/GOVERNANCE.md): who decides what
- [ROADMAP.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/ROADMAP.md): what is planned
- [Architecture](https://jebel-quant.github.io/moFinOpt/architecture/): how the code is organised
