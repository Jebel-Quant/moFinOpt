# Security design

What you can and can't expect from moFinOpt in terms of security, and why we believe it
holds. To report a vulnerability, see
[SECURITY.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/SECURITY.md).

## What moFinOpt promises

moFinOpt is a library that runs inside your Python process with your permissions. It:

- opens no network connections of its own. MOSEK may contact a license server if your
  license is configured to use one
- reads and writes no files of its own. MOSEK reads its license file
- never evaluates input data as code
- doesn't write weights, returns or risk figures to its logs
- rejects malformed input with an error, and doesn't return a solution that violates its
  constraints by more than a small tolerance

## What it doesn't promise

- **No sandbox.** Functions passed to `constraint.Custom` and `objective.Custom` are your
  code and run with your permissions. Never take them from someone you don't trust.
- **No resource limits by default.** Large or integer problems can use a lot of time and
  memory. Set `time_limit=` and limit the problem size if others choose the inputs.
- **No judgement of your data.** Plausible but wrong inputs give wrong portfolios.
- **No access control.** Deciding who may run an optimisation or see its result is up to
  your application.
- **No guarantee for MOSEK**, which is closed-source native code from another supplier.

## Threat model

What needs protecting is the process moFinOpt runs in, the confidentiality of positions and
estimates, the integrity of the results, and the package you install.

| Threat | Countermeasure |
|---|---|
| Crafted input data runs code | Inputs are numbers and labels. The library has no `eval`, `exec`, deserialisation or subprocess calls. Scripts made by `to_fusion` quote labels as string literals |
| Malformed input gives a wrong result without warning | Arguments are checked for shape, sign, labels and finite values where they are used, and MOSEK refuses invalid numbers that remain. Solutions are checked against their constraints |
| Confidential figures leak | Logs contain sizes, timings and status, not results. MOSEK's own log is attached only when its logger is set to `DEBUG` |
| Someone tampers with a release | Releases are built in GitHub Actions and published with signed provenance that [you can verify](https://github.com/Jebel-Quant/moFinOpt/blob/main/SECURITY.md#verifying-a-release) |
| A dependency is vulnerable or replaced | Two runtime dependencies. The development lock file records hashes, Dependabot proposes updates and OpenSSF Scorecard checks for known vulnerabilities |
| A malicious change is merged | Changes to `main` need a pull request and passing CI. The organisation requires two-factor authentication |

## Trust boundaries

1. **Your application and moFinOpt.** Data crossing this boundary is validated. `Custom`
   functions cross it as trusted code.
2. **moFinOpt and MOSEK.** The model goes to native code in the same process. What comes
   back is checked before it is returned.
3. **The source and your installation.** Provenance signatures link the package on PyPI to
   the workflow in this repository that built it.

## Secure design principles

- **Economy of mechanism:** a pure Python library with two dependencies, no service, no
  state on disk.
- **Fail-safe defaults:** errors are raised, never swallowed. A solution without proof of
  optimality is returned only if you ask for it with `accept_feasible=True`.
- **Complete mediation:** inputs are validated when an object is created or used, whichever
  function they arrive through.
- **Least privilege:** the library asks for no permissions, and CI jobs get only the
  permissions they need.
- **Open design:** nothing depends on keeping the source or the design secret.

## Common weaknesses

| Weakness | How it is countered |
|---|---|
| Code injection, unsafe deserialisation | not used, and bandit and CodeQL look for them in CI |
| Memory errors | moFinOpt is written in Python. NumPy and MOSEK are native code from other suppliers |
| Improper input validation | checks in constructors, with tests for rejected input |
| Hardcoded credentials | a hook looks for secrets before each commit and in CI |
| Vulnerable components | see the threat table above |
