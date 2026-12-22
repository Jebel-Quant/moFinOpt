# Security review, 22 December 2026

Prepared by Claude (AI) with static analysis tools and tests, then read, decided on and signed
by the maintainer, see the [sign-off](#sign-off). It checks moFinOpt against its
[security design](security-design.md). Finding 1 has a public advisory:
[GHSA-4mwh-xqwj-qw2h](https://github.com/Jebel-Quant/moFinOpt/security/advisories/GHSA-4mwh-xqwj-qw2h).

| Finding | Severity | Status on 22 December 2026 |
|---|---|---|
| 1. `to_fusion` mixes in other threads' data | medium | fixed in 0.6.0 ([#217](https://github.com/Jebel-Quant/moFinOpt/issues/217)) |
| 2. `data_module` unchecked | low | fixed in 0.6.0 ([#217](https://github.com/Jebel-Quant/moFinOpt/issues/217)) |
| 3. Security design page wrong about logs | low | fixed ([#218](https://github.com/Jebel-Quant/moFinOpt/issues/218)) |
| 4. tectonic without a checksum | low | fixed ([#219](https://github.com/Jebel-Quant/moFinOpt/issues/219)) |
| 5. Shared workflows pinned to a tag | low | fixed: tag rule in rhiza |
| 6. GitHub's security features off | information | fixed: switched on |
| 7. Invalid numbers reach MOSEK | information | fixed for expected returns and initial weights in 0.6.0 ([#213](https://github.com/Jebel-Quant/moFinOpt/issues/213)) |
| 8. `time_limit` applies to each solve | information | accepted, documented in [#224](https://github.com/Jebel-Quant/moFinOpt/issues/224) |
| 9. `FactorRiskModel` accepts NaN and infinite inputs | information | fixed on `main` ([#229](https://github.com/Jebel-Quant/moFinOpt/issues/229)), not released yet |

## Scope

- Reviewed: `main` at cf4fe94 (src/mofinopt, about 12,500 lines), the repo's own CI action, the
  workflow permissions, the dependencies and the git history. The latest release then was 0.5.0.
- After the fixes, only what they changed was checked again, not the whole review.
- Measured against: the requirements, threat model and trust boundaries in the
  [security design](security-design.md).
- Not reviewed: MOSEK and NumPy, rhiza's reusable workflows, the accounts on GitHub and PyPI.
  The whole source was scanned for risky patterns. Read in full: `_export.py`, `errors.py`,
  most of `_logging.py`. Read in part: `optimizer.py`, `factor.py`, `_stats.py`, `_ewma.py`.
  The remaining modules were not read line by line.

## Findings

### 1. `to_fusion` mixes in data from other threads (medium, in 0.5.0, fixed in 0.6.0)

`to_fusion` replaces functions of `mosek.fusion` for the whole process while it runs. A lock
keeps two exports apart, but not an export and an `optimize` call in another thread. Such a
call is recorded as if it belonged to the export.

Tested with one thread exporting and two others optimising a different problem:

| Setting | Exports | With the other problem's data | Other effects |
|---|---|---|---|
| Python's default thread switching | 7369 | 428 (6%) | 51 more exports differed, 1 failed |
| Very frequent switching (stress) | 2042 | 12 | 2020 exports failed, 68 `optimize` calls raised `RuntimeError` |

No `optimize` call returned wrong weights.

**Impact:** in a multi-threaded service that uses `to_fusion`, one user's exported script can
contain another user's limits, or describe a wrong model. Programs that use one thread, or
separate processes, or never call `to_fusion`, are not affected.

**Fixed in 0.6.0 ([#217](https://github.com/Jebel-Quant/moFinOpt/issues/217)):** only calls made by the exporting thread are recorded. After the fix,
about 13,800 exports with other threads running, 3,006 of them under stress, were all correct,
and no thread failed. A new test covers it.

**Workaround for 0.5.0:** run `to_fusion` in its own process, or hold one lock around it and
every other call that builds a Fusion model.

### 2. `data_module` is written into the script unchecked (low, fixed in 0.6.0)

`to_fusion(..., data_module=...)` puts the text into `from <data_module> import ...`. A value
with a line break added code to the script. The names in `data` were checked, this one was not.
It mattered only if an application passed on untrusted text and then ran the script.

**Fixed in 0.6.0 ([#217](https://github.com/Jebel-Quant/moFinOpt/issues/217)):** only dotted Python identifiers are accepted.

### 3. The security design page was wrong about logs (low, fixed)

The page said logs contain "sizes, timings and status, not results". Results are indeed not
logged. But at `DEBUG`, each applied constraint is logged with its settings, such as
`PositionBounds(lower=0, upper={'LBL1': 0.6789, ...})`, so asset names and limits appear.
Error messages for infeasible problems name them too.

**Fixed ([#218](https://github.com/Jebel-Quant/moFinOpt/issues/218)):** the page now says so. The logging is unchanged, because it is useful.

### 4. CI downloads tectonic without a checksum (low, fixed)

`.github/actions/rhiza-setup/action.yml` downloaded a binary, installed it with `sudo` and ran it
in the BOOK build without checking it. That job has the MOSEK license and may publish the docs site.

**Fixed ([#219](https://github.com/Jebel-Quant/moFinOpt/issues/219)):** the archive's SHA-256 is checked before unpacking.

### 5. Shared workflows are pinned to a tag (low, fixed)

The workflows call `jebel-quant/rhiza/...@v1.15.4` and pass it `GH_PAT` and the MOSEK license.
A tag can be moved, and no active ruleset protected rhiza's tags. moFinOpt's own `v*` tags are
protected.

**Fixed on 22 December 2026:** a rule in rhiza now stops anyone, admins included, from moving
or deleting a `v*` tag. An admin could still change the rule itself.

### 6. GitHub's security features were off (information, fixed)

Secret scanning, push protection, Dependabot alerts and private vulnerability reporting were
disabled for the repo. They are settings, not code.

**Fixed:** all four were switched on on 22 December 2026.

### 7. Invalid numbers can reach MOSEK (information, fixed in 0.6.0)

NaN or infinite values in expected returns or initial weights were refused by MOSEK, not by
moFinOpt. The result was an unclear error, not a wrong portfolio.

**Fixed in 0.6.0 ([#208](https://github.com/Jebel-Quant/moFinOpt/issues/208), [#213](https://github.com/Jebel-Quant/moFinOpt/issues/213)):** moFinOpt refuses them and names the argument and the asset.

### 8. `time_limit` applies to each solve (information, accepted)

Explaining an infeasible problem solves it again for each constraint that may be involved, so
one call can take several times `time_limit`. Services should limit the total time themselves.

### 9. `FactorRiskModel` accepts NaN and infinite inputs (information, fixed on `main`)

`exposures` could contain NaN or infinity, and the two variances infinity, without an error when
the model was created. In 16 test runs, MOSEK refused the problem whenever the risk model was
used. When it wasn't (maximum return without a risk limit), the weights were right and the
reported volatility was `nan` or `inf`.

**Fixed ([#229](https://github.com/Jebel-Quant/moFinOpt/issues/229)), after 0.6.0:** they are refused when the model is created.

## Checked without findings

| Question | Result |
|---|---|
| Does input data run as code? | No `eval`, `exec`, `compile`, `open`, deserialisation, subprocess or network modules. Six hostile asset names in `to_fusion` stayed string literals or comments |
| Are errors hidden? | One broad `except`, in `factor.py`: it frees the model and raises again |
| Can loops run forever? | The `while` loops found all have an exit; `chi2_quantile` answers at once up to the largest probability below 1 |
| Are violated solutions returned? | Refused above a violation of 1e-4 |
| Known vulnerabilities in dependencies? | None (pip-audit on the lock file) |
| Static analysis? | bandit: none. CodeQL: no open alerts |
| Secrets in the git history? | None found in 73,000 changed lines (common token formats, keys, MOSEK licenses) |
| Workflow permissions? | Read-only by default, write access per job. Other actions are pinned by hash |
| Release integrity? | Signatures verify, a changed file is refused, 0.5.0 and 0.6.0 rebuild bit for bit |

## Decisions by the reviewer

- **Expected use:** one user per process. Services with several users are not supported, and
  `docs/security-design.md` says so ([#224](https://github.com/Jebel-Quant/moFinOpt/issues/224)).
- **What needs protecting:** complete once the MOSEK license (the file and the CI secret) is added ([#224](https://github.com/Jebel-Quant/moFinOpt/issues/224)).
- **Finding 5:** fix, done.
- **Finding 6:** fix, done.
- **Finding 8:** accept and document ([#224](https://github.com/Jebel-Quant/moFinOpt/issues/224)).
- **`_export.py`:** the way names and values are written into the script is safe enough, the
  checks of `data` and `data_module` are strict enough, and patching Fusion for the whole
  process during an export is acceptable.

## Sign-off

I have read this review and the parts of `src/mofinopt/_export.py` it refers to, and I agree
with the findings and decisions above.

- **Reviewed by:** Thomas Schmelzer
- **Date:** 22 December 2026
- **Conclusion:** moFinOpt meets its security requirements for its expected use, one user per
  process. No findings are open.
