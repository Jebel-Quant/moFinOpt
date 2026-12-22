# Security Policy

## Supported versions

Security fixes go into the latest release of `mofinopt`. Older releases are not patched:
upgrade with `pip install --upgrade mofinopt`. The
[changelog](https://github.com/Jebel-Quant/moFinOpt/blob/main/CHANGELOG.md) lists what changed.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Email
[thomas.schmelzer@gmail.com](mailto:thomas.schmelzer@gmail.com) instead, with:

- the affected version of `mofinopt`, and the Python and MOSEK versions
- a description of the problem and its impact
- the steps or a short script that reproduce it

## What happens next

1. The maintainer acknowledges your report within 14 days.
2. We confirm the problem, work out which versions it affects and agree on a disclosure date
   with you.
3. The fix is prepared in private and released. The aim is to fix confirmed vulnerabilities
   within 60 days.
4. The vulnerability is disclosed in a GitHub security advisory and in the release notes,
   with credit to you unless you prefer to stay anonymous.

Vulnerabilities in the MOSEK solver itself should be reported to
[MOSEK ApS](https://www.mosek.com/).

## Verifying a release

Releases are built by GitHub Actions and signed through [Sigstore](https://www.sigstore.dev/)
with short-lived keys, so there is no long-lived public key to download: the signature is tied
to this repository's release workflow. To check a file from PyPI, use the
[GitHub CLI](https://cli.github.com/):

```bash
pip download mofinopt --no-deps
gh attestation verify mofinopt-*.whl --repo Jebel-Quant/moFinOpt
```

or [pypi-attestations](https://pypi.org/project/pypi-attestations/), with the file name of the
release you want to check:

```bash
uvx pypi-attestations verify pypi \
    --repository https://github.com/Jebel-Quant/moFinOpt \
    pypi:mofinopt-0.5.0-py3-none-any.whl
```

## Rebuilding a release

The build is reproducible: the same source and the same version of
[uv](https://docs.astral.sh/uv/) give the same files, bit for bit. So you can check that a
package on PyPI was built from the source in this repository. For version 0.5.0:

```bash
# download the published wheel and see which uv version built it
pip download mofinopt==0.5.0 --no-deps --dest published
unzip -p published/mofinopt-0.5.0-py3-none-any.whl '*/WHEEL'   # Generator: uv 0.13.15

# build the same tag with that version
git clone --branch v0.5.0 https://github.com/Jebel-Quant/moFinOpt.git
(cd moFinOpt && uvx uv@0.13.15 build --out-dir ../rebuilt)

# compare the checksums
shasum -a 256 published/*.whl rebuilt/*.whl
```

The uv version matters, because uv writes it into the wheel. With another version the package
code is the same but the checksums differ. The source distribution can be compared in the same
way, with the `.tar.gz` file from [PyPI](https://pypi.org/project/mofinopt/#files).

## Security design

[Security design](https://jebel-quant.github.io/moFinOpt/security-design/) describes what the
library does and doesn't protect against.
