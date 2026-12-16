# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x (weights SHA-256 `29193050…3c9590`) | yes |

## What is in scope

- The scripts in this repository (`evaluate.py`, `train.py`, `prepare_*.py`, `examples/`).
- The published weights: tampering, a mismatch with the SHA-256 in [`CHANGELOG.md`](CHANGELOG.md), or a file on Hugging Face that is not `safetensors`.
- Model behaviour with a security impact, for example audio crafted to flip the gender or age prediction in an automated pipeline.

The weights are in `safetensors` format, which does not execute code when loaded. No `trust_remote_code` is needed: the model class is plain Python in the model card and in [`vmodel.py`](vmodel.py).

## How to report

Please do **not** open a public issue for a vulnerability. Use GitHub private vulnerability reporting:
[Security → Report a vulnerability](https://github.com/arsentev-ai/wav2vec2-large-robust-alternative-age-gender/security/advisories/new).

Include what you ran, what happened and, if possible, a minimal input. Reports are handled privately until a fix is out. Fixes are released as a new patch version and listed in [`CHANGELOG.md`](CHANGELOG.md).

Ordinary prediction mistakes are not security issues: please report them with the [bug report](https://github.com/arsentev-ai/wav2vec2-large-robust-alternative-age-gender/issues/new?template=bug_report.yml) template.
