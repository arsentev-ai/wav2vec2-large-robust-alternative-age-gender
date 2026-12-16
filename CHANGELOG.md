# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-17

First release.

### Added
- Model weights (`model.safetensors`, float32, 317M parameters), fine-tuned from facebook/wav2vec2-large-robust
  on Common Voice 17.0 English. SHA-256: `291930506539f72e4a89bdda722113ae702d5f246eb19b61d4db33feb93c9590`.
- Same architecture and output format as audeering/wav2vec2-large-robust-24-ft-age-gender (drop-in replacement).
- Evaluation on Common Voice 17 EN test, VCTK and LibriSpeech against both audeering models; all numbers in `results.json`.
- `evaluate.py`, `prepare_eval_sets.py`, `prepare_common_voice.py`, `train.py`, `vmodel.py`.
- `examples/quickstart.py`, model card, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, issue templates.
