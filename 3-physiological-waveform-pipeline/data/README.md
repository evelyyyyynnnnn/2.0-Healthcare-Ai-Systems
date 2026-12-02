# data/ — Physiological Waveform Pipeline

Pointers only. No manifest is committed; see below for where provenance is.

- `raw/` — never committed. Reproduce with the command in `docs/DATA.md`.
- `sample/` — small, clearly-labelled sample data for rendering only. Never
  cite a number computed from this folder.
- `manifests/` — empty. No manifest is committed for this project.

### Where this project's provenance actually is

`results/latest-real.json` carries a `provenance` block with one record per
signal file: record id, channel, sample count, duration, SHA-256, source URL
and retrieval time, for all ten BIDMC records. The hash is the first 16 hex
characters of the SHA-256, not the full digest. The same block states that
BIDMC does not annotate artifact locations, which is why rejection precision
and recall are withheld rather than reported.

Target scale: **58,000+ waveform-hours**
