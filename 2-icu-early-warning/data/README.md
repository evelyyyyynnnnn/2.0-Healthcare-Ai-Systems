# data/ — ICU Early-Warning Models

Pointers only. No manifest is committed; see below for where provenance is.

- `raw/` — never committed. Reproduce with the command in `docs/DATA.md`.
- `sample/` — small, clearly-labelled sample data for rendering only. Never
  cite a number computed from this folder.
- `manifests/` — empty. No manifest is committed for this project.

### Where this project's provenance actually is

`results/latest-real.json` carries a `provenance` block with a per-file record
for each of the five MIMIC-IV demo files read — SHA-256, byte count and
retrieval time — alongside the cohort counts and the flag marking this a
demonstration rather than a study. Two limits worth stating: the hash is the
first 16 hex characters of the SHA-256, not the full digest, and the files are
identified by path within the demo release rather than by URL.

Target scale: **12,000+ ICU patients (MIMIC-IV / eICU)**
