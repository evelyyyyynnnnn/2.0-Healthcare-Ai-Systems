# data/ — PyHealth / RHealth Extension

Pointers only. No manifest is committed; see below for where provenance is.

- `raw/` — never committed. Reproduce with the command in `docs/DATA.md`.
- `sample/` — small, clearly-labelled sample data for rendering only. Never
  cite a number computed from this folder.
- `manifests/` — empty. No manifest is committed for this project, and this
  project fetches nothing of its own.

### Where this project's provenance actually is

`icuflow` is scored on the cohort built by `2-icu-early-warning`, so the
file-level record for the underlying data is the `provenance` block in that
project's `results/latest-real.json`. This project's own results file records
the data source, the leakage comparison and the sample-size caveat, but no
hashes, because it reads no files directly.

Target scale: **Public registry download statistics**
