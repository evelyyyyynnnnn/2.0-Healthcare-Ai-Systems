# data/ — Clinical Empathy Analysis

Pointers only. No manifest is committed; see below for where provenance is.

- `raw/` — never committed. Reproduce with the command in `docs/DATA.md`.
- `sample/` — small, clearly-labelled sample data for rendering only. Never
  cite a number computed from this folder.
- `manifests/` — empty. No manifest is committed for this project.

### Where this project's provenance actually is

`results/latest-real.json` carries a `provenance` block naming the corpus
(MTS-Dialog), the number of transcripts read and the number skipped, and the
reason validity is withheld. It records **no file-level hashes**, so this
project is the weakest of the four on reproducibility: a reader can see which
dataset and how many records, but cannot confirm they have the same bytes.

Target scale: **Real labelled consultation corpus (scale to be stated)**
