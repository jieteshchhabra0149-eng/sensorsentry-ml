# Reproduction isolation review

The historical archive incorrectly defaulted benchmark output to its own
`results/` directory and allowed existing directories. Reproductions could
overwrite the original metrics and trained-model artifact. The original
renderer also ignored command-line report/output paths. In an isolated baseline
copy, the old benchmark reached a deliberately nonexistent input archive
despite `--out results` referring to an existing directory. The old renderer
ignored `--results selected --output fresh.png`, rewrote the baseline chart
(timestamp changed), and created no requested `fresh.png`.

The revision changes only output handling and reporting:
- default benchmark directory is `reproduced`; existing directories/files
  and symlinks are rejected before reading data. Directory creation remains
  exclusive at write time.
- renderer accepts explicit result and output paths, refuses overwrites with
  exclusive file creation, verifies the report's source/protocol digest fields
  and rejects missing/nonfinite/out-of-range plotted metrics. These checks do
  not authenticate all results or validate executable model artifacts.
- frozen protocol and the original metrics, chart, model remain exactly
  byte-for-byte unchanged. The model was never deserialized during review.

15 regression tests (8 existing, 7 new) pass. The real renderer CLI produced
a valid PNG from a selected copy of existing metrics. No new data download,
training, held-out scoring, model selection, or threshold change was performed.
The original negative transfer finding is unchanged.

Public release note: the private joblib model is intentionally excluded. The public integrity test checks the unchanged protocol, metrics and chart and asserts absence of the historical model.
