# Pilot study (protocol v1, 12 epochs) — archived, not the final result

This folder preserves the first, complete run of the study exactly as it was frozen and evaluated on
20 November 2026. The final study (protocol v2, repository root) revised the protocol because of the
validation evidence below. Nothing here was edited after the fact.

## What the pilot did

Same data, split (seed 407), normalization, architecture, optimizer (Adam, learning rate 0.001), batch size
(128), seeds (11, 22, 33) and single controlled change (head dropout p = 0 vs 0.30) as v2, but:

* a fixed **12-epoch** budget with the best-validation-macro-F1 checkpoint;
* training fit measured only **online** (changing weights, dropout active);
* logistic-regression C searched over **{0.01, 0.1, 1}** without a scikit-learn Pipeline.

## What it found (official test set)

| Model | Test macro-F1 (%) | Selected epochs |
|---|---|---|
| Logistic regression (C = 0.01) | 84.412 | – |
| CNN | 90.927 ± 0.017 | 12, 12, 12 |
| CNN + dropout | 90.706 ± 0.146 | 9, 12, 12 |

Paired dropout − CNN differences: −0.322, −0.073, −0.268 pp (mean −0.221 pp). Exact McNemar p-values per
seed: 0.084, 0.962, 0.333; the mean difference is smaller than the ≈0.29 pp binomial standard error of a
single accuracy on 10,000 images.

## Why the protocol was revised (validation evidence only)

* Every plain-CNN checkpoint was the final epoch, and 5 of 6 runs reached their minimum validation loss at
  epoch 12: the budget was binding and the plain CNN had barely begun to overfit, so the test of an
  overfitting remedy was weak.
* Validation macro-F1 was still rising (up to +1.2 pp between epochs 9 and 12).
* Online training metrics with dropout active cannot measure a like-for-like generalization gap.
* C = 0.01 was the edge of the baseline grid. A later validation-only check showed C = 0.003 and
  C = 0.001 score lower (85.515% and 84.879% vs 85.956% validation macro-F1); v2 searches seven values.

The pilot's test results were known when v2 was written, so v2 uses the official test set a second time.
This is disclosed in the v2 notebook, report and frozen protocol. Because v2 keeps the seeds and the
random-number use, epochs 1–12 of every v2 run replay these pilot histories exactly (checked in
`results/pilot_comparison.json`).

## Contents

* `results/` — every pilot CSV/JSON/NPZ, including test predictions and the frozen protocol.
* `checkpoints/`, `figures/`, `notebooks/`, `output/` (pilot report, slides, ZIP), `verification/`,
  `report_generated/`, `docs/`, `scripts/` — the pilot's remaining artifacts, for reference only.
* `assessment/` — the pilot's private self-assessment (not part of any submission).

Only `pilot/README.md` and `pilot/results/` are included in the v2 submission ZIP.
