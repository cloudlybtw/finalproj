# ROBT407 final project: does head dropout help a small CNN on Fashion-MNIST?

Team: Aman Kalbiat, Daniyar Kabirov, Zhassulan Permegali — ROBT407 Machine Learning with Applications, Fall 2026, Nazarbayev University.

We compare a validation-tuned logistic-regression baseline with a small PyTorch CNN, then test one
controlled change: dropout (p = 0.30) in the CNN's classification head. Both CNN variants share initial
weights, minibatch order, optimizer and budget for three seeds, and the prediction was recorded in the
notebook before training.

## Results at a glance (official test set, 10,000 images)

| Model | Test macro-F1 (mean ± SD, 3 seeds) | Selected epochs |
|---|---|---|
| Logistic regression (C = 0.01) | 84.41% | – |
| CNN | 91.15 ± 0.24% | 15, 19, 12 |
| CNN + head dropout (p = 0.30) | 91.32 ± 0.05% | 26, 19, 27 |

Applying the decision rules recorded before training (`results/hypothesis_verdict.json`):

* **H1a supported.** Trained for 30 epochs the plain CNN overfits: validation loss bottoms out at epochs
  12, 9 and 12 and then rises, and the evaluation-mode train-subset − validation macro-F1 gap reaches 7.4 pp.
* **H1b supported.** Dropout narrows that gap in every seed pair (5.7 pp at epoch 30).
* **H2 directionally supported, seeds disagree.** Dropout − plain test macro-F1: +0.17, −0.03, +0.36 pp
  (mean +0.165 pp). Paired bootstrap 95% interval −0.10 to +0.43 pp; McNemar p = 0.47, 1.00, 0.11. The gain
  is within test-sampling noise.
* **Post-hoc checks (validation data only, after the test run; rules saved first).** Extending all six runs
  to 50 epochs moves one checkpoint and gains at most 0.06 pp, so 30 epochs was not binding; 0.001 was the best
  of three learning rates (0.0003, 0.001, 0.003) for both variants. At 0.003, where the plain CNN overfits by
  epoch 5, dropout's validation advantage grows to +0.42 pp with every seed positive — dropout helps more when
  overfitting is faster. See `notebooks/post_hoc_checks.executed.ipynb`.

Shirts are the hardest class for every model (CNN F1 ≈ 74%), confused mainly with T-shirts, coats and
pullovers.

## Study history: pilot, then protocol v2

A first protocol trained for 12 epochs. Its validation curves showed the budget was binding (every
plain-CNN checkpoint was the last epoch; validation loss still falling in 5 of 6 runs), so the test of an
overfitting remedy was weak. Protocol v2 trains for 30 epochs, measures overfitting like-for-like in
evaluation mode, searches the baseline over a wider grid, and adds test-sampling uncertainty. The pilot is
archived unchanged in `pilot/` (see `pilot/README.md`); its test scores were known when v2 was written, so
the official test set is used twice. This is disclosed in the notebook, the report and
`results/frozen_protocol.json`. Seeds and random-number use are unchanged, so epochs 1–12 of every v2 run
replay the pilot exactly (`results/pilot_comparison.json`).

## Reproduce

Tested with Python 3.14.2 on macOS (Apple M4, CPU only). Exact package versions are in `requirements.txt`;
hardware and versions of the recorded run are in `results/environment.json`. Other platforms may need a
compatible PyTorch build, and floating-point results can differ across hardware and library versions.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_data.py                 # original IDX files, MD5-checked
.venv/bin/python scripts/run_notebook.py --mode train     # about 20 minutes on a laptop CPU
```

`--mode train` executes `notebooks/fashion_mnist.ipynb` in a fresh kernel and saves
`notebooks/fashion_mnist.executed.ipynb`. It audits the data, fits the seven baseline candidates and the six
CNNs, freezes the procedure (SHA-256 of configuration, split, checkpoints and `src/`), scores the official
test set once, applies the pre-registered decision rules and draws the figures. It overwrites `results/`,
`checkpoints/` and `figures/`; keep a copy of the delivered files if you want to compare.

Quick checks without retraining:

```sh
.venv/bin/python scripts/verify_package.py                  # right after unzipping (checks the manifest)
.venv/bin/python scripts/run_notebook.py --mode verify      # fresh-kernel replay of the saved evidence
```

`verify` mode reloads every checkpoint and confirms its predictions on all 10,000 test images, recomputes
every metric and regenerates the tables and figures. It does not retrain.

The hashes in `results/archive_reproduction.json` describe the files used in the recorded retraining run.
The notebook verification records also give the hashes of the edited notebook copies. To check the current
release files, run `scripts/verify_package.py` from an extracted copy of the ZIP.

Post-hoc robustness checks (validation data only, run after the test evaluation; decision rules saved in
`results/post_hoc/plan.json` before the runs):

```sh
.venv/bin/python scripts/post_hoc_checks.py --experiment budget          # 6 runs x 50 epochs
.venv/bin/python scripts/post_hoc_checks.py --experiment learning_rate   # 12 runs at 0.0003 and 0.003
.venv/bin/python scripts/post_hoc_checks.py --summarize                  # tables + figures/post_hoc_checks.*
.venv/bin/python scripts/make_post_hoc_notebook.py && .venv/bin/python scripts/run_notebook.py --mode post_hoc
```

Each run trains in a sandbox copy under `tmp/post_hoc/`, so the frozen configuration, split, checkpoints and
results are never rewritten, and no model predicts the test set.

## Data and split

Fashion-MNIST, original 2017 IDX release by Han Xiao, Kashif Rasul and Roland Vollgraf
(<https://github.com/zalandoresearch/fashion-mnist>, <https://arxiv.org/abs/1708.07747>). `src/data.py`
downloads the four files over verified HTTPS and checks the authors' MD5 values; raw data are not included
in the ZIP. The official 10,000-image test set is kept intact. The inclusion policy (fixed before any model
comparison) removes development images whose exact pixels appear in test, removes conflicting-label
duplicate groups and keeps one image per exact duplicate; the audit found none, so all 60,000 development
images are split 80/20, stratified, with seed 407. A stratified 12,000-image subset of the training
partition is also scored in evaluation mode after every epoch, purely to measure training fit. Indices:
`results/split_indices.npz`; audit, label mapping and class counts: `results/data_audit.json`.

## Protocol v2

* **Baseline:** scikit-learn `Pipeline` (global pixel standardizer fitted on training images → multinomial
  L2 logistic regression), C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1} chosen by validation macro-F1.
* **CNN:** 2 × (3×3 convolution, ReLU, 2×2 max pool) → linear 1,568→64 → ReLU → dropout p → linear 64→10;
  105,866 parameters. Only p changes (0 vs 0.30).
* **Training:** Adam (learning rate 0.001), batch 128, 30 epochs, no weight decay or augmentation; seeds
  11/22/33 with paired initial weights and a dedicated shuffle generator; keep the epoch with the highest
  validation macro-F1 (earliest on ties).
* **Evaluation:** macro-F1 (primary), accuracy and balanced accuracy on the official test set; paired
  differences per seed, exact McNemar tests and a paired bootstrap over test images.

## Files

- `notebooks/` — source notebook (pre-registration in sections 1–2), executed and verified copies, and
  `post_hoc_checks.executed.ipynb` (validation-only robustness checks).
- `src/data.py`, `src/study.py` — data audit/split, model, training, freeze, evaluation, verification.
- `src/analysis.py` — statistics and the coded decision rules (hashed before the test evaluation).
- `scripts/make_figures.py`, `build_report_tables.py`, `build_report_figures.py`, `build_slides.py` —
  presentation from saved results only.
- `results/` — every number: `comparison.csv`, `summary.csv`, `matched_seed_deltas.csv`, `bootstrap.json`,
  `training_diagnostics.csv`, `hypothesis_verdict.json`, `pilot_comparison.json`, histories, confusion
  matrices, `frozen_protocol.json`, `test_predictions.npz`; `results/post_hoc/` holds the post-hoc plan,
  histories, logs and summaries.
- `scripts/post_hoc_checks.py`, `make_post_hoc_notebook.py` — the validation-only robustness checks.
- `checkpoints/` — the baseline pipeline and six PyTorch state dictionaries (load only from this project).
- `report/` — LaTeX source (unmodified IEEEtran class) and generated tables; `output/pdf/` — report and slides.
- `pilot/` — the archived 12-epoch study.

## Report and slides

```sh
.venv/bin/python scripts/build_report_tables.py
.venv/bin/python scripts/build_report_figures.py
python3 tools/setup_tectonic.py            # once; or use any TeX installation with IEEEtran
sh tools/compile_latex.sh report/report.tex output/pdf
.venv/bin/python scripts/build_slides.py
.venv/bin/python scripts/package_submission.py
```

The first LaTeX compilation downloads TeX support files. Toolchain provenance: `tools/LATEX_TOOLCHAIN.md`.

## Sources and credits

No pretrained model or external training data is used. The training loop follows the standard PyTorch
pattern (<https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html>); the baseline and
metrics use scikit-learn; dropout follows Srivastava et al., JMLR 15 (2014). See `docs/code_provenance.md`
for code and data sources.
