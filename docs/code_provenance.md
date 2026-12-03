# Code and data provenance

The implementation, and drafts of the report, slides and video script, were prepared with AI
assistance (Anthropic's Claude). It uses standard
library components only: no pretrained weights, no external training examples, and no tutorial notebook or
third-party training script copied wholesale.

- **Dataset:** H. Xiao, K. Rasul and R. Vollgraf, Fashion-MNIST (2017), arXiv:1708.07747. The local IDX
  reader (`src/data.py`) implements the published binary format and checks the authors' file MD5 values.
  Source: https://github.com/zalandoresearch/fashion-mnist
- **Training loop pattern:** PyTorch *Learn the Basics — Optimizing Model Parameters*
  (zero-grad, forward, cross-entropy, backward, optimizer step).
  https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
- **Baseline and metrics:** scikit-learn `Pipeline`, `LogisticRegression` and metrics APIs.
  https://scikit-learn.org/stable/modules/compose.html
- **Dropout:** N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, JMLR 15 (2014),
  pp. 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
- **Paired comparisons:** exact McNemar test (Q. McNemar, Psychometrika 12(2), 1947) via
  `scipy.stats.binomtest`; percentile bootstrap (B. Efron and R. Tibshirani, *An Introduction to the
  Bootstrap*, 1993), implemented in `src/analysis.py`.
- **LaTeX:** unmodified IEEEtran class v1.8b from CTAN; its licence header remains in `report/IEEEtran.cls`.
  Compiler provenance: `tools/LATEX_TOOLCHAIN.md`.

## Study history

The first protocol (12 epochs) is preserved unchanged in `pilot/` with its own README. The final protocol
(30 epochs, evaluation-mode training-fit monitor, seven-value baseline grid, paired bootstrap) was written
into the notebook before its training run; a 4-epoch end-to-end smoke test in a throwaway copy checked the
code beforehand, and its outputs were discarded without informing any setting.

## Post-hoc robustness checks

After the protocol-v2 test evaluation, `scripts/post_hoc_checks.py` ran two validation-only checks: all
six CNN runs extended to 50 epochs, and both variants retrained at learning rates 0.0003 and 0.003. Its
decision rules were saved to `results/post_hoc/plan.json` before the first run. The runs train in sandbox
copies under `tmp/post_hoc/`, so no frozen file is rewritten and no model predicts the test set. The same
script re-analyses the archived pilot's saved files under the v2 rules. `notebooks/post_hoc_checks.ipynb`
displays and re-verifies the results.
