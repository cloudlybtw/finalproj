"""Write notebooks/post_hoc_checks.ipynb: the validation-only robustness checks, shown from saved runs.

The training itself is done by scripts/post_hoc_checks.py (logs in results/post_hoc/*.log). This
notebook recomputes every summary from the saved histories, checks it against the saved tables,
applies the decision rules recorded in results/post_hoc/plan.json and draws the figure.

    python scripts/make_post_hoc_notebook.py
    python scripts/run_notebook.py --mode post_hoc
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbformat.v4.new_code_cell(text.strip()))


md('''
# Post-hoc robustness checks (validation data only)

**Team:** Aman Kalbiat, Daniyar Kabirov, Zhassulan Permegali (ROBT407, Fall 2026, Nazarbayev University).

These checks were run **after** the frozen protocol-v2 test evaluation, to answer questions a reader may ask
of two prescribed settings. They use the training and validation partitions only: no model is evaluated on
the test set, and the frozen configuration, split, checkpoints and results are never rewritten (each run
trains in a sandbox copy under `tmp/post_hoc/` whose configuration differs only in the setting being checked).

1. **Training budget.** Was 30 epochs still limiting either variant? All six CNN runs are repeated for 50
   epochs with the same seeds. Training is deterministic, so epochs 1–30 should replay the frozen histories.
2. **Learning rate.** Does the comparison depend on the prescribed Adam learning rate 0.001? Both variants
   are retrained for 30 epochs at 0.0003 and 0.003 with the same seeds.
3. **The archived pilot under the v2 rules.** Would the v2 budget flag, which reads validation data only,
   have flagged the 12-epoch pilot? How uncertain was the pilot's test difference (from its saved predictions)?

The decision rules were written to `results/post_hoc/plan.json`, with a timestamp, before the first run.
To retrain: `python scripts/post_hoc_checks.py --experiment budget` and `--experiment learning_rate`
(about 30 and 35 minutes on a laptop CPU), then `--summarize`.
''')

code('''
from pathlib import Path
import hashlib
import json
import runpy

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
checks = runpy.run_path(str(ROOT / 'scripts/post_hoc_checks.py'))  # loads functions; trains nothing
plan = json.loads((ROOT / 'results/post_hoc/plan.json').read_text())
print(json.dumps(plan, indent=2))

# The frozen study is untouched: every hash recorded before the test evaluation still matches.
frozen = json.loads((ROOT / 'results/frozen_protocol.json').read_text())
intact = all(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest
             for rel, digest in frozen['sha256'].items())
print('Frozen configuration, split, checkpoints and source intact:', intact)
assert intact
for tag in ['budget_e50', 'lr_0.0003', 'lr_0.003']:
    runs = pd.DataFrame(json.loads((ROOT / f'results/post_hoc/{tag}/runs.json').read_text()))
    print(f'{tag}: {len(runs)} runs completed')
# Timing note: both check processes were suspended (SIGSTOP) for about 2.5 days and then resumed; the
# recorded times of the runs in progress include that pause, so no compute time is reported here.
# Suspending a process does not change what it computes.
''')

md('## 1. Recompute every summary from the saved histories')

code('''
budget, rates, paired, summary = checks['summarize'](write=False)
saved = json.loads((ROOT / 'results/post_hoc/summary.json').read_text())
assert json.loads(json.dumps(summary)) == saved, 'saved summary differs from a recomputation'
for name, frame in [('budget_summary', budget), ('learning_rate_runs', rates),
                    ('learning_rate_paired', paired)]:
    pd.testing.assert_frame_equal(frame, pd.read_csv(ROOT / f'results/post_hoc/{name}.csv'),
                                  check_exact=False, rtol=0, atol=1e-12)
print('The saved post-hoc tables match a fresh recomputation from the histories.')
''')

md('## 2. Training budget: all six runs extended to 50 epochs')

code('''
display(budget)
b = summary['budget']
print('Epochs 1-30 replay the frozen histories exactly in all six runs:', b['prefix_identical_all_runs'])
for variant, name in [('cnn', 'Plain CNN'), ('dropout', 'CNN + dropout')]:
    print(f"{name}: {b['runs_selecting_after_30'][variant]}/3 runs would select an epoch after 30; "
          f"largest validation gain from the extra epochs {b['max_gain_pp'][variant]:+.3f} pp; "
          f"mean gap at epoch 50 {b['mean_gap_pp_50'][variant]:.2f} pp; "
          f"budget binding by the plan rule: {b['binding'][variant]}")
''')

md('## 3. Learning-rate sensitivity (30 epochs, same seeds)')

code('''
display(rates)
display(paired)
lr = summary['learning_rate']
display((100 * pd.DataFrame(lr['mean_val_macro_f1']).T).round(3).rename_axis('learning rate'))
print('Best rate by mean selected validation macro-F1:', lr['best_rate'])
print('Shortfall of 0.001 from the best rate (pp):',
      {k: round(v, 3) for k, v in lr['base_rate_shortfall_pp'].items()})
print('0.001 adequate as the shared rate by the plan rule:', lr['base_rate_adequate'])
print('Mean paired validation difference, dropout - plain (pp):',
      {k: round(v, 3) for k, v in lr['mean_delta_pp'].items()})
print('Rates with a clear dropout effect by the plan rule:',
      [r for r, clear in lr['clear_dropout_effect'].items() if clear] or 'none')
''')

md('## 4. The archived 12-epoch pilot under the v2 rules')

code('''
print(json.dumps(summary['pilot'], indent=2))
''')

md('## 5. Figure')

code('''
checks['figure'](budget, rates)
display(Image(filename=str(ROOT / 'figures/post_hoc_checks.png')))
''')

md('''
## Reading these checks

They are post hoc and use validation data only, so they cannot change the frozen test results or the
pre-registered verdicts. They ask whether two fixed choices, the 30-epoch budget and the shared learning rate,
could explain the small test difference between the variants, and whether the v2 rules would have flagged the
pilot from validation evidence alone. Selected validation scores are the maximum over epochs and are therefore
optimistic; they are compared only with each other. The report (Section IV) states the conclusions.
''')

notebook = nbformat.v4.new_notebook()
notebook.cells = cells
notebook.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python', 'version': '3.14'}}
nbformat.write(notebook, ROOT / 'notebooks/post_hoc_checks.ipynb')
print('Wrote', ROOT / 'notebooks/post_hoc_checks.ipynb')
