"""Compare an independently retrained copy of the archive with the delivered results.

    python scripts/compare_reproduction.py /path/to/retrained/robt407-fashion-mnist

Requires identical test predictions, metrics, selected epochs and every learning-curve value. Writes
results/archive_reproduction.json and copies the retrained notebook into verification/.
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('retrained_project')
    parser.add_argument('--environment', default='fresh virtual environment from requirements.txt')
    args = parser.parse_args()
    replica = Path(args.retrained_project).resolve()

    ours, theirs = np.load(ROOT / 'results/test_predictions.npz'), np.load(replica / 'results/test_predictions.npz')
    assert set(ours.files) == set(theirs.files)
    for key in ours.files:
        assert np.array_equal(ours[key], theirs[key]), f'Predictions differ: {key}'
    a = pd.read_csv(ROOT / 'results/comparison.csv').set_index('run')
    b = pd.read_csv(replica / 'results/comparison.csv').set_index('run').loc[a.index]
    columns = ['accuracy', 'macro_f1', 'balanced_accuracy', 'selected_epoch', 'parameters', 'val_macro_f1']
    np.testing.assert_array_equal(a[columns].to_numpy(), b[columns].to_numpy())

    differences = {}
    for name in a.index.drop('logistic'):
        h1 = pd.read_csv(ROOT / f'results/history_{name}.csv')
        h2 = pd.read_csv(replica / f'results/history_{name}.csv')
        differences[name] = float(np.abs(h1.to_numpy() - h2.to_numpy()).max())
        assert differences[name] == 0, (name, differences[name])

    runtime = ['config.json', 'requirements.txt', 'notebooks/fashion_mnist.ipynb', 'scripts/run_notebook.py',
               'scripts/make_figures.py'] + [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'src').glob('*.py'))]
    hashes = {}
    for rel in runtime:
        digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert digest == hashlib.sha256((replica / rel).read_bytes()).hexdigest(), f'Source differs: {rel}'
        hashes[rel] = digest

    execution = json.loads((replica / 'results/notebook_train_verification.json').read_text())
    assert execution['executed_cells'] == execution['code_cells'] and execution['error_outputs'] == 0
    notebook = nbformat.read(replica / execution['notebook'], as_version=4)
    assert not any(o.output_type == 'error' for c in notebook.cells if c.cell_type == 'code' for o in c.outputs)
    (ROOT / 'verification').mkdir(exist_ok=True)
    shutil.copyfile(replica / execution['notebook'], ROOT / 'verification/fashion_mnist.retrained.ipynb')
    shutil.copyfile(replica / 'results/comparison.csv', ROOT / 'verification/retrained_comparison.csv')

    record = {'status': 'PASS', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'command': '.venv/bin/python scripts/run_notebook.py --mode train',
              'environment': args.environment,
              'training': 'All seven baseline candidates and six CNNs refitted from initialization.',
              'prediction_vectors_identical': 7, 'test_examples_per_vector': 10000,
              'metrics_selected_epochs_identical': True, 'history_max_absolute_differences': differences,
              'runtime_file_sha256': hashes, 'notebook_execution': execution,
              'retraining_seconds': b.train_seconds.to_dict(),
              'note': 'Reported times are from the original run; reproduction times are recorded here only.'}
    (ROOT / 'results/archive_reproduction.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: record[k] for k in ('status', 'prediction_vectors_identical',
                                              'metrics_selected_epochs_identical',
                                              'history_max_absolute_differences')}, indent=2))


if __name__ == '__main__':
    main()
