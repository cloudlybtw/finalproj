"""Independent checks of the delivered evidence; fits and selects nothing.

Run from the extracted archive root right after unzipping (checks MANIFEST.sha256.json), or with
--skip-manifest after regenerating outputs. Frozen experiment provenance is always checked.
"""
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro_f1(counts):
    tp = np.diag(counts).astype(float)
    return float(np.mean(2 * tp / (counts.sum(0) + counts.sum(1))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-manifest', action='store_true')
    args = parser.parse_args()

    manifest = ROOT / 'MANIFEST.sha256.json'
    checked_manifest = manifest.exists() and not args.skip_manifest
    if checked_manifest:
        for rel, digest in json.loads(manifest.read_text()).items():
            assert sha256(ROOT / rel) == digest, f'Archive file changed: {rel}'

    frozen = json.loads((ROOT / 'results/frozen_protocol.json').read_text())
    for rel, digest in frozen['sha256'].items():
        assert sha256(ROOT / rel) == digest, f'Frozen provenance changed: {rel}'

    predictions = np.load(ROOT / 'results/test_predictions.npz')
    table = pd.read_csv(ROOT / 'results/comparison.csv')
    y = predictions['y_true']
    assert len(table) == 7 and len(y) == 10000
    for row in table.to_dict('records'):  # metrics recomputed from raw confusion counts
        counts = np.zeros((10, 10), dtype=np.int64)
        np.add.at(counts, (y, predictions[row['run']]), 1)
        assert counts.sum() == 10000 and np.all(counts.sum(axis=1) == 1000)
        assert abs(macro_f1(counts) - row['macro_f1']) < 1e-12, row['run']
        assert abs(np.trace(counts) / 10000 - row['accuracy']) < 1e-12, row['run']
        assert abs(np.mean(np.diag(counts) / 1000) - row['balanced_accuracy']) < 1e-12, row['run']

    summary = pd.read_csv(ROOT / 'results/summary.csv').set_index('variant')
    pairs = pd.read_csv(ROOT / 'results/matched_seed_deltas.csv')
    for variant in ('cnn', 'dropout'):
        runs = table[table.variant == variant]
        assert len(runs) == 3 and set(runs.seed) == {11, 22, 33}
        assert np.isclose(runs.macro_f1.mean(), summary.loc[variant, 'macro_f1_mean'], rtol=0, atol=1e-12)
        assert np.isclose(runs.macro_f1.std(ddof=1), summary.loc[variant, 'macro_f1_sd'], rtol=0, atol=1e-12)
    verdict = json.loads((ROOT / 'results/hypothesis_verdict.json').read_text())
    assert np.isclose(verdict['H2_primary']['mean_delta_pp'],
                      pairs.delta_macro_f1_percentage_points.mean(), rtol=0, atol=1e-9)
    pilot = json.loads((ROOT / 'results/pilot_comparison.json').read_text())

    for name in ('fashion_mnist.executed.ipynb', 'post_hoc_checks.executed.ipynb'):
        notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
        cells = [c for c in notebook.cells if c.cell_type == 'code']
        assert all(c.execution_count is not None for c in cells), name
        assert not any(o.output_type == 'error' for c in cells for o in c.outputs), name

    # Post-hoc, validation-only checks: every summary is recomputed from the saved histories.
    checks = runpy.run_path(str(ROOT / 'scripts/post_hoc_checks.py'))
    _, _, _, post_hoc = checks['summarize'](write=False)
    saved = json.loads((ROOT / 'results/post_hoc/summary.json').read_text())
    assert json.loads(json.dumps(post_hoc)) == saved, 'Post-hoc summary differs from its histories'
    print(json.dumps({'status': 'PASS', 'manifest_checked': checked_manifest,
                      'frozen_provenance_intact': True, 'runs': 7, 'examples_each': 10000,
                      'metrics_recomputed_from_counts': True, 'notebooks_without_errors': 2,
                      'h2_outcome': verdict['H2_primary']['outcome'],
                      'pilot_prefix_identical': pilot['history_prefix_identical'],
                      'post_hoc_prefix_identical': post_hoc['budget']['prefix_identical_all_runs'],
                      'post_hoc_budget_binding': post_hoc['budget']['binding'],
                      'post_hoc_shared_rate_adequate': post_hoc['learning_rate']['base_rate_adequate'],
                      'post_hoc_clear_dropout_effect': post_hoc['learning_rate']['clear_dropout_effect']},
                     indent=2))


if __name__ == '__main__':
    main()
