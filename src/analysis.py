"""Numerical analysis of the frozen predictions and training histories (protocol v2).

No model is fitted or selected here. This file is hashed by `Study.freeze`
before the test set is evaluated, so the statistics and the decision rules in
`verdict` are fixed in advance. Figures live in scripts/make_figures.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data import LABELS, save_json
from src.study import verify_saved

HISTORY_COLUMNS = ['epoch', 'train_loss_online', 'train_macro_f1_online',
                   'val_loss', 'val_macro_f1', 'val_accuracy']


def macro_f1_from_counts(counts):
    """Macro-F1 from confusion counts shaped (..., 10, 10); a class with no support scores 0."""
    tp = np.diagonal(counts, axis1=-2, axis2=-1).astype(np.float64)
    denominator = counts.sum(-1) + counts.sum(-2)  # (TP + FN) + (TP + FP)
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(denominator > 0, 2 * tp / denominator, 0.0)
    return f1.mean(-1)


def paired_bootstrap(y, predictions, runs, replicates, seed, chunk=500):
    """Resample test images with replacement, applying one draw to every model (paired).

    The trained models are held fixed, so the spread reflects test-sampling
    uncertainty only; training variability is described by the three seeds.
    Returns {run: array of `replicates` macro-F1 values}.
    """
    rng = np.random.default_rng(seed)
    y = y.astype(np.int64)
    preds = {run: predictions[run].astype(np.int64) for run in runs}
    scores = {run: [] for run in runs}
    done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        index = rng.integers(0, len(y), size=(size, len(y)))
        offset = (np.arange(size) * 100)[:, None] + y[index] * 10
        for run in runs:
            counts = np.bincount((offset + preds[run][index]).ravel(), minlength=size * 100)
            scores[run].append(macro_f1_from_counts(counts.reshape(size, 10, 10)))
        done += size
    return {run: np.concatenate(values) for run, values in scores.items()}


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def training_diagnostics(results, cfg, runs):
    """Per-run budget and overfitting evidence from the saved histories."""
    rows, last = [], cfg['epochs']
    for run in runs.to_dict('records'):
        name = f'{run["variant"]}_{run["seed"]}'
        h = pd.read_csv(results / f'history_{name}.csv').set_index('epoch')
        selected, low = int(run['selected_epoch']), int(run['min_val_loss_epoch'])
        rows.append({
            'run': name, 'variant': run['variant'], 'seed': int(run['seed']),
            'selected_epoch': selected, 'selected_in_last_3_epochs': selected > last - 3,
            'min_val_loss_epoch': low, 'val_loss_min': h.val_loss[low],
            'val_loss_final': h.val_loss[last], 'val_loss_rise': h.val_loss[last] - h.val_loss[low],
            'val_macro_f1_selected': h.val_macro_f1[selected], 'val_macro_f1_final': h.val_macro_f1[last],
            'train_eval_macro_f1_final': h.train_eval_macro_f1[last],
            'gap_pp_at_min_val_loss': 100 * h.gap_macro_f1[low],
            'gap_pp_selected': 100 * h.gap_macro_f1[selected],
            'gap_pp_final': 100 * h.gap_macro_f1[last]})
    return pd.DataFrame(rows)


def verdict(cfg, pairs, diagnostics, boot):
    """Apply the decision rules recorded in notebook section 2 before training."""
    seeds, last = cfg['seeds'], cfg['epochs']
    deltas = 100 * pairs.delta_macro_f1.to_numpy()
    positive = int((deltas > 0).sum())
    mean_delta = float(deltas.mean())
    low, high = boot['mean_delta_pp_interval']
    if mean_delta > 0:
        h2 = 'supported: consistent direction' if positive == len(seeds) else \
             'directionally supported: seeds disagree'
    else:
        h2 = 'not supported'
    d = diagnostics.set_index('run')
    plain = [d.loc[f'cnn_{s}'] for s in seeds]
    h1a = all(r.min_val_loss_epoch <= last - 3 and r.gap_pp_final > r.gap_pp_at_min_val_loss
              for r in plain)
    narrower = [bool(d.loc[f'dropout_{s}'].gap_pp_final < d.loc[f'cnn_{s}'].gap_pp_final)
                for s in seeds]
    budget = {v: int(diagnostics[diagnostics.variant == v].selected_in_last_3_epochs.sum())
              for v in ('cnn', 'dropout')}
    return {
        'H2_primary': {
            'rule': 'Directional support if the mean paired test macro-F1 difference '
                    '(dropout - plain, three seeds) is positive; consistent if every seed '
                    'is positive. The paired bootstrap interval reports whether the mean '
                    'exceeds test-sampling noise; it does not decide support.',
            'mean_delta_pp': mean_delta, 'per_seed_delta_pp': deltas.tolist(),
            'positive_seeds': positive, 'bootstrap_95_interval_pp': [low, high],
            'interval_excludes_zero': bool(low > 0 or high < 0), 'outcome': h2},
        'H1a_plain_overfits': {
            'rule': f'For every plain-CNN seed, minimum validation loss occurs by epoch {last - 3} '
                    'and the eval-mode train-validation macro-F1 gap at the final epoch exceeds '
                    'the gap at that minimum.',
            'outcome': 'supported' if h1a else 'not supported'},
        'H1b_dropout_narrows_gap': {
            'rule': 'At the final epoch the eval-mode train-validation macro-F1 gap is smaller '
                    'for dropout than for the plain CNN in every seed pair.',
            'pairs_narrower': narrower,
            'outcome': 'supported' if all(narrower) else 'not supported'},
        'budget_adequacy': {
            'rule': 'A variant is flagged if its selected checkpoint lies in the last three '
                    'epochs for at least two of three seeds.',
            'selected_in_last_3_epochs': budget,
            'flagged': [v for v, count in budget.items() if count >= 2]}}


def build_analysis(root=Path('.')):
    """Write every numerical summary used by the report from the frozen evidence."""
    root = Path(root).resolve()
    results = root / 'results'
    verification = verify_saved(root)
    cfg = json.loads((root / 'config.json').read_text())
    seeds = [int(s) for s in cfg['seeds']]
    expected = ['logistic'] + [f'{v}_{s}' for v in ('cnn', 'dropout') for s in seeds]
    table = pd.read_csv(results / 'comparison.csv').set_index('run').loc[expected].reset_index()
    runs = pd.read_csv(results / 'training_runs.csv')
    with np.load(results / 'test_predictions.npz') as archive:
        saved = {key: archive[key].copy() for key in archive.files}
    y = saved['y_true']
    assert np.array_equal(saved['test_index'], np.arange(len(y)))

    summary = []
    for variant in ('logistic', 'cnn', 'dropout'):
        rows = table[table.variant == variant]
        record = {'variant': variant, 'runs': len(rows), 'parameters': int(rows.parameters.iloc[0])}
        for metric in ('accuracy', 'macro_f1', 'balanced_accuracy', 'train_seconds', 'val_macro_f1'):
            record[f'{metric}_mean'] = float(rows[metric].mean())
            record[f'{metric}_sd'] = float(rows[metric].std(ddof=1))
        summary.append(record)
    pd.DataFrame(summary).to_csv(results / 'summary.csv', index=False)

    indexed = table.set_index('run')
    pairs = []
    for seed in seeds:
        plain, drop = indexed.loc[f'cnn_{seed}'], indexed.loc[f'dropout_{seed}']
        right_plain = saved[f'cnn_{seed}'] == y
        right_drop = saved[f'dropout_{seed}'] == y
        plain_only, drop_only = int((right_plain & ~right_drop).sum()), int((~right_plain & right_drop).sum())
        discordant = plain_only + drop_only
        pairs.append({
            'seed': seed, 'cnn_macro_f1': plain.macro_f1, 'dropout_macro_f1': drop.macro_f1,
            'delta_macro_f1': drop.macro_f1 - plain.macro_f1,
            'delta_macro_f1_percentage_points': 100 * (drop.macro_f1 - plain.macro_f1),
            'cnn_accuracy': plain.accuracy, 'dropout_accuracy': drop.accuracy,
            'delta_accuracy': drop.accuracy - plain.accuracy,
            'plain_only_correct': plain_only, 'dropout_only_correct': drop_only,
            'mcnemar_exact_p': float(binomtest(plain_only, discordant, 0.5).pvalue) if discordant else 1.0})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(results / 'matched_seed_deltas.csv', index=False)

    scores = paired_bootstrap(y, saved, expected, cfg['bootstrap_replicates'], cfg['bootstrap_seed'])
    deltas = np.stack([scores[f'dropout_{s}'] - scores[f'cnn_{s}'] for s in seeds])
    gain = np.mean([scores[f'cnn_{s}'] for s in seeds], axis=0) - scores['logistic']
    boot = {'replicates': cfg['bootstrap_replicates'], 'seed': cfg['bootstrap_seed'],
            'scope': 'Test images resampled with replacement, same draw for all seven fixed '
                     'models; describes test-sampling uncertainty only.',
            'mean_delta_pp_interval': interval(100 * deltas.mean(0)),
            'fraction_mean_delta_positive': float((deltas.mean(0) > 0).mean()),
            'per_seed_delta_pp_intervals': {str(s): interval(100 * d) for s, d in zip(seeds, deltas)},
            'cnn_minus_logistic_pp_interval': interval(100 * gain),
            'single_accuracy_binomial_se_pp': float(100 * np.sqrt(
                indexed.loc[f'cnn_{seeds[0]}'].accuracy * (1 - indexed.loc[f'cnn_{seeds[0]}'].accuracy) / len(y)))}
    save_json(results / 'bootstrap.json', boot)

    diagnostics = training_diagnostics(results, cfg, runs)
    diagnostics.to_csv(results / 'training_diagnostics.csv', index=False)

    # The first `pilot_epochs` of each run should replay the pilot exactly (same seeds and RNG use).
    shared = min(cfg['epochs'], cfg['pilot_epochs'])
    prefix = {}
    for name in expected[1:]:
        new = pd.read_csv(results / f'history_{name}.csv')[HISTORY_COLUMNS].iloc[:shared]
        old = pd.read_csv(root / f'pilot/results/history_{name}.csv')[HISTORY_COLUMNS].iloc[:shared]
        prefix[name] = float(np.abs(new.to_numpy() - old.to_numpy()).max())
    pilot = pd.read_csv(root / 'pilot/results/comparison.csv')
    pilot_pairs = pd.read_csv(root / 'pilot/results/matched_seed_deltas.csv')
    pilot_summary = {}
    for variant in ('logistic', 'cnn', 'dropout'):
        old, new = pilot[pilot.variant == variant], table[table.variant == variant]
        pilot_summary[variant] = {
            'pilot_macro_f1_mean': float(old.macro_f1.mean()), 'v2_macro_f1_mean': float(new.macro_f1.mean()),
            'pilot_macro_f1_sd': float(old.macro_f1.std(ddof=1)) if len(old) > 1 else None,
            'v2_macro_f1_sd': float(new.macro_f1.std(ddof=1)) if len(new) > 1 else None,
            'pilot_selected_epochs': old.selected_epoch.dropna().astype(int).tolist(),
            'v2_selected_epochs': new.selected_epoch.dropna().astype(int).tolist()}
    save_json(results / 'pilot_comparison.json', {
        'pilot_epochs': cfg['pilot_epochs'], 'v2_epochs': cfg['epochs'],
        'history_prefix_epochs_compared': shared, 'history_prefix_max_abs_difference': prefix,
        'history_prefix_identical': all(v == 0 for v in prefix.values()),
        'pilot_mean_delta_pp': float(pilot_pairs.delta_macro_f1_percentage_points.mean()),
        'v2_mean_delta_pp': float(pairs.delta_macro_f1_percentage_points.mean()),
        'by_variant': pilot_summary})

    val_test = table[['run', 'variant', 'val_macro_f1', 'macro_f1']].rename(columns={'macro_f1': 'test_macro_f1'})
    val_test['val_minus_test_pp'] = 100 * (val_test.val_macro_f1 - val_test.test_macro_f1)
    val_test.to_csv(results / 'val_test_gap.csv', index=False)

    class_rows, error_rows = [], []
    for run in expected:
        pred = saved[run]
        assert pred.shape == y.shape and np.isin(pred, np.arange(10)).all()
        counts = confusion_matrix(y, pred, labels=np.arange(10))
        frame = pd.DataFrame(counts, index=LABELS, columns=LABELS)
        frame.index.name = 'true_label'
        frame.to_csv(results / f'confusion_{run}.csv')
        precision, recall, f1, support = precision_recall_fscore_support(
            y, pred, labels=np.arange(10), zero_division=0)
        variant, seed = indexed.loc[run, 'variant'], indexed.loc[run, 'seed']
        for label in range(10):
            class_rows.append({'run': run, 'variant': variant, 'seed': seed, 'class_id': label,
                               'class_name': LABELS[label], 'precision': float(precision[label]),
                               'recall': float(recall[label]), 'f1': float(f1[label]),
                               'support': int(support[label])})
            for predicted in range(10):
                if predicted != label:
                    error_rows.append({'run': run, 'variant': variant, 'seed': seed,
                                       'true_class_id': label, 'true_class': LABELS[label],
                                       'predicted_class_id': predicted,
                                       'predicted_class': LABELS[predicted],
                                       'count': int(counts[label, predicted]),
                                       'fraction_of_true_class': float(counts[label, predicted] / support[label])})
    pd.DataFrame(class_rows).to_csv(results / 'class_metrics.csv', index=False)
    errors = pd.DataFrame(error_rows).sort_values(
        ['run', 'count', 'true_class_id', 'predicted_class_id'],
        ascending=[True, False, True, True], kind='stable')
    errors.to_csv(results / 'error_pairs.csv', index=False)

    # Exploratory examples: rule fixed in advance, applied to the predeclared seed's dropout model.
    run = f'dropout_{cfg["representative_seed"]}'
    chosen = []
    for row in errors[(errors.run == run) & (errors['count'] > 0)].head(8).to_dict('records'):
        true, predicted = int(row['true_class_id']), int(row['predicted_class_id'])
        index = int(np.flatnonzero((y == true) & (saved[run] == predicted))[0])
        chosen.append({'test_index': index, 'run': run, 'true_class_id': true,
                       'true_class': LABELS[true], 'predicted_class_id': predicted,
                       'predicted_class': LABELS[predicted], 'pair_count': int(row['count'])})
    save_json(results / 'errors.json', {
        'analysis': 'Exploratory after test evaluation', 'run': run,
        'representative_seed_predeclared': cfg['representative_seed'],
        'selection_rule': 'Eight largest directed off-diagonal counts; ties by true then predicted '
                          'class ID. For each pair choose the lowest official test index.',
        'examples': chosen})

    decision = verdict(cfg, pairs, diagnostics, boot)
    save_json(results / 'hypothesis_verdict.json', decision)
    return {'verification': verification, 'verdict': decision}


def format_verdict(decision, pilot):
    """Plain-text rendering of the pre-registered decision rules and their outcomes."""
    h2, h1a, h1b, budget = (decision[k] for k in ('H2_primary', 'H1a_plain_overfits',
                                                   'H1b_dropout_narrows_gap', 'budget_adequacy'))
    low, high = h2['bootstrap_95_interval_pp']
    seeds = ', '.join(f'{d:+.3f}' for d in h2['per_seed_delta_pp'])
    return '\n'.join([
        'Pre-registered decision rules applied to the frozen v2 results',
        f'H2 (primary) mean paired test macro-F1 difference, dropout - plain: {h2["mean_delta_pp"]:+.3f} pp',
        f'   per seed: {seeds} pp ({h2["positive_seeds"]}/3 positive)',
        f'   paired bootstrap 95% interval (test sampling only): [{low:+.3f}, {high:+.3f}] pp',
        f'   outcome: {h2["outcome"].upper()}',
        f'H1a plain CNN overfits within the budget: {h1a["outcome"].upper()}',
        f'H1b dropout narrows the final eval-mode gap in every pair: {h1b["outcome"].upper()} '
        f'{h1b["pairs_narrower"]}',
        f'Budget adequacy (selected in last 3 epochs): {budget["selected_in_last_3_epochs"]}; '
        f'flagged: {budget["flagged"] or "none"}',
        f'Pilot replay: epochs 1-{pilot["history_prefix_epochs_compared"]} identical to the pilot '
        f'for all six runs: {pilot["history_prefix_identical"]}'])
