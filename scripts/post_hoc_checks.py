"""Post-hoc robustness checks on validation data only, run after the frozen test evaluation.

Two questions a reader may ask of protocol v2, answered without the test set:

  budget         Did the 30-epoch budget still limit either variant? Every CNN run is repeated
                 with a 50-epoch budget. Training is deterministic, so epochs 1-30 should replay
                 the saved histories exactly (recorded and checked); epochs 31-50 show what a
                 longer budget would have selected.
  learning_rate  Does the comparison depend on the prescribed learning rate (0.001)? Both
                 variants are retrained for 30 epochs at 0.0003 and 0.003 with the same seeds.

Nothing here predicts the test set, and the frozen config, split, checkpoints and results are
never rewritten: each run trains inside a sandbox root under tmp/post_hoc/ whose config.json
differs from the frozen one only in `epochs` or `learning_rate`, the test images are dropped from
memory, and only validation-side histories are copied to results/post_hoc/. The decision rules
(PLAN) were fixed before any of these runs and are saved with a timestamp in plan.json.

    python scripts/post_hoc_checks.py --experiment budget          # about 30 minutes on a laptop CPU
    python scripts/post_hoc_checks.py --experiment learning_rate   # about 35 minutes
    python scripts/post_hoc_checks.py --summarize                  # tables and figure from histories
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results/post_hoc'
SANDBOX = ROOT / 'tmp/post_hoc'
EXTENDED_EPOCHS = 50
RATES = [0.0003, 0.001, 0.003]
THRESHOLD_PP = 0.25  # about one binomial standard error of a ~92% score on 12,000 images
VARIANTS = ['cnn', 'dropout']
PLAN = {
    'purpose': 'Post-hoc robustness checks on validation data only; no model predicts the test set.',
    'budget': f'Repeat all six CNN runs for {EXTENDED_EPOCHS} epochs with the same seeds and settings. '
              'Epochs 1-30 should replay the saved histories exactly. The 30-epoch budget was binding '
              f'for a variant if, in at least 2 of its 3 seeds, the checkpoint rule over {EXTENDED_EPOCHS} '
              f'epochs selects an epoch after 30 whose validation macro-F1 is at least {THRESHOLD_PP} pp '
              'above the 30-epoch selection.',
    'learning_rate': 'Retrain both variants for 30 epochs at learning rates 0.0003 and 0.003 (seeds '
                     '11/22/33; 0.001 is the frozen study). 0.001 is an adequate shared rate if, for each '
                     'variant, its mean selected validation macro-F1 is within '
                     f'{THRESHOLD_PP} pp of the best of the three rates. A rate shows a clear dropout '
                     'effect if all three paired validation differences (dropout - plain) share a sign '
                     f'and their mean exceeds {THRESHOLD_PP} pp in magnitude.',
    'threshold_pp': THRESHOLD_PP,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_plan():
    """Record the decision rules once, before the first post-hoc run."""
    path = OUT / 'plan.json'
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        stamp = {'written_at_utc': datetime.now(timezone.utc).isoformat()}
        path.write_text(json.dumps({**stamp, **PLAN}, indent=2) + '\n')


def sandbox(name, **changes):
    """A throwaway project root that shares the raw data; its config differs only in `changes`."""
    assert set(changes) <= {'epochs', 'learning_rate'}, changes
    root = SANDBOX / name
    root.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'config.json').read_text())
    cfg.update(changes)
    (root / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    if not (root / 'data').exists():
        (root / 'data').symlink_to(ROOT / 'data', target_is_directory=True)
    return root


def validation_study(root):
    """A Study on the frozen partitions with the test images removed from memory."""
    from src.study import Study
    study = Study(root)
    assert sha256(root / 'results/split_indices.npz') == sha256(ROOT / 'results/split_indices.npz')
    del study.d['test_x'], study.d['test_y']
    return study


def run(experiment):
    write_plan()
    cfg = json.loads((ROOT / 'config.json').read_text())
    if experiment == 'budget':
        settings = [('budget_e50', {'epochs': EXTENDED_EPOCHS})]
    else:
        settings = [(f'lr_{rate}', {'learning_rate': rate})
                    for rate in RATES if rate != cfg['learning_rate']]
    for tag, changes in settings:
        root = sandbox(tag, **changes)
        study = validation_study(root)
        target = OUT / tag
        target.mkdir(parents=True, exist_ok=True)
        runs = []
        for variant, drop in [('cnn', 0.0), ('dropout', cfg['dropout'])]:
            for seed in cfg['seeds']:
                started = time.perf_counter()
                result = study._train_one(variant, drop, seed)
                history = root / f'results/history_{variant}_{seed}.csv'
                shutil.copy2(history, target / history.name)
                runs.append({**changes, 'variant': variant, 'seed': seed,
                             'train_seconds': result['train_seconds'],
                             'monitor_seconds': result['monitor_seconds'],
                             'wall_seconds': time.perf_counter() - started})
                print(f'[{tag}] finished {variant} seed {seed}', flush=True)
        (target / 'runs.json').write_text(json.dumps(runs, indent=2) + '\n')


def selected(history, upto=None):
    """The checkpoint rule: highest validation macro-F1, earliest epoch on ties."""
    part = history if upto is None else history.iloc[:upto]
    best = int(part.val_macro_f1.to_numpy().argmax())
    return int(part.epoch.iloc[best]), float(part.val_macro_f1.iloc[best])


def pilot_reanalysis():
    """The archived 12-epoch pilot under the v2 rules, from its saved files only.

    The budget flag uses validation histories alone. The interval and McNemar tests re-analyse
    the pilot's saved test predictions; no model is run on the test set.
    """
    from scipy.stats import binomtest
    from src.analysis import interval, paired_bootstrap

    cfg = json.loads((ROOT / 'config.json').read_text())
    pilot, epochs = ROOT / 'pilot/results', cfg['pilot_epochs']
    chosen = {v: [selected(pd.read_csv(pilot / f'history_{v}_{s}.csv'))[0] for s in cfg['seeds']]
              for v in VARIANTS}
    in_last_3 = {v: sum(e > epochs - 3 for e in chosen[v]) for v in VARIANTS}
    with np.load(pilot / 'test_predictions.npz') as archive:
        saved = {key: archive[key].copy() for key in archive.files}
    y = saved['y_true']
    runs = [f'{v}_{s}' for v in VARIANTS for s in cfg['seeds']]
    scores = paired_bootstrap(y, saved, runs, cfg['bootstrap_replicates'], cfg['bootstrap_seed'])
    deltas = np.stack([scores[f'dropout_{s}'] - scores[f'cnn_{s}'] for s in cfg['seeds']])
    mcnemar = {}
    for seed in cfg['seeds']:
        plain, drop = saved[f'cnn_{seed}'] == y, saved[f'dropout_{seed}'] == y
        plain_only, drop_only = int((plain & ~drop).sum()), int((~plain & drop).sum())
        mcnemar[str(seed)] = float(binomtest(plain_only, plain_only + drop_only, 0.5).pvalue)
    return {'scope': 'Archived pilot files re-analysed with the v2 rules; no new test evaluation.',
            'pilot_epochs': epochs, 'selected_epochs': chosen,
            'selected_in_last_3_epochs': in_last_3,
            'v2_budget_flag_fires_for': [v for v in VARIANTS if in_last_3[v] >= 2],
            'mean_delta_pp_interval': interval(100 * deltas.mean(0)),
            'fraction_mean_delta_positive': float((deltas.mean(0) > 0).mean()),
            'mcnemar_exact_p': mcnemar}


def summarize(write=True):
    """Apply PLAN to the saved histories; returns (budget, rates, paired, summary)."""
    cfg = json.loads((ROOT / 'config.json').read_text())
    epochs, base_rate = cfg['epochs'], cfg['learning_rate']

    rows = []
    for variant in VARIANTS:
        for seed in cfg['seeds']:
            h = pd.read_csv(OUT / f'budget_e50/history_{variant}_{seed}.csv')
            frozen = pd.read_csv(ROOT / f'results/history_{variant}_{seed}.csv')
            prefix = h.iloc[:epochs].reset_index(drop=True)
            e30, f30 = selected(h, epochs)
            e50, f50 = selected(h)
            rows.append({
                'variant': variant, 'seed': seed,
                'prefix_identical': bool(prefix.equals(frozen)),
                'prefix_max_abs_diff': float((prefix - frozen).abs().to_numpy().max()),
                'selected_epoch_30': e30, 'val_macro_f1_30': f30,
                'selected_epoch_50': e50, 'val_macro_f1_50': f50,
                'gain_pp': 100 * (f50 - f30),
                'binding': bool(e50 > epochs and 100 * (f50 - f30) >= THRESHOLD_PP),
                'min_val_loss_epoch': int(h.epoch[h.val_loss.idxmin()]),
                'val_loss_rise_at_50': float(h.val_loss.iloc[-1] - h.val_loss.min()),
                'gap_pp_30': 100 * float(h.gap_macro_f1.iloc[epochs - 1]),
                'gap_pp_50': 100 * float(h.gap_macro_f1.iloc[-1])})
    budget = pd.DataFrame(rows)

    rows = []
    for rate in RATES:
        for variant in VARIANTS:
            for seed in cfg['seeds']:
                path = (ROOT / f'results/history_{variant}_{seed}.csv' if rate == base_rate
                        else OUT / f'lr_{rate}/history_{variant}_{seed}.csv')
                h = pd.read_csv(path)
                epoch, score = selected(h)
                rows.append({'learning_rate': rate, 'variant': variant, 'seed': seed,
                             'selected_epoch': epoch, 'val_macro_f1': score,
                             'min_val_loss_epoch': int(h.epoch[h.val_loss.idxmin()]),
                             'val_loss_rise_final': float(h.val_loss.iloc[-1] - h.val_loss.min()),
                             'gap_pp_final': 100 * float(h.gap_macro_f1.iloc[-1])})
    rates = pd.DataFrame(rows)
    paired = (rates.pivot_table(index=['learning_rate', 'seed'], columns='variant',
                                values='val_macro_f1').reset_index())
    paired.columns.name = None
    paired['delta_pp'] = 100 * (paired['dropout'] - paired['cnn'])

    means = rates.groupby(['learning_rate', 'variant']).val_macro_f1.mean().unstack()
    clear = {}
    for rate in RATES:
        d = paired.loc[paired.learning_rate == rate, 'delta_pp']
        clear[str(rate)] = bool(len(set(np.sign(d))) == 1 and abs(d.mean()) > THRESHOLD_PP)
    by_variant = budget.groupby('variant')
    summary = {
        'plan': json.loads((OUT / 'plan.json').read_text()),
        'budget': {
            'epochs': EXTENDED_EPOCHS,
            'prefix_identical_all_runs': bool(budget.prefix_identical.all()),
            'binding': {v: bool(g.binding.sum() >= 2) for v, g in by_variant},
            'runs_selecting_after_30': {v: int((g.selected_epoch_50 > epochs).sum()) for v, g in by_variant},
            'max_gain_pp': {v: float(g.gain_pp.max()) for v, g in by_variant},
            'mean_gain_pp': {v: float(g.gain_pp.mean()) for v, g in by_variant},
            'mean_gap_pp_50': {v: float(g.gap_pp_50.mean()) for v, g in by_variant},
        },
        'learning_rate': {
            'rates': RATES,
            'mean_val_macro_f1': {str(r): {v: float(means.loc[r, v]) for v in VARIANTS} for r in RATES},
            'best_rate': {v: float(means[v].idxmax()) for v in VARIANTS},
            'base_rate_shortfall_pp': {v: float(100 * (means[v].max() - means.loc[base_rate, v]))
                                       for v in VARIANTS},
            'base_rate_adequate': {v: bool(100 * (means[v].max() - means.loc[base_rate, v]) <= THRESHOLD_PP)
                                   for v in VARIANTS},
            'mean_delta_pp': {str(r): float(paired.loc[paired.learning_rate == r, 'delta_pp'].mean())
                              for r in RATES},
            'clear_dropout_effect': clear,
        },
        'pilot': pilot_reanalysis(),
    }
    if write:
        budget.to_csv(OUT / 'budget_summary.csv', index=False)
        rates.to_csv(OUT / 'learning_rate_runs.csv', index=False)
        paired.to_csv(OUT / 'learning_rate_paired.csv', index=False)
        (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return budget, rates, paired, summary


def figure(budget, rates):
    """Validation macro-F1 over 50 epochs, and selected validation macro-F1 by learning rate."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfg = json.loads((ROOT / 'config.json').read_text())
    colors = {'cnn': '#1f5f8b', 'dropout': '#c45a12'}
    names = {'cnn': 'CNN', 'dropout': 'CNN + dropout'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    for variant in VARIANTS:
        for i, seed in enumerate(cfg['seeds']):
            h = pd.read_csv(OUT / f'budget_e50/history_{variant}_{seed}.csv')
            ax.plot(h.epoch, 100 * h.val_macro_f1, color=colors[variant], lw=1.2, alpha=0.85,
                    label=names[variant] if i == 0 else None)
        chosen = budget[budget.variant == variant]
        ax.scatter(chosen.selected_epoch_50, 100 * chosen.val_macro_f1_50, color=colors[variant],
                   s=22, zorder=3, edgecolor='white', linewidth=0.6)
    ax.axvline(cfg['epochs'], color='0.35', ls='--', lw=1)
    ax.text(cfg['epochs'] - 0.6, 89.35, 'frozen budget', fontsize=8, color='0.3', ha='right')
    ax.set(xlabel='Epoch', ylabel='Validation macro-F1 (%)', ylim=(89, 92.6),
           title=f'(a) Training extended to {EXTENDED_EPOCHS} epochs')
    ax.legend(frameon=False, fontsize=8, loc='lower right')

    ax = axes[1]
    for offset, variant in [(-0.06, 'cnn'), (0.06, 'dropout')]:
        part = rates[rates.variant == variant]
        x = np.log10(part.learning_rate) + offset
        ax.scatter(x, 100 * part.val_macro_f1, color=colors[variant], s=16, alpha=0.7)
        mean = part.groupby('learning_rate').val_macro_f1.mean()
        ax.plot(np.log10(mean.index) + offset, 100 * mean.values, color=colors[variant], lw=1.5,
                marker='_', markersize=14, label=names[variant])
    ax.set_xticks(np.log10(RATES), [f'{r:g}' for r in RATES])
    ax.set(xlabel='Adam learning rate (30 epochs)', ylabel='Selected validation macro-F1 (%)',
           title='(b) Learning-rate sensitivity')
    ax.legend(frameon=False, fontsize=8, loc='lower center')
    for a in axes:
        a.grid(alpha=0.25)
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for suffix in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/post_hoc_checks.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Single-column version of panel (a) for the report.
    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    for variant in VARIANTS:
        for i, seed in enumerate(cfg['seeds']):
            h = pd.read_csv(OUT / f'budget_e50/history_{variant}_{seed}.csv')
            ax.plot(h.epoch, 100 * h.val_macro_f1, color=colors[variant], lw=0.9, alpha=0.85,
                    label=names[variant] if i == 0 else None)
        chosen = budget[budget.variant == variant]
        ax.scatter(chosen.selected_epoch_50, 100 * chosen.val_macro_f1_50, color=colors[variant],
                   s=14, zorder=3, edgecolor='white', linewidth=0.5)
    ax.axvline(cfg['epochs'], color='0.35', ls='--', lw=0.8)
    ax.set_xlabel('Epoch', fontsize=8)
    ax.set_ylabel('Validation macro-F1 (%)', fontsize=8)
    ax.set_ylim(89, 92.6)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(pad=0.3)
    for suffix in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/post_hoc_budget.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['budget', 'learning_rate'])
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.experiment:
        run(args.experiment)
    if args.summarize:
        budget, rates, _, summary = summarize()
        figure(budget, rates)
        print(json.dumps({k: summary[k] for k in ('budget', 'learning_rate', 'pilot')}, indent=2))


if __name__ == '__main__':
    main()
