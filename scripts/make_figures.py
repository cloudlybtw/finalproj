"""Figures from the saved v2 results. Presentation only: no fitting, selection or new numbers.

This script is deliberately outside the frozen provenance (src/*.py): changing a
figure's layout cannot change any reported number.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import LABELS, read_idx  # noqa: E402

COLORS = {'logistic': '#52657A', 'cnn': '#147D92', 'dropout': '#CB6C32'}
DISPLAY = {'logistic': 'Logistic regression', 'cnn': 'CNN', 'dropout': 'CNN + dropout'}
SHORT = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
         'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
NOTE = '#52657A'


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.titleweight': 'bold', 'axes.labelsize': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#B8C2CC', 'text.color': '#182B3A',
        'axes.labelcolor': '#182B3A', 'xtick.color': '#435363', 'ytick.color': '#435363',
        'grid.color': '#E1E7EB', 'grid.linewidth': .7, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def save(fig, name, folder=ROOT / 'figures'):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{extension}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def comparison(table, summary):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, metric, title in zip(axes, ('accuracy', 'macro_f1'), ('Accuracy', 'Macro-F1 (primary)')):
        for i, variant in enumerate(('logistic', 'cnn', 'dropout')):
            values = table.loc[table.variant == variant, metric].to_numpy()
            mean, sd = summary.loc[variant, f'{metric}_mean'], summary.loc[variant, f'{metric}_sd']
            if len(values) > 1:
                ax.errorbar(i, mean, yerr=sd, fmt='D', color=COLORS[variant], markersize=8,
                            capsize=7, linewidth=2.2, zorder=3)
                ax.scatter(i + np.linspace(-.16, .16, len(values)), values, s=36, facecolor='white',
                           edgecolor=COLORS[variant], linewidth=1.5, zorder=4)
            else:
                ax.scatter(i, mean, s=65, marker='D', color=COLORS[variant], zorder=3)
            ax.annotate(f'{100 * mean:.2f}%', (i, mean), xytext=(0, 19), textcoords='offset points',
                        ha='center', fontsize=10, fontweight='bold', color=COLORS[variant])
        ax.set_ylim(max(0, table[metric].min() - .025), min(1, table[metric].max() + .035))
        ax.set_xlim(-.5, 2.5)
        ax.set_xticks(range(3), ['Logistic\nregression', 'CNN', 'CNN +\ndropout'])
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis='y', zorder=0)
    fig.suptitle('Held-out Fashion-MNIST comparison (30-epoch protocol)', fontsize=14, fontweight='bold')
    fig.text(.5, .02, 'Diamonds: means; open circles: the three seeds; whiskers: sample SD (ddof = 1). '
             'All models are scored on the same 10,000 official test images.',
             ha='center', fontsize=9, color=NOTE)
    fig.tight_layout(rect=(0, .07, 1, .93))
    save(fig, 'comparison')


def learning_curves(cfg, runs):
    seeds, pilot = cfg['seeds'], cfg['pilot_epochs']
    histories = {(r['variant'], r['seed']): pd.read_csv(ROOT / f'results/history_{r["variant"]}_{r["seed"]}.csv')
                 for r in runs.to_dict('records')}
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    for variant in ('cnn', 'dropout'):
        color = COLORS[variant]
        frames = [histories[(variant, s)] for s in seeds]
        epochs = frames[0].epoch.to_numpy()
        for frame in frames:  # (a) validation loss for every run
            axes[0].plot(frame.epoch, frame.val_loss, color=color, linewidth=1.3, alpha=.85)
            low = frame.val_loss.idxmin()
            axes[0].scatter(frame.epoch[low], frame.val_loss[low], s=30, facecolor='white',
                            edgecolor=color, linewidth=1.4, zorder=4)
        val = np.stack([f.val_macro_f1 for f in frames])
        train = np.stack([f.train_eval_macro_f1 for f in frames])
        gap = 100 * np.stack([f.gap_macro_f1 for f in frames])
        axes[1].fill_between(epochs, val.min(0), val.max(0), color=color, alpha=.18, linewidth=0)
        axes[1].plot(epochs, val.mean(0), color=color, linewidth=1.9)
        axes[1].plot(epochs, train.mean(0), '--', color=color, linewidth=1.5)
        for seed in seeds:  # (b) selected checkpoints
            run = runs[(runs.variant == variant) & (runs.seed == seed)].iloc[0]
            frame = histories[(variant, seed)].set_index('epoch')
            axes[1].scatter(run.selected_epoch, frame.val_macro_f1[run.selected_epoch], s=26,
                            color=color, edgecolor='white', linewidth=.6, zorder=5)
        axes[2].fill_between(epochs, gap.min(0), gap.max(0), color=color, alpha=.18, linewidth=0)
        axes[2].plot(epochs, gap.mean(0), color=color, linewidth=1.9)
    axes[0].set_title('(a) Validation cross-entropy')
    axes[1].set_title('(b) Macro-F1, evaluation mode')
    axes[2].set_title('(c) Train-subset minus validation F1')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_ylim(.85, None)
    axes[2].axhline(0, color='#9AA7B2', linewidth=.8)
    axes[2].set_ylabel('Gap (percentage points)')
    for ax in axes:
        ax.axvline(pilot, color='#9AA7B2', linestyle=':', linewidth=1.2)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].text(pilot + .4, axes[0].get_ylim()[1], 'pilot budget', va='top', fontsize=8, color=NOTE)
    handles = [Line2D([0], [0], color=COLORS['cnn'], linewidth=2, label='CNN'),
               Line2D([0], [0], color=COLORS['dropout'], linewidth=2, label='CNN + dropout'),
               Line2D([0], [0], color=NOTE, linewidth=1.8, label='Validation'),
               Line2D([0], [0], color=NOTE, linestyle='--', linewidth=1.5,
                      label='12,000-image training subset'),
               Line2D([0], [0], marker='o', linestyle='', markerfacecolor='white', markeredgecolor=NOTE,
                      label='Minimum validation loss'),
               Line2D([0], [0], marker='o', linestyle='', color=NOTE, label='Selected checkpoint')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=8.5,
               bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, 'learning_curves')


def confusion_panels(saved, cfg):
    seed = cfg['representative_seed']
    runs = ['logistic', f'cnn_{seed}', f'dropout_{seed}']
    titles = ['Logistic regression', f'CNN (seed {seed})', f'CNN + dropout (seed {seed})']
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4))
    for ax, run, title in zip(axes, runs, titles):
        draw_confusion(ax, saved['y_true'], saved[run], fontsize=7.4)
        ax.set_title(title)
    fig.suptitle('Where the models confuse clothing categories', fontsize=14, fontweight='bold')
    fig.text(.5, .015, 'Cell labels: image counts. Colour: fraction of each true class. '
             f'Seed {seed} was designated before testing; all seven matrices are saved as CSV.',
             ha='center', fontsize=9, color=NOTE)
    fig.tight_layout(rect=(0, .05, 1, .94))
    save(fig, 'confusion_matrices')

    fig, ax = plt.subplots(figsize=(3.6, 3.75))
    draw_confusion(ax, saved['y_true'], saved[f'dropout_{seed}'], fontsize=6.3, ticksize=6.8)
    ax.set_title(f'CNN + dropout (seed {seed})', fontsize=9.5, pad=6)
    fig.tight_layout(pad=.4)
    save(fig, f'confusion_dropout_{seed}')


def draw_confusion(ax, y, pred, fontsize, ticksize=8):
    counts = np.zeros((10, 10), dtype=int)
    np.add.at(counts, (y, pred), 1)
    share = counts / counts.sum(1, keepdims=True)
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if counts[i, j]:
                ax.text(j, i, str(counts[i, j]), ha='center', va='center', fontsize=fontsize,
                        color='white' if share[i, j] > .55 else '#182B3A')
    ax.set_xticks(range(10), SHORT, rotation=90, fontsize=ticksize)
    ax.set_yticks(range(10), SHORT, fontsize=ticksize)
    ax.set_xlabel('Predicted class', fontsize=ticksize + 1)
    ax.set_ylabel('True class', fontsize=ticksize + 1)
    ax.tick_params(length=0)


def class_f1(classes):
    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    x = np.arange(10)
    for offset, variant in zip((-.22, 0., .22), ('logistic', 'cnn', 'dropout')):
        group = classes[classes.variant == variant].groupby('class_id').f1
        ax.errorbar(x + offset, group.mean().reindex(range(10)),
                    yerr=None if variant == 'logistic' else group.std(ddof=1).reindex(range(10)),
                    fmt='o', color=COLORS[variant], markersize=5.5, capsize=3,
                    label=DISPLAY[variant], linewidth=1.5)
    ax.set_xticks(x, LABELS, rotation=35, ha='right')
    ax.set_ylim(max(0, classes.f1.min() - .06), 1.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('Per-class F1')
    ax.grid(axis='y')
    ax.set_title('Category-level performance on the official test set', pad=12)
    ax.legend(loc='lower right', frameon=False)
    fig.text(.5, .01, 'CNN markers: means of three seeds, whiskers: sample SD. Class difficulty '
             'is an exploratory test-set observation, not a tuning signal.',
             ha='center', fontsize=9, color=NOTE)
    fig.tight_layout(rect=(0, .06, 1, 1))
    save(fig, 'class_f1')


def representative_errors(errors):
    images = read_idx(ROOT / 'data/raw/t10k-images-idx3-ubyte.gz')
    fig, axes = plt.subplots(2, 4, figsize=(11, 8.3))
    for ax, e in zip(axes.flat, errors['examples']):
        ax.imshow(images[e['test_index']], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"True: {e['true_class']}\nPredicted: {e['predicted_class']}", fontsize=10, pad=9)
        ax.set_xlabel(f"Index {e['test_index']}  /  pair errors: {e['pair_count']}", fontsize=8, labelpad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.03, right=.99, bottom=.13, top=.86, wspace=.14, hspace=.55)
    seed = errors['representative_seed_predeclared']
    fig.suptitle(f'Exploratory errors: CNN + dropout, predeclared seed {seed}',
                 fontsize=14, fontweight='bold', y=.965)
    fig.text(.5, .045, 'First test image in each of the eight most frequent directed confusion pairs '
             '(zero-based indices).\nThe rule emphasizes common failures; it does not represent '
             'every appearance.', ha='center', fontsize=9, color=NOTE)
    save(fig, 'representative_errors')


def main():
    style()
    cfg = json.loads((ROOT / 'config.json').read_text())
    results = ROOT / 'results'
    table = pd.read_csv(results / 'comparison.csv')
    summary = pd.read_csv(results / 'summary.csv').set_index('variant')
    runs = pd.read_csv(results / 'training_runs.csv')
    with np.load(results / 'test_predictions.npz') as archive:
        saved = {key: archive[key].copy() for key in archive.files}
    comparison(table, summary)
    learning_curves(cfg, runs)
    confusion_panels(saved, cfg)
    class_f1(pd.read_csv(results / 'class_metrics.csv'))
    representative_errors(json.loads((results / 'errors.json').read_text()))
    print('Figures written to figures/ (relative to the project root)')


if __name__ == '__main__':
    main()
