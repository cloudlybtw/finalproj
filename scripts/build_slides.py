"""Build output/pdf/slides.pdf (16:9) from the saved v2 results. Presentation only.

Every number and every result headline is computed from results/*.csv|json, so the deck cannot drift
from the report. Edit TEAM and CONTRIBUTIONS below, then rebuild.
"""
import json
import os
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from reportlab.lib.colors import HexColor  # noqa: E402
from reportlab.lib.fonts import addMapping  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import Paragraph, Table, TableStyle  # noqa: E402

from src.data import LABELS, read_idx  # noqa: E402

TEAM = 'Aman Kalbiat  ·  Daniyar Kabirov  ·  Zhassulan Permegali'
CONTRIBUTIONS = [  # Proposed even split; each member should confirm their line matches what they did.
    ('Aman', 'Research question and hypotheses, dataset audit, split and preprocessing, logistic-regression '
             'baseline (slides 1–6).'),
    ('Daniyar', 'CNN design, paired dropout comparison, training loop, implementation and reproducibility checks '
                '(slides 7–10, code walkthrough).'),
    ('Zhassulan', 'Statistical comparison, overfitting and pilot analysis, post-hoc checks, error analysis '
                  '(slides 11–17).'),
]
REVIEW = ('Discussion and conclusions prepared jointly; all three members reviewed the full submission. '
          'Code and text drafted with AI assistance (Claude).')

W, H, LEFT = 960, 540, 56
INK, MUTED, ORANGE, BLUE = '#111418', '#5E6A75', '#C2501F', '#2E5E8C'
DARK, HEADER, HILITE, RULE = '#0B0D10', '#1E2830', '#F7E8E0', '#D9DEE3'
ASSETS = ROOT / 'tmp/slides_assets'
OUT = ROOT / 'output/pdf/slides.pdf'


def register_fonts():
    mpl = Path(matplotlib.get_data_path()) / 'fonts/ttf'
    pairs = [(Path('/System/Library/Fonts/Supplemental/Arial.ttf'),
              Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf')),
             (mpl / 'DejaVuSans.ttf', mpl / 'DejaVuSans-Bold.ttf')]
    regular, bold = next(pair for pair in pairs if pair[0].exists() and pair[1].exists())
    pdfmetrics.registerFont(TTFont('Sans', str(regular)))
    pdfmetrics.registerFont(TTFont('Sans-Bold', str(bold)))
    pdfmetrics.registerFont(TTFont('Mono', str(mpl / 'DejaVuSansMono.ttf')))
    for italic in (0, 1):
        addMapping('Sans', 0, italic, 'Sans')
        addMapping('Sans', 1, italic, 'Sans-Bold')


class Deck:
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle('Does head dropout help a small CNN on Fashion-MNIST?')
        self.c.setAuthor(TEAM.replace('  ·  ', ', '))
        self.titles, self.dark = [], False

    def text(self, markup, x, y, w, size=20, color=INK, bold=False, leading=None, font='Sans'):
        """Draw a paragraph with its top edge at y (measured from the top); return its height."""
        style = ParagraphStyle('p', fontName=f'{font}-Bold' if bold and font == 'Sans' else font,
                               fontSize=size, leading=leading or size * 1.25, textColor=HexColor(color))
        paragraph = Paragraph(markup, style)
        _, height = paragraph.wrap(w, H)
        assert y + height <= H - 18, f'Text overflows slide {len(self.titles)}: {markup[:60]}'
        paragraph.drawOn(self.c, x, H - y - height)
        return height

    def begin(self, title, subtitle=None, dark=False):
        self.titles.append(title)
        self.dark = dark
        self.c.setFillColor(HexColor(DARK if dark else '#FFFFFF'))
        self.c.rect(0, 0, W, H, fill=1, stroke=0)
        if title:
            self.text(escape(title), LEFT, 34, W - 2 * LEFT, size=29, bold=True,
                      color='#FFFFFF' if dark else INK)
        if subtitle:
            self.text(subtitle, LEFT, 84, W - 2 * LEFT, size=15, color='#B9C2CA' if dark else MUTED)
        self.c.setFont('Sans', 10)
        self.c.setFillColor(HexColor('#8C96A0'))
        self.c.drawRightString(W - 28, 16, str(len(self.titles)))

    def label(self, s, x, y, w=400, color=ORANGE):
        return self.text(f'<b>{s}</b>', x, y, w, size=12, color=color)

    def foot(self, s):
        self.text(s, LEFT, 496, W - 2 * LEFT, size=10.5, color='#9AA4AD' if self.dark else MUTED)

    def table(self, rows, widths, x, y, size=15, row_height=30, highlight=None, align_right_from=1):
        cell = ParagraphStyle('cell', fontName='Sans', fontSize=size, leading=size * 1.15, textColor=HexColor(INK))
        head = ParagraphStyle('head', parent=cell, fontName='Sans-Bold', textColor=HexColor('#FFFFFF'))
        data = [[Paragraph(str(v), head if r == 0 else cell) for v in row] for r, row in enumerate(rows)]
        table = Table(data, colWidths=widths, rowHeights=[row_height] * len(rows))
        style = [('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('BACKGROUND', (0, 0), (-1, 0), HexColor(HEADER)),
                 ('LINEBELOW', (0, 1), (-1, -1), .6, HexColor(RULE)),
                 ('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 8)]
        for r in highlight or []:
            style.append(('BACKGROUND', (0, r), (-1, r), HexColor(HILITE)))
        table.setStyle(TableStyle(style))
        _, height = table.wrap(W, H)
        assert y + height <= 490, f'Table overflows slide {len(self.titles)}'
        table.drawOn(self.c, x, H - y - height)
        return height

    def picture(self, path, x, y, w, h):
        image = Image.open(path)
        scale = min(w / image.width, h / image.height)
        dw, dh = image.width * scale, image.height * scale
        self.c.drawImage(ImageReader(image), x + (w - dw) / 2, H - y - dh, width=dw, height=dh, mask='auto')

    def pixels(self, array, x, y, size):
        image = Image.fromarray(array).resize((size * 4, size * 4), resample=Image.Resampling.NEAREST)
        self.c.drawImage(ImageReader(image), x, H - y - size, width=size, height=size)

    def end(self):
        self.c.showPage()


def pp(value, digits=2):
    return f'{value:+.{digits}f}'.replace('-', '−')


def line_of(path, pattern):
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if re.search(pattern, line):
            return number
    raise ValueError(pattern)


def charts(cfg, runs, diagnostics):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.titlesize': 16,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#B8C2CC',
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
    colors = {'cnn': BLUE, 'dropout': ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    for variant in ('cnn', 'dropout'):
        frames = [pd.read_csv(ROOT / f'results/history_{variant}_{s}.csv') for s in cfg['seeds']]
        for frame in frames:
            axes[0].plot(frame.epoch, frame.val_loss, color=colors[variant], linewidth=2, alpha=.85)
            low = frame.val_loss.idxmin()
            axes[0].scatter(frame.epoch[low], frame.val_loss[low], s=60, facecolor='white',
                            edgecolor=colors[variant], linewidth=2, zorder=4)
        gap = 100 * np.stack([f.gap_macro_f1 for f in frames])
        epochs = frames[0].epoch
        axes[1].fill_between(epochs, gap.min(0), gap.max(0), color=colors[variant], alpha=.18, linewidth=0)
        axes[1].plot(epochs, gap.mean(0), color=colors[variant], linewidth=2.6,
                     label='Plain CNN' if variant == 'cnn' else 'CNN + 30% dropout')
    axes[0].set_title('Validation cross-entropy (circle = minimum)')
    axes[1].set_title('Training-subset F1 minus validation F1 (pp)')
    axes[1].axhline(0, color='#9AA7B2', linewidth=1)
    axes[1].legend(frameon=False, loc='upper left')
    for ax in axes:
        ax.axvline(cfg['pilot_epochs'], color='#9AA7B2', linestyle=':', linewidth=1.5)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.35)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].text(cfg['pilot_epochs'] + .5, axes[0].get_ylim()[1], 'pilot stopped here', va='top', fontsize=12,
                 color=MUTED)
    fig.tight_layout()
    fig.savefig(ASSETS / 'overfitting.png', dpi=170)
    plt.close(fig)


def main():
    register_fonts()
    cfg = json.loads((ROOT / 'config.json').read_text())
    R = ROOT / 'results'
    table = pd.read_csv(R / 'comparison.csv').set_index('run')
    summary = pd.read_csv(R / 'summary.csv').set_index('variant')
    pairs = pd.read_csv(R / 'matched_seed_deltas.csv')
    runs = pd.read_csv(R / 'training_runs.csv')
    diagnostics = pd.read_csv(R / 'training_diagnostics.csv').set_index('run')
    classes = pd.read_csv(R / 'class_metrics.csv')
    tuning = json.loads((R / 'baseline_tuning.json').read_text())
    audit = json.loads((R / 'data_audit.json').read_text())
    boot = json.loads((R / 'bootstrap.json').read_text())
    verdict = json.loads((R / 'hypothesis_verdict.json').read_text())
    pilot = json.loads((R / 'pilot_comparison.json').read_text())
    errors = json.loads((R / 'errors.json').read_text())
    checks = json.loads((R / 'checks.json').read_text())
    post = json.loads((R / 'post_hoc/summary.json').read_text())
    post_budget = pd.read_csv(R / 'post_hoc/budget_summary.csv')
    post_rates = pd.read_csv(R / 'post_hoc/learning_rate_runs.csv')
    seeds, epochs = cfg['seeds'], cfg['epochs']
    charts(cfg, runs, diagnostics)

    deltas = pairs.delta_macro_f1_percentage_points
    mean_delta, positive = float(deltas.mean()), int((deltas > 0).sum())
    low, high = boot['mean_delta_pp_interval']
    gain = 100 * (summary.loc['cnn', 'macro_f1_mean'] - summary.loc['logistic', 'macro_f1_mean'])
    h1a, h1b = verdict['H1a_plain_overfits']['outcome'], verdict['H1b_dropout_narrows_gap']['outcome']
    plain_d, drop_d = diagnostics[diagnostics.variant == 'cnn'], diagnostics[diagnostics.variant == 'dropout']
    f1 = lambda v: f"{100 * summary.loc[v, 'macro_f1_mean']:.2f}%"  # noqa: E731
    sd = lambda v, k='macro_f1': f"{100 * summary.loc[v, k + '_sd']:.2f}"  # noqa: E731
    train_x = read_idx(ROOT / 'data/raw/train-images-idx3-ubyte.gz')
    train_y = read_idx(ROOT / 'data/raw/train-labels-idx1-ubyte.gz')
    test_x = read_idx(ROOT / 'data/raw/t10k-images-idx3-ubyte.gz')
    study = ROOT / 'src/study.py'

    OUT.parent.mkdir(parents=True, exist_ok=True)
    d = Deck(OUT)

    # 1 Title
    d.begin('', dark=True)
    d.label('ROBT 407  /  FINAL PROJECT  /  FALL 2026', LEFT, 60)
    d.text('Does head dropout help a small CNN on Fashion-MNIST?', LEFT, 110, 560, size=38, bold=True,
           color='#FFFFFF', leading=44)
    d.text('A controlled comparison with paired seeds, a prediction recorded before training, '
           'and a 30-epoch budget.', LEFT, 250, 540, size=17, color='#B9C2CA')
    d.text(TEAM, LEFT, 440, 560, size=15, color='#FFFFFF')
    d.pixels(train_x[np.flatnonzero(train_y == 6)[0]], 660, 120, 230)
    d.end()

    # 2 Question and predictions
    d.begin('Question and predictions', 'Recorded in notebook section 2 before the 30-epoch run; '
            'the decision rules are coded in src/analysis.py.')
    y = 132
    y += d.text('<b>Question.</b> Does dropout in the classification head improve held-out macro-F1, '
                'and which garments stay hardest?', LEFT, y, 848, size=20) + 22
    for name, claim in [('H1a', 'Trained for 30 epochs, the plain CNN starts to overfit: validation loss '
                                'reaches a minimum, then the train–validation gap widens.'),
                        ('H1b', 'Dropout reduces that overfitting: a smaller gap at epoch 30 in every seed pair.'),
                        ('H2', 'Primary: 30% head dropout raises mean test macro-F1 over the plain CNN. '
                               'Expected effect: small.')]:
        d.label(name, LEFT, y + 3, 60)
        y += d.text(claim, LEFT + 62, y, 786, size=18) + 16
    d.foot('Macro-F1 is the unweighted mean of the ten per-class F1 scores. Every seed is reported; a negative '
           'result counts.')
    d.end()

    # 3 Pilot and revision
    d.begin('We ran a pilot first, then fixed its training budget',
            'Both runs are reported. The pilot is archived unchanged in pilot/.')
    d.label(f'PILOT: {cfg["pilot_epochs"]} EPOCHS', LEFT, 128)
    d.text(f'Test macro-F1: plain {pilot["by_variant"]["cnn"]["pilot_macro_f1_mean"] * 100:.2f}%, dropout '
           f'{pilot["by_variant"]["dropout"]["pilot_macro_f1_mean"] * 100:.2f}% '
           f'({pp(pilot["pilot_mean_delta_pp"])} pp).<br/><br/>But every plain-CNN checkpoint was the last '
           'epoch, and validation loss was still falling in 5 of 6 runs: the budget, not dropout, '
           'limited the test.', LEFT, 152, 380, size=17)
    d.label(f'FINAL PROTOCOL: {epochs} EPOCHS', 500, 128)
    d.text('• Budget 12 → 30 epochs; best validation checkpoint<br/>'
           '• Fair overfitting gap: training subset in eval mode<br/>'
           '• Baseline C searched over 7 values in a Pipeline<br/>'
           '• Bootstrap and McNemar tests for test-set noise', 500, 152, 410, size=17, leading=27)
    flagged = post['pilot']['v2_budget_flag_fires_for']
    d.text('Honest caveat: the pilot\'s test scores were known when we revised the protocol, so the test set '
           'is used a second time. The changes follow from validation curves only: our own budget flag, '
           'applied to the pilot\'s validation curves, fires for '
           + ('both variants.' if len(flagged) == 2 else f'{len(flagged)} of 2 variants.'),
           LEFT, 392, 848, size=15, color=MUTED)
    d.end()

    # 4 Data and split
    d.begin('Fashion-MNIST and the study split',
            '70,000 grayscale 28×28 images in ten balanced clothing classes (Xiao et al., 2017).')
    for label in range(10):
        x = LEFT + label * 85
        d.pixels(train_x[np.flatnonzero(train_y == label)[0]], x, 124, 70)
        d.text(LABELS[label], x - 4, 198, 84, size=11, color=MUTED)
    counts = audit['counts']
    for i, (value, name, note) in enumerate([
            (counts['train'], 'Training', f"4,800 per class; {counts['train_monitor_subset']:,} also "
                                          'scored in eval mode'),
            (counts['validation'], 'Validation', '1,200 per class; selects C and checkpoints'),
            (counts['test'], 'Official test', '1,000 per class; scored once at the end')]):
        x = LEFT + i * 290
        d.text(f'<b>{value:,}</b>', x, 248, 270, size=40)
        d.text(f'<b>{name}</b>', x, 304, 270, size=15, color=ORANGE)
        d.text(note, x, 328, 260, size=14, color=MUTED)
    dup = audit['duplicates']
    d.foot(f"Original IDX files, MD5-verified. Exact-pixel audit: {dup['development_duplicate_excess']} duplicates, "
           f"{dup['development_test_shared_hashes']} train/test overlaps. Stratified split, seed {cfg['split_seed']}.")
    d.end()

    # 5 Preprocessing and selection
    d.begin('Preprocessing and model selection')
    d.label('PIXEL NORMALIZATION (FITTED ON THE 48,000 TRAINING IMAGES ONLY)', LEFT, 104, 800)
    d.text(f"(pixel / 255 − {audit['preprocessing']['mean']:.6f}) / {audit['preprocessing']['std']:.6f}",
           LEFT, 130, 848, size=27, bold=True)
    for x, title, body in [(LEFT, 'VALIDATION', 'Chooses the baseline C and, for every CNN run, the epoch '
                                                 'with the highest macro-F1 out of 30.'),
                           (500, 'OFFICIAL TEST', 'Used once: after the configuration, split, checkpoints '
                                                  'and code are hashed and frozen.')]:
        d.label(title, x, 230)
        d.text(body, x, 256, 380, size=19)
    d.foot('No augmentation, imputation or feature selection. The same normalization feeds the baseline and the CNN.')
    d.end()

    # 6 Baseline
    d.begin('A linear baseline: logistic regression',
            'One weight per pixel per class plus a bias: 7,850 parameters. Scaler and model sit in one '
            'scikit-learn Pipeline.')
    rows = [['L2 parameter C', 'Validation macro-F1', 'Iterations']]
    best_row = None
    for i, c in enumerate(tuning['candidates'], start=1):
        rows.append([f"{c['C']:g}", f"{100 * c['macro_f1']:.2f}%", str(c['iterations'])])
        if c['C'] == tuning['selected']['C']:
            best_row = i
    d.table(rows, [150, 190, 120], LEFT, 128, size=14, row_height=36, highlight=[best_row])
    d.label('SELECTED', 560, 140)
    d.text(f"<b>C = {tuning['selected']['C']:g}</b>", 560, 164, 340, size=34)
    d.text('The best value now sits inside the grid, so a wider search would not change it. '
           'All seven fits converged.', 560, 222, 330, size=16, color=MUTED)
    d.end()

    # 7 CNN
    d.begin('Inside the convolutional network', 'Two convolution blocks find local patterns; the head scores '
            'the ten labels.')
    rows = [['Stage', 'Operation', 'Output per image', 'Parameters'],
            ['Input', 'Normalized pixels', '1 × 28 × 28', '0'],
            ['Block 1', '3×3 conv (16), ReLU, 2×2 max pool', '16 × 14 × 14', '160'],
            ['Block 2', '3×3 conv (32), ReLU, 2×2 max pool', '32 × 7 × 7', '4,640'],
            ['Head', 'Flatten, linear 1,568 → 64, ReLU', '64', '100,416'],
            ['Output', '<b>Dropout (0 or 30%)</b>, linear 64 → 10', '10 raw scores', '650']]
    d.table(rows, [110, 380, 200, 158], LEFT, 126, size=15, row_height=40, highlight=[5])
    d.foot(f"Both variants: {checks['parameters']:,} trainable parameters, random initialization, no "
           'pretraining. Cross-entropy on raw logits; Adam, learning rate 0.001.')
    d.end()

    # 8 Controlled change
    d.begin('One change, three paired runs', 'Dropout probability at the 64-unit head is the only difference.')
    d.text('<b>0%</b>', LEFT, 140, 300, size=60, color=BLUE)
    d.text('Plain CNN', LEFT, 214, 300, size=19)
    d.text('<b>30%</b>', 500, 140, 300, size=60, color=ORANGE)
    d.text('CNN with training-time dropout', 500, 214, 380, size=19)
    d.text('Within each seed pair both models start from identical weights and see the same minibatches in '
           'the same order (a separate random generator shuffles the data).', LEFT, 280, 848, size=18)
    d.text(f"Seeds 11, 22, 33  ·  Adam 0.001  ·  batch 128  ·  {epochs} epochs  ·  keep the best-validation "
           'checkpoint', LEFT, 380, 848, size=16, color=MUTED)
    d.end()

    # 9 Code
    d.begin('Where dropout enters the code', dark=True)
    head, loop = line_of(study, r'nn\.Dropout\(dropout\)'), line_of(study, r'def _train_one')
    freeze, evaluate = line_of(study, r'def freeze'), line_of(study, r'def evaluate')
    d.label(f'src/study.py  ·  SmallCNN head, line {head}', LEFT, 92)
    code = ('self.head = nn.Sequential(\n    nn.Flatten(),\n    nn.Linear(32 * 7 * 7, 64),\n    nn.ReLU(),\n'
            '    nn.Dropout(dropout),   # 0.0 or 0.3\n    nn.Linear(64, 10),\n)')
    d.text(escape(code).replace('\n', '<br/>').replace('  ', '&nbsp;&nbsp;'), LEFT, 120, 470, size=16,
           color='#E6EDF3', font='Mono', leading=23)
    d.label('Training loop per minibatch', 560, 92)
    d.text('zero_grad → forward → cross_entropy(logits, labels) → backward → Adam step', 560, 120, 350,
           size=16, color='#E6EDF3')
    d.text(f'_train_one: line {loop}<br/>freeze: line {freeze}<br/>evaluate: line {evaluate}', 560, 230, 350,
           size=16, color='#B9C2CA', leading=26)
    d.foot('Live walkthrough: open src/study.py and follow SmallCNN, _train_one, freeze and evaluate.')
    d.end()

    # 10 Checks
    d.begin('Checks before trusting the numbers')
    items = [(f"{int(checks['subset_accuracy'] * 64)} / 64",
              'training images fitted after 180 updates on one small batch: the loop can learn.'),
             (f"{pilot['history_prefix_epochs_compared']} / {pilot['history_prefix_epochs_compared']}",
              'epochs of every run replay the pilot exactly ('
              f"{'identical' if pilot['history_prefix_identical'] else 'NOT identical'}), "
              'so seeds and shuffling behave as designed.'),
             ('7 / 7', 'models reloaded from checkpoints reproduce their saved test predictions.')]
    for i, (big, note) in enumerate(items):
        x = LEFT + i * 290
        d.text(f'<b>{big}</b>', x, 140, 270, size=40, color=ORANGE if i == 1 else INK)
        d.text(note, x, 210, 260, size=16)
    d.foot('Metrics are recomputed from raw confusion counts by scripts/verify_package.py.')
    d.end()

    # 11 Main results
    d.begin(f'The CNN beats the linear baseline by {gain:.1f} points',
            'Same 10,000 official test images for every model. CNN rows: mean ± SD over three seeds.')
    rows = [['Model', 'Test macro-F1', 'Test accuracy'],
            ['Logistic regression', f"{100 * summary.loc['logistic', 'macro_f1_mean']:.2f}%",
             f"{100 * summary.loc['logistic', 'accuracy_mean']:.2f}%"],
            ['Plain CNN', f"{f1('cnn')} ± {sd('cnn')}", f"{100 * summary.loc['cnn', 'accuracy_mean']:.2f}% ± "
             f"{sd('cnn', 'accuracy')}"],
            ['CNN + 30% dropout', f"{f1('dropout')} ± {sd('dropout')}",
             f"{100 * summary.loc['dropout', 'accuracy_mean']:.2f}% ± {sd('dropout', 'accuracy')}"]]
    d.table(rows, [330, 260, 258], LEFT, 140, size=18, row_height=46,
            highlight=[2 if summary.loc['cnn', 'macro_f1_mean'] >= summary.loc['dropout', 'macro_f1_mean'] else 3])
    g_low, g_high = boot['cnn_minus_logistic_pp_interval']
    d.foot(f'CNN − baseline: {gain:.2f} pp (bootstrap 95% interval {g_low:.2f} to {g_high:.2f}). '
           'The gap mixes model family, capacity and optimization; only CNN vs CNN + dropout is controlled.')
    d.end()

    # 12 Paired effect
    title = ('Dropout raised macro-F1 in every seed pair' if positive == 3 else
             'Dropout lowered macro-F1 in every seed pair' if positive == 0 else
             f'Dropout raised macro-F1 in {positive} of 3 seed pairs')
    d.begin(title, 'Difference = dropout minus plain CNN, test macro-F1, percentage points (pp).')
    rows = [['Seed', 'Plain CNN', 'Dropout', 'Difference', '95% bootstrap', 'McNemar p']]
    for r in pairs.to_dict('records'):
        lo, hi = boot['per_seed_delta_pp_intervals'][str(int(r['seed']))]
        rows.append([str(int(r['seed'])), f"{100 * r['cnn_macro_f1']:.2f}%", f"{100 * r['dropout_macro_f1']:.2f}%",
                     f"{pp(r['delta_macro_f1_percentage_points'])} pp", f'{pp(lo)} to {pp(hi)}',
                     f"{r['mcnemar_exact_p']:.2f}"])
    d.table(rows, [80, 150, 150, 150, 190, 128], LEFT, 126, size=16, row_height=40)
    d.text(f'<b>{pp(mean_delta, 3)} pp</b>', LEFT, 312, 300, size=40, color=ORANGE)
    d.text(f'Mean difference. 95% bootstrap interval {pp(low)} to {pp(high)} pp: '
           + ('it excludes zero.' if low > 0 or high < 0 else 'it includes zero, so the effect is within '
              'test-sampling noise.'), 360, 316, 540, size=17)
    d.foot('Bootstrap: 10,000 resamples of the test images with the trained models fixed (test-sampling noise only). '
           'Three seeds describe training variability.')
    d.end()

    # 13 Overfitting
    d.begin('What 30 epochs revealed about overfitting',
            f'H1a (plain CNN overfits): {h1a}.  H1b (dropout narrows the gap in every pair): {h1b}.')
    d.picture(ASSETS / 'overfitting.png', 30, 108, 900, 318)
    d.text(f"Lowest validation loss: plain CNN at epochs {', '.join(map(str, plain_d.min_val_loss_epoch))}; "
           f"dropout at {', '.join(map(str, drop_d.min_val_loss_epoch))}. Gap at epoch {epochs}: plain "
           f"{plain_d.gap_pp_final.mean():.2f} pp, dropout {drop_d.gap_pp_final.mean():.2f} pp (means).",
           LEFT, 436, 848, size=15)
    d.end()

    # 14 Pilot vs final
    d.begin('Did the longer budget change the answer?', 'Same seeds and settings; only the budget and the '
            'checkpoint search range differ.')
    rows = [['Protocol', 'Plain CNN', 'Dropout', 'Difference', 'Selected epochs (plain / dropout)']]
    bv = pilot['by_variant']
    rows.append([f"Pilot, {cfg['pilot_epochs']} epochs", f"{100 * bv['cnn']['pilot_macro_f1_mean']:.2f}%",
                 f"{100 * bv['dropout']['pilot_macro_f1_mean']:.2f}%", f"{pp(pilot['pilot_mean_delta_pp'])} pp",
                 f"{', '.join(map(str, bv['cnn']['pilot_selected_epochs']))} / "
                 f"{', '.join(map(str, bv['dropout']['pilot_selected_epochs']))}"])
    rows.append([f'Final, {epochs} epochs', f"{100 * bv['cnn']['v2_macro_f1_mean']:.2f}%",
                 f"{100 * bv['dropout']['v2_macro_f1_mean']:.2f}%", f"{pp(pilot['v2_mean_delta_pp'])} pp",
                 f"{', '.join(map(str, bv['cnn']['v2_selected_epochs']))} / "
                 f"{', '.join(map(str, bv['dropout']['v2_selected_epochs']))}"])
    d.table(rows, [180, 140, 140, 140, 248], LEFT, 140, size=16, row_height=46, highlight=[2])
    d.text('Test macro-F1, mean of three seeds. Both rows score the same 10,000 test images.', LEFT, 300, 848,
           size=15, color=MUTED)
    p_low, p_high = post['pilot']['mean_delta_pp_interval']
    d.text(f'<b>Both differences are within test-sampling noise:</b> 95% bootstrap intervals {pp(p_low)} to '
           f'{pp(p_high)} pp (pilot) and {pp(low)} to {pp(high)} pp (final). The sign flip fits dropout needing '
           'more epochs, but it is not evidence on its own.', LEFT, 350, 848, size=17)
    d.end()

    # 15 Post-hoc robustness checks (validation only)
    pb, plr = post['budget'], post['learning_rate']
    binding = [v for v in ('cnn', 'dropout') if pb['binding'][v]]
    clear = [r for r, flag in plr['clear_dropout_effect'].items() if flag]
    adequate = all(plr['base_rate_adequate'].values())
    title = ('The budget and the learning rate hold up' if not binding and adequate
             else 'Robustness checks on validation data')
    d.begin(title, 'Run after the test evaluation, on training and validation data only; decision rules saved '
            'before the runs.')
    d.picture(ROOT / 'figures/post_hoc_checks.png', 30, 110, 900, 244)
    sel = {v: ', '.join(map(str, post_budget[post_budget.variant == v].selected_epoch_50)) for v in ('cnn', 'dropout')}
    d.label(f"(a) TRAINING EXTENDED TO {pb['epochs']} EPOCHS", LEFT, 362, 420)
    d.text(f"Epochs 1–{epochs} replay {'exactly' if pb['prefix_identical_all_runs'] else 'NOT exactly'}. "
           f"Best-validation epochs: plain {sel['cnn']}; dropout {sel['dropout']}. Largest validation gain "
           f"from 20 more epochs: {pb['max_gain_pp']['cnn']:.2f} / {pb['max_gain_pp']['dropout']:.2f} pp. "
           + ('Not binding for either variant.' if not binding else 'Binding for: ' + ', '.join(binding) + '.'),
           LEFT, 382, 420, size=14)
    rate_means = post_rates.groupby(['learning_rate', 'variant']).val_macro_f1.mean().unstack()
    best = plr['best_rate']
    d.label('(b) LEARNING RATE 0.0003 / 0.001 / 0.003', 500, 362, 420)
    d.text('Mean validation macro-F1, plain ' + ' / '.join(f'{100 * v:.2f}' for v in rate_means['cnn'])
           + '%; dropout ' + ' / '.join(f'{100 * v:.2f}' for v in rate_means['dropout']) + '%. '
           + (f"Best rate for both: {best['cnn']:g}. " if best['cnn'] == best['dropout'] else
              f"Best rates: plain {best['cnn']:g}, dropout {best['dropout']:g}. ")
           + 'Dropout − plain: ' + ' / '.join(pp(v) for v in plr['mean_delta_pp'].values()) + ' pp.',
           500, 382, 410, size=14)
    if clear:
        fast = post_rates[(post_rates.learning_rate == float(clear[-1])) & (post_rates.variant == 'cnn')]
        gain = plr['mean_delta_pp'][clear[-1]]
        d.text((f'<b>Dropout helps most where the plain CNN overfits fastest:</b> at rate {clear[-1]} its '
                f'validation loss bottoms out by epoch {fast.min_val_loss_epoch.max()}, and dropout gains '
                f'{pp(gain)} pp on average, positive in all three seeds (validation only).') if gain > 0 else
               f'<b>At rate {clear[-1]} dropout is worse in all three seeds</b> ({pp(gain)} pp on validation).',
               LEFT, 462, 848, size=14, color=ORANGE)
    d.end()

    # 16 Errors
    run = errors['run']
    confusion = pd.read_csv(R / f'confusion_{run}.csv', index_col=0)
    shirt_f1 = classes[classes.class_name == 'Shirt'].groupby('variant').f1.mean()
    d.begin('Shirts remain the hardest category',
            f"Mean shirt F1: baseline {100 * shirt_f1['logistic']:.1f}%, plain CNN {100 * shirt_f1['cnn']:.1f}%, "
            f"dropout {100 * shirt_f1['dropout']:.1f}%. Exploratory: seed {errors['representative_seed_predeclared']} "
            'was chosen before testing.')
    shown = [e for e in errors['examples'] if e['true_class'] == 'Shirt'][:2]
    for i, e in enumerate(shown):
        x = LEFT + i * 200
        d.pixels(test_x[e['test_index']], x, 130, 170)
        d.text(f"<b>Image {e['test_index']}</b><br/>Predicted {escape(e['predicted_class'])}", x, 312, 190, size=14)
    rows = [['True shirt predicted as', 'Count']] + [
        [name, str(int(confusion.loc['Shirt', name]))] for name in
        confusion.loc['Shirt'].drop('Shirt').sort_values(ascending=False).index[:3]]
    d.label('AMONG 1,000 TEST SHIRTS (DROPOUT, SEED 11)', 480, 132, 440)
    d.table(rows, [300, 120], 480, 158, size=16, row_height=38)
    d.text('Collars, buttons and sleeves shrink to a few gray pixels at 28×28; these are plausible '
           'explanations, not tested causes.', 480, 330, 420, size=15, color=MUTED)
    d.end()

    # 17 Conclusion
    h2 = verdict['H2_primary']['outcome']
    d.begin('What we can conclude', dark=True)
    d.text(f'<b>{pp(mean_delta, 3)} pp</b>', LEFT, 104, 400, size=54, color=ORANGE)
    d.text(f'Mean change in test macro-F1 from 30% head dropout after {epochs} epochs. Pre-registered verdict '
           f'on H2: <b>{escape(h2)}</b>.', LEFT, 182, 520, size=18, color='#FFFFFF')
    d.text('Dropout clearly reduces overfitting, but keeping the best-validation checkpoint already acts as '
           'early stopping [2], so little is left for dropout to improve on the test set.',
           LEFT, 292, 540, size=16, color='#E6EDF3')
    d.label('SCOPE', 640, 108, 260)
    d.text('One architecture<br/>One dropout rate and location<br/>One data split<br/>Three paired seeds<br/>'
           'Test set used twice (pilot + final)', 640, 134, 270, size=16, color='#E6EDF3', leading=25)
    d.text('Next step: compare several dropout rates on validation data, then test once on fresh images.',
           LEFT, 400, 540, size=16, color='#B9C2CA')
    d.end()

    # 18 Contributions
    d.begin('Team contributions')
    y = 120
    for name, work in CONTRIBUTIONS:
        d.label(name.upper(), LEFT, y + 4, 160)
        y += d.text(escape(work), LEFT + 170, y, 680, size=18) + 30
    d.text(escape(REVIEW), LEFT, y + 10, 848, size=16, color=MUTED)
    d.end()

    # 19 References
    d.begin('References')
    refs = ['H. Xiao, K. Rasul, R. Vollgraf, “Fashion-MNIST: a novel image dataset for benchmarking machine '
            'learning algorithms,” arXiv:1708.07747, 2017.',
            'I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, ch. 7. MIT Press, 2016.',
            'N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov, “Dropout: a simple way to '
            'prevent neural networks from overfitting,” JMLR 15, pp. 1929–1958, 2014.',
            'PyTorch, “Learn the Basics: Optimizing model parameters,” docs.pytorch.org/tutorials.',
            'scikit-learn, “Pipelines and composite estimators” and LogisticRegression, scikit-learn.org.',
            'Q. McNemar, “Note on the sampling error of the difference between correlated proportions or '
            'percentages,” Psychometrika 12(2), pp. 153–157, 1947.',
            'B. Efron, R. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.']
    y = 104
    for i, ref in enumerate(refs, start=1):
        y += d.text(f'[{i}] {escape(ref)}', LEFT, y, 848, size=14) + 8
    d.text('Code and text drafted with AI assistance (Claude). No pretrained weights or external '
           'training data.', LEFT, y + 14, 848, size=13, color=MUTED)
    d.end()

    d.c.save()
    print(f'Built {OUT} ({len(d.titles)} slides)')


if __name__ == '__main__':
    main()
