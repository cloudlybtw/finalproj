"""Compact 2x2 report panel of the first four documented error examples (presentation only)."""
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

from src.data import read_idx  # noqa: E402


def main():
    images = read_idx(ROOT / 'data/raw/t10k-images-idx3-ubyte.gz')
    examples = json.loads((ROOT / 'results/errors.json').read_text())['examples'][:4]
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.3))
    for ax, item in zip(axes.flat, examples):
        ax.imshow(images[item['test_index']], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(f"True: {item['true_class']}\nPred.: {item['predicted_class']}", fontsize=7, pad=3)
        ax.set_xlabel(f"Index {item['test_index']} | pair count {item['pair_count']}", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(pad=.3, w_pad=.8, h_pad=1.2)
    out = ROOT / 'report/generated'
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'errors_grid.pdf', bbox_inches='tight')
    fig.savefig(out / 'errors_grid.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', out / 'errors_grid.pdf')


if __name__ == '__main__':
    main()
