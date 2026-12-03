"""Execute a project notebook in a fresh kernel and keep every visible output.

    python scripts/run_notebook.py --mode train     # fit, freeze, test once (writes *.executed.ipynb)
    python scripts/run_notebook.py --mode verify    # replay saved evidence (writes *.verified.ipynb)
    python scripts/run_notebook.py --mode post_hoc  # validation-only robustness checks, from saved runs

The kernel is launched with the current interpreter, so no global kernelspec is needed.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {'train': 'notebooks/fashion_mnist.ipynb', 'verify': 'notebooks/fashion_mnist.ipynb',
          'post_hoc': 'notebooks/post_hoc_checks.ipynb'}
DEFAULT_OUTPUT = {'train': 'notebooks/fashion_mnist.executed.ipynb',
                  'verify': 'notebooks/fashion_mnist.verified.ipynb',
                  'post_hoc': 'notebooks/post_hoc_checks.executed.ipynb'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=list(SOURCE), default='train')
    parser.add_argument('--output', help='Path for the executed notebook (default depends on mode).')
    args = parser.parse_args()
    output = ROOT / (args.output or DEFAULT_OUTPUT[args.mode])

    os.environ['FASHION_MODE'] = args.mode
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp/matplotlib')
    os.environ['IPYTHONDIR'] = str(ROOT / 'tmp/ipython')
    notebook = nbformat.read(ROOT / SOURCE[args.mode], as_version=4)
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(notebook, timeout=7200, km=manager, record_timing=True,
                            resources={'metadata': {'path': str(ROOT)}})
    try:
        client.execute()
    finally:  # save whatever ran, including a failing cell's traceback
        output.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, output)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)

    code_cells = [c for c in notebook.cells if c.cell_type == 'code']
    report = {'mode': args.mode, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'notebook': str(output.relative_to(ROOT)), 'code_cells': len(code_cells),
              'executed_cells': sum(c.execution_count is not None for c in code_cells),
              'error_outputs': sum(o.output_type == 'error' for c in code_cells for o in c.outputs),
              'outputs_retained': sum(len(c.outputs) for c in code_cells),
              'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    (ROOT / f'results/notebook_{args.mode}_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Executed {args.mode} notebook: {output}')


if __name__ == '__main__':
    main()
