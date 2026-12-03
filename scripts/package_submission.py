"""Build output/ROBT407_code.zip: code, notebooks, results, report sources and final PDFs.

Excludes raw data, virtual environments, caches, the assignment PDF and private notes. The build
stops while any '[TO COMPLETE' marker remains in the report, README, notebooks or PDFs; pass
--draft to build anyway (the archive is then named ROBT407_code_DRAFT.zip).
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MARKER = '[TO COMPLETE'
INCLUDE = {
    '.': ['README.md', 'requirements.txt', 'config.json'],
    'src': ['*.py'],
    'scripts': ['*.py'],
    'notebooks': ['fashion_mnist.ipynb', 'fashion_mnist.executed.ipynb', 'fashion_mnist.verified.ipynb',
                  'post_hoc_checks.ipynb', 'post_hoc_checks.executed.ipynb'],
    'results': ['*.json', '*.csv', '*.npz'],
    'results/post_hoc': ['**/*.json', '**/*.csv', '*.log'],
    'checkpoints': ['*.pt', '*.joblib'],
    'figures': ['*.pdf', '*.png'],
    'report': ['report.tex', 'IEEEtran.cls'],
    'report/generated': ['*.tex', '*.pdf', '*.png'],
    'pilot': ['README.md'],
    'pilot/results': ['*.json', '*.csv', '*.npz'],
    'verification': ['*.json', '*.csv', '*.ipynb'],
    'output/pdf': ['report.pdf', 'slides.pdf'],
    'docs': ['code_provenance.md'],
    'tools': ['setup_tectonic.py', 'compile_latex.sh', 'LATEX_TOOLCHAIN.md', 'TECTONIC-LICENSE',
              'IEEEtran-LPPL.txt'],
}
REQUIRED = ['README.md', 'requirements.txt', 'config.json', 'notebooks/fashion_mnist.executed.ipynb',
            'results/comparison.csv', 'results/frozen_protocol.json', 'results/post_hoc/summary.json',
            'notebooks/post_hoc_checks.executed.ipynb', 'report/report.tex',
            'output/pdf/report.pdf', 'output/pdf/slides.pdf']


def unfinished(paths):
    """Files that still contain the team-completion marker."""
    found = []
    for path in paths:
        if path.suffix == '.pdf':
            text = ''.join(page.get_text() for page in pymupdf.open(path))
        else:
            text = path.read_text(errors='ignore')
        if MARKER in text:
            found.append(str(path.relative_to(ROOT)))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--draft', action='store_true', help='Build even if completion markers remain.')
    args = parser.parse_args()

    paths = set()
    for folder, patterns in INCLUDE.items():
        for pattern in patterns:
            paths.update(p for p in (ROOT / folder).glob(pattern) if p.is_file())
    paths = sorted(p for p in paths if p.name != 'progress.json')
    for rel in REQUIRED:
        assert ROOT / rel in paths, f'Missing required file: {rel}'

    pending = unfinished([p for p in paths if p.suffix in {'.tex', '.md', '.ipynb', '.pdf'}
                          and p.parts[-2] in {'report', 'notebooks', 'pdf', ROOT.name}])
    if pending and not args.draft:
        raise SystemExit('Team details still to complete in: ' + ', '.join(pending)
                         + '\nFill them in, rebuild the PDFs, or pass --draft.')

    archive = ROOT / ('output/ROBT407_code_DRAFT.zip' if args.draft else 'output/ROBT407_code.zip')
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in paths:
            bundle.write(path, 'robt407-fashion-mnist/' + str(path.relative_to(ROOT)))
        bundle.writestr('robt407-fashion-mnist/MANIFEST.sha256.json', json.dumps(manifest, indent=2) + '\n')
    print(f'{archive}: {len(paths) + 1} entries, {archive.stat().st_size / 1e6:.2f} MB')
    if pending:
        print('DRAFT - still to complete:', ', '.join(pending))


if __name__ == '__main__':
    main()
