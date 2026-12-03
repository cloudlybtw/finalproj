"""Controlled Fashion-MNIST experiment (protocol v2).

Fitting and model selection read only the training and validation partitions.
Test predictions are produced once, by `Study.evaluate`, after `Study.freeze`
has recorded SHA-256 hashes of everything that determines them.
"""
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from torch import nn

from src.data import prepare, save_json


class SmallCNN(nn.Module):
    """Two convolution/ReLU/max-pool blocks and a 64-unit head.

    The only difference between the two compared variants is `dropout`, the
    probability of zeroing each of the 64 hidden head activations in training mode.
    """

    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # N x 16 x 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # N x 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # N x 32 x 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # N x 32 x 7 x 7
        )
        self.head = nn.Sequential(
            nn.Flatten(),                                 # N x 1568
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(dropout),                          # identity in eval mode
            nn.Linear(64, 10),                            # raw logits for cross-entropy
        )

    def forward(self, x):
        return self.head(self.features(x))


class GlobalStandardizer(BaseEstimator, TransformerMixin):
    """Scale uint8 pixels to [0, 1], then standardize with one training mean and SD.

    This is the same scalar normalization the CNN uses. Inside the baseline
    Pipeline it is fitted only on the data passed to `fit` (the training partition).
    """

    def fit(self, X, y=None):
        pixels = np.asarray(X, dtype=np.float64) / 255
        self.mean_, self.std_ = float(pixels.mean()), float(pixels.std())
        return self

    def transform(self, X):
        return (np.asarray(X).astype(np.float32) / 255 - self.mean_) / self.std_


def metrics(y_true, y_pred):
    """Accuracy, macro-F1 (primary) and balanced accuracy."""
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred))}


def seed_all(seed):
    """Seed Python, NumPy and the global PyTorch generator (initialization, dropout)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(images, mean, std):
    """uint8 N x 28 x 28 -> normalized float32 N x 1 x 28 x 28."""
    return torch.from_numpy((images.astype(np.float32) / 255 - mean) / std).unsqueeze(1)


@torch.inference_mode()
def predict(model, x, y=None, batch=512):
    """Evaluation-mode predictions and, if labels are given, mean cross-entropy."""
    model.eval()
    predictions, loss = [], 0.0
    for start in range(0, len(x), batch):
        logits = model(x[start:start + batch])
        predictions.append(logits.argmax(1).numpy())
        if y is not None:
            loss += nn.functional.cross_entropy(
                logits, y[start:start + batch], reduction='sum').item()
    return np.concatenate(predictions), loss / len(x)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Study:
    """Runs checks, baseline search, paired CNN training, freeze and test evaluation."""

    def __init__(self, root=Path('.')):
        self.root = Path(root).resolve()
        self.cfg = json.loads((self.root / 'config.json').read_text())
        for folder in ('results', 'checkpoints', 'figures'):
            (self.root / folder).mkdir(exist_ok=True)
        torch.set_num_threads(self.cfg['threads'])
        torch.use_deterministic_algorithms(True)
        self.d = prepare(self.root, self.cfg)
        mean, std = self.d['mean'], self.d['std']
        self.x = to_tensor(self.d['train_x'], mean, std)
        self.y = torch.from_numpy(self.d['train_y'].astype(np.int64))
        self.vx = to_tensor(self.d['val_x'], mean, std)
        self.vy = torch.from_numpy(self.d['val_y'].astype(np.int64))
        # Positions of the monitor subset inside the (sorted) training partition.
        position = np.searchsorted(self.d['train_index'], self.d['monitor_index'])
        self.mx, self.my = self.x[position], self.y[position]

    def hardware(self):
        """Record interpreter, library versions and hardware."""
        packages = ['torch', 'scikit-learn', 'numpy', 'pandas', 'matplotlib', 'scipy',
                    'nbformat', 'nbclient', 'ipykernel']
        info = {'python': sys.version, 'platform': platform.platform(),
                'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                'torch_threads': torch.get_num_threads(), 'device': 'cpu',
                'cuda_available': torch.cuda.is_available(),
                'mps_available': torch.backends.mps.is_available(),
                'versions': {name: version(name) for name in packages}}
        for key, command in [('cpu_model', ['sysctl', '-n', 'machdep.cpu.brand_string']),
                             ('memory_bytes', ['sysctl', '-n', 'hw.memsize'])]:
            try:
                info[key] = subprocess.check_output(
                    command, text=True, stderr=subprocess.DEVNULL).strip()
            except (FileNotFoundError, subprocess.CalledProcessError):
                info[key] = 'unavailable'
        save_json(self.root / 'results/environment.json', info)
        return info

    def checks(self):
        """One-batch shape/loss/gradient checks, a small-subset fit, and pairing checks."""
        seed_all(407)
        model = SmallCNN()
        xb, yb = self.x[:64], self.y[:64]
        shapes, hooks = {}, []
        for name, module in model.named_modules():
            if name and not list(module.children()):
                hooks.append(module.register_forward_hook(
                    lambda mod, inp, out, n=name: shapes.setdefault(n, list(out.shape)) and None))
        logits = model(xb)
        for hook in hooks:
            hook.remove()
        assert logits.shape == (64, 10)
        assert yb.dtype == torch.int64 and yb.min() >= 0 and yb.max() < 10
        loss = nn.functional.cross_entropy(logits, yb)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
        initial = float(loss.detach())

        # Can the network fit 64 images? (A learning check, not a held-out score.)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg['learning_rate'])
        for _ in range(180):
            model.train()
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        predicted, final = predict(model, xb, yb)
        subset_accuracy = float(accuracy_score(yb, predicted))
        assert subset_accuracy >= 0.95 and final < 0.2 * initial, (subset_accuracy, final)

        # Paired variants start from identical weights; dropout is the only difference.
        seed_all(11)
        plain = SmallCNN(0.0)
        seed_all(11)
        dropped = SmallCNN(self.cfg['dropout'])
        assert all(torch.equal(a, b) for a, b in zip(plain.parameters(), dropped.parameters()))
        plain.eval()
        dropped.eval()
        assert torch.equal(plain(xb), dropped(xb))      # dropout is off in eval mode
        dropped.train()
        assert not torch.equal(dropped(xb), dropped(xb))  # and stochastic in train mode

        monitor = set(self.d['monitor_index'])
        assert len(monitor) == self.cfg['monitor_size'] and not monitor & set(self.d['val_index'])
        result = {
            'status': 'PASS', 'input_shape': list(xb.shape), 'output_shape': list(logits.shape),
            'labels': 'int64, 0..9', 'finite_loss': initial, 'finite_gradients': True,
            'subset_samples': 64, 'subset_steps': 180, 'subset_accuracy': subset_accuracy,
            'subset_final_loss': final, 'paired_initial_weights_equal': True,
            'dropout_off_in_eval': True, 'dropout_stochastic_in_train': True,
            'monitor_subset_inside_train_and_disjoint_from_validation': True,
            'parameters': sum(p.numel() for p in plain.parameters()), 'layer_shapes': shapes}
        save_json(self.root / 'results/checks.json', result)
        return result

    def baseline(self):
        """Validation search over C for a Pipeline(standardizer, logistic regression)."""
        X = self.d['train_x'].reshape(len(self.d['train_x']), -1)
        V = self.d['val_x'].reshape(len(self.d['val_x']), -1)
        rows, best, best_model, selected = [], -1.0, None, None
        for c in self.cfg['baseline_C']:
            model = Pipeline([
                ('scale', GlobalStandardizer()),
                ('logistic', LogisticRegression(C=c, solver='lbfgs',
                                                max_iter=self.cfg['baseline_max_iter'],
                                                tol=self.cfg['baseline_tol']))])
            start = time.perf_counter()
            with threadpool_limits(limits=self.cfg['threads']), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model.fit(X, self.d['train_y'])
            row = {'C': c, 'seconds': time.perf_counter() - start,
                   'iterations': int(model['logistic'].n_iter_.max()),
                   'converged': not any(issubclass(w.category, ConvergenceWarning)
                                        for w in caught),
                   **metrics(self.d['val_y'], model.predict(V))}
            rows.append(row)
            print('Baseline validation', row, flush=True)
            if row['macro_f1'] > best:  # ties keep the smaller C (stronger regularization)
                best, best_model, selected = row['macro_f1'], model, row
        assert all(r['converged'] for r in rows), 'A baseline candidate did not converge.'
        scaler = best_model['scale']
        assert (scaler.mean_, scaler.std_) == (self.d['mean'], self.d['std'])
        position = [r['C'] for r in rows].index(selected['C'])
        joblib.dump(best_model, self.root / 'checkpoints/logistic.joblib')
        save_json(self.root / 'results/baseline_tuning.json', {
            'candidates': rows, 'selected': selected,
            'selected_is_interior': 0 < position < len(rows) - 1,
            'parameters': int(best_model['logistic'].coef_.size
                              + best_model['logistic'].intercept_.size),
            'total_seconds': sum(r['seconds'] for r in rows),
            'scaler': {'mean': scaler.mean_, 'std': scaler.std_,
                       'matches_cnn_normalization': True}})
        return pd.DataFrame(rows)

    def train_cnns(self):
        """Train both variants with each seed for the full budget; keep the best checkpoint."""
        summaries = []
        for variant, drop in [('cnn', 0.0), ('dropout', self.cfg['dropout'])]:
            for seed in self.cfg['seeds']:
                summaries.append(self._train_one(variant, drop, seed))
        table = pd.DataFrame(summaries)
        table.to_csv(self.root / 'results/training_runs.csv', index=False)
        return table

    def _train_one(self, variant, drop, seed):
        seed_all(seed)  # same initial weights for both variants of a seed
        model = SmallCNN(drop)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg['learning_rate'],
                                     weight_decay=self.cfg['weight_decay'])
        # Dedicated shuffle generator: dropout masks cannot change the minibatch order.
        generator = torch.Generator().manual_seed(seed)
        best, best_epoch, state, rows = -1.0, None, None, []
        fit_seconds = monitor_seconds = 0.0
        for epoch in range(1, self.cfg['epochs'] + 1):
            start = time.perf_counter()
            model.train()
            order = torch.randperm(len(self.x), generator=generator)
            total, seen_y, seen_p = 0.0, [], []
            for batch in order.split(self.cfg['batch_size']):
                optimizer.zero_grad(set_to_none=True)
                logits = model(self.x[batch])
                loss = nn.functional.cross_entropy(logits, self.y[batch])
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
                seen_y.extend(self.y[batch].tolist())
                seen_p.extend(logits.detach().argmax(1).tolist())
            val_pred, val_loss = predict(model, self.vx, self.vy)
            val = metrics(self.vy, val_pred)
            fit_seconds += time.perf_counter() - start

            start = time.perf_counter()  # diagnostic only: same weights, eval mode
            mon_pred, mon_loss = predict(model, self.mx, self.my)
            mon = metrics(self.my, mon_pred)
            monitor_seconds += time.perf_counter() - start

            row = {'epoch': epoch,
                   'train_loss_online': total / len(self.x),
                   'train_macro_f1_online': f1_score(seen_y, seen_p, average='macro'),
                   'val_loss': val_loss, 'val_macro_f1': val['macro_f1'],
                   'val_accuracy': val['accuracy'],
                   'train_eval_loss': mon_loss, 'train_eval_macro_f1': mon['macro_f1'],
                   'train_eval_accuracy': mon['accuracy'],
                   'gap_macro_f1': mon['macro_f1'] - val['macro_f1']}
            rows.append(row)
            save_json(self.root / 'results/progress.json', {'variant': variant, 'seed': seed, **row})
            if val['macro_f1'] > best:  # strict: the earliest epoch wins ties
                best, best_epoch, state = val['macro_f1'], epoch, copy.deepcopy(model.state_dict())
            print(f'{variant} seed={seed} epoch={epoch:2d} train_loss={row["train_loss_online"]:.4f}'
                  f' val_loss={val_loss:.4f} val_f1={val["macro_f1"]:.5f}'
                  f' gap={100 * row["gap_macro_f1"]:+.2f}pp', flush=True)
        torch.save(state, self.root / f'checkpoints/{variant}_{seed}.pt')
        history = pd.DataFrame(rows)
        history.to_csv(self.root / f'results/history_{variant}_{seed}.csv', index=False)
        return {'variant': variant, 'seed': seed, 'dropout': drop,
                'selected_epoch': best_epoch, 'val_macro_f1': best,
                'min_val_loss_epoch': int(history.loc[history.val_loss.idxmin(), 'epoch']),
                'train_seconds': fit_seconds, 'monitor_seconds': monitor_seconds,
                'epochs': self.cfg['epochs'],
                'parameters': sum(p.numel() for p in model.parameters())}

    def freeze(self):
        """Hash every file that determines the test predictions, before computing them."""
        paths = ([self.root / 'config.json', self.root / 'results/split_indices.npz']
                 + sorted((self.root / 'checkpoints').glob('*'))
                 + sorted((self.root / 'src').glob('*.py')))
        record = {
            'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
            'test_metrics_consulted_for_v2_decisions': False,
            'disclosure': 'Pilot test results (12-epoch protocol) were known when this '
                          'protocol was written; see pilot/README.md.',
            'config': self.cfg,
            'selected_baseline': json.loads(
                (self.root / 'results/baseline_tuning.json').read_text())['selected'],
            'selected_cnns': pd.read_csv(self.root / 'results/training_runs.csv').to_dict('records'),
            'sha256': {str(p.relative_to(self.root)): sha256(p) for p in paths}}
        save_json(self.root / 'results/frozen_protocol.json', record)
        return record

    def evaluate(self):
        """Check the frozen hashes, then predict the official test set with all seven models."""
        frozen = json.loads((self.root / 'results/frozen_protocol.json').read_text())
        for rel, digest in frozen['sha256'].items():
            assert sha256(self.root / rel) == digest, f'Changed after freeze: {rel}'
        test_x = to_tensor(self.d['test_x'], self.d['mean'], self.d['std'])
        y = self.d['test_y']
        saved = {'test_index': np.arange(len(y)), 'y_true': y}
        tuning = json.loads((self.root / 'results/baseline_tuning.json').read_text())
        logistic = joblib.load(self.root / 'checkpoints/logistic.joblib')
        saved['logistic'] = logistic.predict(self.d['test_x'].reshape(len(y), -1))
        rows = [{'run': 'logistic', 'variant': 'logistic', 'seed': None, 'selected_epoch': None,
                 'train_seconds': tuning['selected']['seconds'], 'parameters': tuning['parameters'],
                 'val_macro_f1': tuning['selected']['macro_f1'],
                 **metrics(y, saved['logistic'])}]
        for run in pd.read_csv(self.root / 'results/training_runs.csv').to_dict('records'):
            name = f'{run["variant"]}_{run["seed"]}'
            model = SmallCNN(run['dropout'])
            model.load_state_dict(torch.load(self.root / f'checkpoints/{name}.pt', weights_only=True))
            saved[name], _ = predict(model, test_x)
            rows.append({'run': name, **{k: run[k] for k in ['variant', 'seed', 'selected_epoch',
                                                              'train_seconds', 'parameters',
                                                              'val_macro_f1']},
                         **metrics(y, saved[name])})
        np.savez_compressed(self.root / 'results/test_predictions.npz', **saved)
        table = pd.DataFrame(rows)
        table.to_csv(self.root / 'results/comparison.csv', index=False)
        return table


def verify_saved(root=Path('.'), check_checkpoints=False):
    """Recompute every reported test metric from saved predictions (optionally from checkpoints)."""
    root = Path(root)
    frozen = json.loads((root / 'results/frozen_protocol.json').read_text())
    for rel, digest in frozen['sha256'].items():
        assert sha256(root / rel) == digest, f'Frozen provenance mismatch: {rel}'
    saved = np.load(root / 'results/test_predictions.npz')
    table = pd.read_csv(root / 'results/comparison.csv')
    assert np.array_equal(saved['test_index'], np.arange(10000))
    checked = []
    for row in table.to_dict('records'):
        computed = metrics(saved['y_true'], saved[row['run']])
        assert all(abs(computed[k] - row[k]) < 1e-12 for k in computed), row['run']
        checked.append(row['run'])
    assert len(checked) == 7 and set(saved['y_true']) == set(range(10))
    if check_checkpoints:
        study = Study(root)
        test_x = to_tensor(study.d['test_x'], study.d['mean'], study.d['std'])
        assert np.array_equal(study.d['test_y'], saved['y_true'])
        for row in table.to_dict('records'):
            if row['variant'] == 'logistic':
                model = joblib.load(root / 'checkpoints/logistic.joblib')
                again = model.predict(study.d['test_x'].reshape(10000, -1))
            else:
                model = SmallCNN(0.0 if row['variant'] == 'cnn' else study.cfg['dropout'])
                model.load_state_dict(torch.load(root / f'checkpoints/{row["run"]}.pt',
                                                 weights_only=True))
                again, _ = predict(model, test_x)
            assert np.array_equal(again, saved[row['run']]), row['run']
    return {'status': 'PASS', 'frozen_hashes_match': True, 'prediction_rows': 10000,
            'runs_recomputed': checked, 'all_metrics_match_at_1e_12': True,
            'checkpoint_predictions_identical': check_checkpoints}
