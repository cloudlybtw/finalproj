"""Fashion-MNIST: download, audit and fixed partitions.

Reads the original 2017 IDX release by Xiao, Rasul and Vollgraf directly (no
TorchVision dependency). Every file is checked against the MD5 published by the
dataset authors, so the exact bytes are identified even if the repository changes.
"""
import gzip
import hashlib
import json
import ssl
import struct
import urllib.request
from pathlib import Path

import certifi
import numpy as np
from sklearn.model_selection import train_test_split

LABELS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
FILES = {  # MD5 values published in the authors' repository README
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}
BASE = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'


def save_json(path, obj):
    """Write strict JSON (NaN/inf rejected), creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def download(root=Path('.')):
    """Fetch the four IDX files over verified HTTPS and check their MD5 values."""
    raw = Path(root) / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    for name, md5 in FILES.items():
        path = raw / name
        if not path.exists():
            print('Downloading', name, flush=True)
            with urllib.request.urlopen(BASE + name, context=context, timeout=180) as response:
                path.write_bytes(response.read())
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f'Checksum failure for {name}; delete it and download again.')
    return raw


def read_idx(path):
    """Parse an IDX file, checking that the payload matches the header's size."""
    data = gzip.decompress(Path(path).read_bytes())
    magic = struct.unpack('>I', data[:4])[0]
    if magic == 2051:  # images: count, rows, columns
        count, rows, cols = struct.unpack('>III', data[4:16])
        payload, shape = data[16:], (count, rows, cols)
    elif magic == 2049:  # labels: count
        count = struct.unpack('>I', data[4:8])[0]
        payload, shape = data[8:], (count,)
    else:
        raise ValueError(f'{path}: unknown IDX magic number {magic}')
    if len(payload) != int(np.prod(shape)):
        raise ValueError(f'{path}: {len(payload)} payload bytes, header declares {np.prod(shape)}')
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy()


def image_hashes(images):
    """SHA-256 of each image's raw pixel bytes (exact-duplicate detection)."""
    return np.array([hashlib.sha256(image.tobytes()).hexdigest() for image in images])


def prepare(root, cfg):
    """Audit the data, apply the inclusion policy, and save the fixed partitions.

    Policy (fixed before any model comparison): keep the full official test set;
    drop development images whose exact pixels appear in test; drop development
    hash groups with conflicting labels; keep the lowest original index of each
    remaining exact-duplicate group; then make one stratified train/validation
    split. A stratified training subset (`train_monitor`) is reserved purely for
    evaluation-mode monitoring of training fit; it is still used for training.
    """
    root = Path(root)
    raw = download(root)
    x = read_idx(raw / 'train-images-idx3-ubyte.gz')
    y = read_idx(raw / 'train-labels-idx1-ubyte.gz')
    x_test = read_idx(raw / 't10k-images-idx3-ubyte.gz')
    y_test = read_idx(raw / 't10k-labels-idx1-ubyte.gz')
    assert x.shape == (60000, 28, 28) and x_test.shape == (10000, 28, 28)
    assert len(y) == len(x) and len(y_test) == len(x_test)
    labels_out_of_range = int((y > 9).sum() + (y_test > 9).sum())  # uint8 cannot be negative
    assert labels_out_of_range == 0 and set(y) == set(y_test) == set(range(10))

    dev_hashes, test_hashes = image_hashes(x), image_hashes(x_test)
    test_set = set(test_hashes)
    groups = {}
    for index, digest in enumerate(dev_hashes):  # insertion order: lowest index first
        groups.setdefault(digest, []).append(index)
    conflicts = {digest for digest, members in groups.items() if len(set(y[members])) > 1}
    eligible = np.array([members[0] for digest, members in groups.items()
                         if digest not in test_set and digest not in conflicts])

    train, val = train_test_split(eligible, test_size=cfg['validation_fraction'],
                                  random_state=cfg['split_seed'], stratify=y[eligible])
    train, val = np.sort(train), np.sort(val)
    monitor, _ = train_test_split(train, train_size=cfg['monitor_size'],
                                  random_state=cfg['split_seed'], stratify=y[train])
    monitor = np.sort(monitor)
    overlap = (set(dev_hashes[train]) & set(dev_hashes[val])) | \
              ((set(dev_hashes[train]) | set(dev_hashes[val])) & test_set)
    assert not overlap and set(monitor) <= set(train)

    pixels = x[train].astype(np.float64) / 255  # normalization fitted on training images only
    mean, std = float(pixels.mean()), float(pixels.std())
    np.savez_compressed(root / 'results/split_indices.npz', train=train, validation=val,
                        test=np.arange(len(y_test)), train_monitor=monitor)

    audit = {
        'dataset': 'Fashion-MNIST 2017 original release', 'source': BASE, 'md5': FILES,
        'labels': dict(enumerate(LABELS)),
        'original_train': len(y), 'official_test': len(y_test),
        'counts': {'train': len(train), 'validation': len(val), 'test': len(y_test),
                   'train_monitor_subset': len(monitor)},
        'class_counts': {name: np.bincount(labels, minlength=10).tolist() for name, labels in [
            ('original_train', y), ('train', y[train]), ('validation', y[val]),
            ('test', y_test), ('train_monitor_subset', y[monitor])]},
        'completeness': {
            'idx_payload_matches_header': True,  # read_idx raises otherwise
            'labels_outside_0_9': labels_out_of_range,
            'note': 'IDX stores fixed-size uint8 records, so a pixel or label cannot be '
                    'individually missing; completeness is the payload-size check above.'},
        'pixel_dtype': str(x.dtype),
        'pixel_range': {'development': [int(x.min()), int(x.max())],
                        'test': [int(x_test.min()), int(x_test.max())]},
        'duplicates': {
            'development_duplicate_excess': len(x) - len(groups),
            'test_duplicate_excess': len(x_test) - len(test_set),
            'development_test_shared_hashes': len(set(dev_hashes) & test_set),
            'development_conflicting_label_groups': len(conflicts),
            'development_excluded_total': len(x) - len(eligible),
            'cross_partition_hash_overlap_after_split': len(overlap)},
        'policy': cfg['duplicate_policy'],
        'preprocessing': {'mean': mean, 'std': std, 'fit_partition': 'train only',
                          'operation': '(uint8/255 - mean)/std'},
        'split_seed': cfg['split_seed'],
        'grouping_limit': 'No object/person IDs supplied; exact pixel hashes only. '
                          'Near duplicates and unseen acquisition dependence may remain.',
    }
    save_json(root / 'results/data_audit.json', audit)
    return {'train_x': x[train], 'train_y': y[train], 'val_x': x[val], 'val_y': y[val],
            'test_x': x_test, 'test_y': y_test, 'train_index': train, 'val_index': val,
            'monitor_index': monitor, 'mean': mean, 'std': std, 'audit': audit}
