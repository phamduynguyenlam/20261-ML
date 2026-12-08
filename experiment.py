"""Reproducibility, acquisition validation and atomic round checkpoints."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from contextlib import contextmanager

import numpy as np
import torch


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def validate_query(indices, n, labeled):
    indices = np.asarray(indices)
    if indices.ndim != 1 or len(indices) != n or indices.dtype.kind not in 'iu':
        raise ValueError(f'Acquisition must return exactly {n} integer indices')
    if np.any(indices < 0) or np.any(indices >= len(labeled)):
        raise ValueError('Acquisition returned an index outside the pool')
    if len(np.unique(indices)) != n or labeled[indices].any():
        raise ValueError('Acquisition returned duplicate or already labeled indices')
    return indices


def data_fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, str(array.dtype))).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def acquisition_rng(seed, round_index):
    """Reconstruct a stream per round without advancing the training RNG."""
    training_state = rng_state()
    try:
        seed_everything((seed + 1000003 * round_index + 0xBA1D) % (2 ** 32))
        yield
    finally:
        restore_rng(training_state)


def write_results(directory, history):
    target = Path(directory) / 'metrics.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(target)


def save_round(directory, strategy, config, fingerprint, history, selections,
               pool_state=None, bandit=None, bandit_history=None):
    target = Path(directory) / 'checkpoint.pt'
    temporary = target.with_suffix('.pt.tmp')
    checkpoint = {
        'config': config,
        'fingerprint': fingerprint,
        'model': {k: v.detach().cpu() for k, v in strategy.clf.state_dict().items()},
        'labeled': strategy.idxs_lb.copy(),
        'history': history,
        'selections': selections,
        'rng': rng_state(),
        'pool_state': pool_state.state_dict() if pool_state is not None else None,
        'bandit': bandit.state_dict() if bandit is not None else None,
        'bandit_history': bandit_history,
    }
    torch.save(checkpoint, temporary)
    temporary.replace(target)
    write_results(directory, history)
    selection_path = Path(directory) / 'selections.json'
    temporary = selection_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(selections, indent=2), encoding='utf-8')
    temporary.replace(selection_path)
    if bandit_history is not None:
        history_path = Path(directory) / 'bandit_history.json'
        temporary = history_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(bandit_history, indent=2), encoding='utf-8')
        temporary.replace(history_path)


def validate_resume(saved, config, fingerprint):
    mutable = {'resume', 'output', 'path', 'rounds', 'nEnd', 'device'}
    legacy_defaults = {
        'val_per_round': 0,
        'bandit_hidden': 32,
        'bandit_lr': 0.001,
        'bandit_epsilon': 0.2,
        'bandit_warmup': 5,
        'bandit_updates': 10,
    }
    changes = [
        key for key in config
        if key not in mutable
        and saved['config'].get(key, legacy_defaults.get(key)) != config[key]
    ]
    if changes:
        raise ValueError('Resume configuration differs: ' + ', '.join(changes))
    if saved['fingerprint'] != fingerprint:
        raise ValueError('Resume dataset/pool differs from checkpoint')
