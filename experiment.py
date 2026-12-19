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
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in history for key in row)))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(target)


def save_round(directory, strategy, config, fingerprint, history, selections,
               pool_state=None, acquisition=None, acquisition_history=None,
               improvement_state=None, strategy_state=None):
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
        'acquisition': acquisition.state_dict() if acquisition is not None else None,
        'acquisition_history': acquisition_history,
        'improvement_state': (improvement_state.state_dict()
                              if improvement_state is not None else None),
    }
    if strategy_state is not None:
        checkpoint['strategy_state'] = strategy_state.state_dict()
    torch.save(checkpoint, temporary)
    temporary.replace(target)
    write_results(directory, history)
    selection_path = Path(directory) / 'selections.json'
    temporary = selection_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(selections, indent=2), encoding='utf-8')
    temporary.replace(selection_path)
    if acquisition_history is not None:
        history_path = Path(directory) / 'acquisition_history.json'
        temporary = history_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(acquisition_history, indent=2), encoding='utf-8')
        temporary.replace(history_path)


def validate_resume(saved, config, fingerprint):
    mutable = {'resume', 'output', 'path', 'rounds', 'nEnd', 'device'}
    saved_config = saved.get('config', {})
    if config.get('alg') == 'decal' and saved_config.get('alg') == 'ocil':
        saved_config = dict(saved_config)
        saved_config['alg'] = 'decal'
    if saved.get('bandit') is not None or saved_config.get('alg') == 'bandit':
        raise ValueError('Legacy bandit checkpoint is incompatible with neural acquisition; start a new run')
    if (config.get('alg') == 'acquisition'
            and saved_config.get('acquisition_version') != config.get('acquisition_version')):
        raise ValueError('Acquisition checkpoint uses a different policy objective; start a new run')
    legacy_defaults = {'val_per_round': 0, 'acq_hidden': 32, 'acq_lr': 0.001,
                       'acq_temperature': 1.0, 'acq_baseline_decay': 0.9,
                       'ocil_hidden': 32, 'ocil_lr': 0.001, 'ocil_epochs': 10,
                       'ocil_replay_size': 2048, 'ocil_minibatch': 64,
                       'ocil_warmup_rounds': 3, 'ocil_target': 'median',
                       'ocil_floor': 0.2, 'ocil_exploration': 0.1,
                       'ocil_selection': 'badge',
                       'ocil_use_labeled_distance': 1,
                       'ocil_prior': 'badge', 'ocil_guidance_power': 1.0,
                       'ocil_virtual_lr': 0.01, 'ocil_top_k': 100,
                       'ocil_objective': 'classification',
                       'ocil_batch_context': 'none', 'ocil_reference': 'archive',
                       'ocil_future_rounds': 3, 'ocil_history_states': 3,
                       'ocil_observe_per_query': False, 'ocil_virtual_steps': 1}
    legacy_defaults['ocil_utility'] = (
        'alignment' if saved_config.get('alg') in ('ocil', 'decal')
        and 'ocil_utility' not in saved_config else 'loo'
    )
    legacy_defaults['ocil_acquisition_version'] = (
        'entropy-topk-classifier-sampling-v1'
        if saved_config.get('ocil_prior') == 'entropy-topk'
        else 'standard-prior-v1'
    )
    changes = [
        key for key in config
        if key not in mutable
        and saved_config.get(key, legacy_defaults.get(key)) != config[key]
    ]
    if changes:
        raise ValueError('Resume configuration differs: ' + ', '.join(changes))
    if saved['fingerprint'] != fingerprint:
        raise ValueError('Resume dataset/pool differs from checkpoint')
