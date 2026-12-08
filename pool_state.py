"""Deterministic train/validation pool partition and label reveal state."""

import numpy as np


class PoolState:
    def __init__(self, n_pool, seed, n_start, original_indices=None, val_fraction=0.2):
        if n_pool < 2:
            raise ValueError('Pool must contain at least two samples')
        if not 0 < val_fraction < 1:
            raise ValueError('val_fraction must be between zero and one')
        if n_start < 1:
            raise ValueError('n_start must be positive')

        if original_indices is None:
            original_indices = np.arange(n_pool, dtype=np.int64)
        original_indices = np.asarray(original_indices)
        if (original_indices.ndim != 1 or len(original_indices) != n_pool
                or original_indices.dtype.kind not in 'iu'
                or len(np.unique(original_indices)) != n_pool):
            raise ValueError('original_indices must be unique integer indices for the pool')

        split_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x51A7]))
        permutation = split_rng.permutation(n_pool)
        validation_size = int(round(n_pool * val_fraction))
        validation_size = min(max(validation_size, 1), n_pool - 1)

        self.original_indices = original_indices.astype(np.int64, copy=True)
        self.train_positions = permutation[:-validation_size].astype(np.int64)
        self.validation_positions = permutation[-validation_size:].astype(np.int64)
        if n_start > len(self.train_positions):
            raise ValueError('n_start exceeds the training candidate pool')
        self.train_original_indices = self.original_indices[self.train_positions]
        self.validation_order = self.original_indices[self.validation_positions]
        self.train_mask = np.zeros(len(self.train_positions), dtype=bool)
        self.validation_cursor = 0

        initial_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x1A17]))
        self.initial_train_indices = initial_rng.permutation(len(self.train_positions))[:n_start]
        self.train_mask[self.initial_train_indices] = True
        self._position_by_original = {
            int(original): position for position, original in enumerate(self.original_indices)
        }

    @property
    def labels_train(self):
        return int(self.train_mask.sum())

    @property
    def labels_val(self):
        return self.validation_cursor

    @property
    def labels_total(self):
        return self.labels_train + self.labels_val

    @property
    def train_remaining(self):
        return int((~self.train_mask).sum())

    @property
    def validation_remaining(self):
        return len(self.validation_order) - self.validation_cursor

    @property
    def initial_train_original_indices(self):
        return self.train_original_indices[self.initial_train_indices].copy()

    @property
    def validation_original_indices(self):
        return self.validation_order[:self.validation_cursor].copy()

    def reveal_training(self, indices):
        indices = self._validate_local_indices(indices, len(self.train_mask), 'training')
        if self.train_mask[indices].any():
            raise ValueError('Cannot reveal already labeled training samples')
        self.train_mask[indices] = True
        return self.train_original_indices[indices].copy()

    def reveal_next_validation(self, n):
        if n < 0 or n > self.validation_remaining:
            raise ValueError('Invalid validation reveal size')
        start = self.validation_cursor
        self.validation_cursor += n
        return self.validation_order[start:self.validation_cursor].copy()

    def positions_for_original(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError('Original indices must be a one-dimensional integer array')
        try:
            return np.asarray(
                [self._position_by_original[int(index)] for index in indices],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError('Original index is outside the truncated pool') from error

    def state_dict(self):
        return {
            'original_indices': self.original_indices.copy(),
            'train_positions': self.train_positions.copy(),
            'validation_positions': self.validation_positions.copy(),
            'train_mask': self.train_mask.copy(),
            'validation_cursor': self.validation_cursor,
            'initial_train_indices': self.initial_train_indices.copy(),
        }

    def load_state_dict(self, state):
        for key in ('original_indices', 'train_positions', 'validation_positions',
                    'initial_train_indices'):
            if not np.array_equal(getattr(self, key), state[key]):
                raise ValueError(f'Checkpoint pool partition differs: {key}')
        train_mask = np.asarray(state['train_mask'])
        cursor = state['validation_cursor']
        if train_mask.dtype != np.bool_ or train_mask.shape != self.train_mask.shape:
            raise ValueError('Invalid checkpoint training mask')
        if not isinstance(cursor, int) or not 0 <= cursor <= len(self.validation_order):
            raise ValueError('Invalid checkpoint validation cursor')
        if not train_mask[self.initial_train_indices].all():
            raise ValueError('Checkpoint is missing initial training labels')
        self.train_mask = train_mask.copy()
        self.validation_cursor = cursor

    @staticmethod
    def _validate_local_indices(indices, size, name):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError(f'{name.capitalize()} indices must be one-dimensional integers')
        if (indices < 0).any() or (indices >= size).any():
            raise ValueError(f'{name.capitalize()} index outside pool')
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f'{name.capitalize()} indices contain duplicates')
        return indices.astype(np.int64, copy=False)
