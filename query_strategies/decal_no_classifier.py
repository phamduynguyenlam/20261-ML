"""Entropy-based DECAL ablation without an acquisition classifier."""
import numpy as np
import torch

from .strategy import Strategy


def entropy_sampling_probabilities(entropy, exploration):
    weights = np.asarray(entropy, dtype=np.float64)
    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError('Entropy weights must be a non-empty vector')
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise FloatingPointError('Invalid DECAL entropy weights')
    if not np.isfinite(exploration) or not 0 <= exploration <= 1:
        raise ValueError('Exploration probability must be in [0, 1]')

    total = weights.sum()
    probabilities = (
        np.full(len(weights), 1.0 / len(weights))
        if total <= 0 else weights / total
    )
    return (
        (1.0 - exploration) * probabilities
        + exploration / len(weights)
    )


class DecalNoClassifierStrategy(Strategy):
    VERSION = 'decal-no-classifier-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.warmup_rounds = args['ocil_warmup_rounds']
        self.exploration = args['ocil_exploration']
        self.completed_rounds = 0

    def _sampling_probabilities(self, entropy):
        exploration = (
            self.exploration
            if self.completed_rounds >= self.warmup_rounds else 0.0
        )
        return entropy_sampling_probabilities(entropy, exploration)

    @torch.no_grad()
    def query(self, n):
        unlabeled = np.flatnonzero(~self.idxs_lb)
        if n < 0 or n > len(unlabeled):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.array([], dtype=int)

        dummy_targets = torch.zeros(len(unlabeled), dtype=torch.long)
        probabilities = self.predict_prob(self.X[unlabeled], dummy_targets)
        if (probabilities.ndim != 2 or len(probabilities) != len(unlabeled)
                or probabilities.shape[1] != self.n_classes
                or not torch.isfinite(probabilities).all()
                or (probabilities < 0).any()):
            raise FloatingPointError('Invalid DECAL task-classifier probabilities')
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)
        entropy = entropy.detach().cpu().numpy().astype(np.float64)

        selected = []
        available_mask = np.ones(len(unlabeled), dtype=bool)
        for _ in range(n):
            available = np.flatnonzero(available_mask)
            sampling_probabilities = self._sampling_probabilities(entropy[available])
            chosen = int(np.random.choice(available, p=sampling_probabilities))
            selected.append(chosen)
            available_mask[chosen] = False

        self.completed_rounds += 1
        return unlabeled[np.asarray(selected, dtype=np.int64)]

    def state_dict(self):
        return {
            'version': self.VERSION,
            'completed_rounds': self.completed_rounds,
        }

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION:
            raise ValueError('Incompatible DECAL w/o Classifier checkpoint version')
        completed_rounds = int(state['completed_rounds'])
        if completed_rounds < 0:
            raise ValueError('Invalid DECAL w/o Classifier checkpoint counter')
        self.completed_rounds = completed_rounds
