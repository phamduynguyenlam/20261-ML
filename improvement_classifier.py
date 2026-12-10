"""Online classifier and replay buffer for conditional improvement learning."""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F


class ImprovementClassifier(nn.Module):
    def __init__(self, input_dim, hidden=32):
        super().__init__()
        if input_dim < 1 or hidden < 1:
            raise ValueError('input_dim and hidden must be positive')
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)

    @torch.no_grad()
    def predict(self, features):
        return self(features).sigmoid()


def compute_improvement_targets(embeddings, probabilities, labels, mode='median'):
    """Estimate leave-one-out last-layer gradient alignment for a queried batch."""
    if mode not in ('median', 'sign'):
        raise ValueError(f'Unsupported improvement target mode: {mode}')
    if embeddings.ndim != 2 or probabilities.ndim != 2 or labels.ndim != 1:
        raise ValueError('Expected embeddings/probabilities matrices and a labels vector')
    batch_size, classes = probabilities.shape
    if batch_size != len(embeddings) or batch_size != len(labels):
        raise ValueError('Batch dimensions of embeddings, probabilities, and labels differ')
    if classes < 2:
        raise ValueError('At least two classes are required')
    if labels.numel() and ((labels < 0).any() or (labels >= classes).any()):
        raise ValueError('Label outside probability class range')
    if not torch.isfinite(embeddings).all() or not torch.isfinite(probabilities).all():
        raise FloatingPointError('Non-finite inputs for improvement targets')
    if (probabilities < 0).any():
        raise ValueError('Probabilities must be nonnegative')
    if batch_size < 2:
        return None, None

    labels = labels.to(device=probabilities.device, dtype=torch.long)
    embeddings = embeddings.to(device=probabilities.device, dtype=probabilities.dtype)
    residual = probabilities - F.one_hot(labels, num_classes=classes).to(probabilities.dtype)
    gradients = (residual.unsqueeze(2) * embeddings.unsqueeze(1)).flatten(start_dim=1)
    summed_gradient = gradients.sum(dim=0)
    utilities = ((gradients * summed_gradient).sum(dim=1) - gradients.square().sum(dim=1)) / (batch_size - 1)
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite improvement utilities')
    threshold = utilities.median() if mode == 'median' else utilities.new_zeros(())
    targets = (utilities > threshold).to(dtype=torch.float32)
    return utilities, targets


class ImprovementReplayBuffer:
    VERSION = 'ocil-replay-v1'

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity = int(capacity)
        self.entries = deque(maxlen=self.capacity)

    def __len__(self):
        return len(self.entries)

    def add(self, features, targets, utilities, round_index):
        if features.ndim != 2 or targets.ndim != 1 or utilities.ndim != 1:
            raise ValueError('Replay entries must contain a feature matrix and target vectors')
        if len(features) != len(targets) or len(features) != len(utilities):
            raise ValueError('Replay feature and target batch sizes differ')
        if not torch.isfinite(features).all() or not torch.isfinite(targets).all() or not torch.isfinite(utilities).all():
            raise FloatingPointError('Replay entries must be finite')
        if ((targets != 0) & (targets != 1)).any():
            raise ValueError('Replay targets must be binary')
        for feature, target, utility in zip(features, targets, utilities):
            self.entries.append({
                'features': feature.detach().cpu().float().clone(),
                'target': target.detach().cpu().float().clone(),
                'utility': utility.detach().cpu().float().clone(),
                'round': int(round_index),
            })

    def tensors(self):
        if not self.entries:
            raise ValueError('Cannot read an empty improvement replay buffer')
        return (
            torch.stack([entry['features'] for entry in self.entries]),
            torch.stack([entry['target'] for entry in self.entries]),
        )

    def state_dict(self):
        return {
            'version': self.VERSION,
            'capacity': self.capacity,
            'entries': [
                {key: value.clone() if torch.is_tensor(value) else value
                 for key, value in entry.items()}
                for entry in self.entries
            ],
        }

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION or state.get('capacity') != self.capacity:
            raise ValueError('Incompatible improvement replay buffer state')
        entries = state.get('entries')
        if not isinstance(entries, list) or len(entries) > self.capacity:
            raise ValueError('Invalid improvement replay buffer entries')
        restored = deque(maxlen=self.capacity)
        for entry in entries:
            if set(entry) != {'features', 'target', 'utility', 'round'}:
                raise ValueError('Invalid improvement replay entry')
            restored.append({
                'features': torch.as_tensor(entry['features']).detach().cpu().float().clone(),
                'target': torch.as_tensor(entry['target']).detach().cpu().float().clone(),
                'utility': torch.as_tensor(entry['utility']).detach().cpu().float().clone(),
                'round': int(entry['round']),
            })
        self.entries = restored
