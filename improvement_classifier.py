"""Online classifier and replay buffer for conditional improvement learning."""
from collections import deque
import math

import torch
from torch import nn
from torch.nn import functional as F


def improvement_targets_from_utilities(utilities, mode='median'):
    if mode not in ('median', 'sign'):
        raise ValueError(f'Unsupported improvement target mode: {mode}')
    if utilities.ndim != 1:
        raise ValueError('Expected a one-dimensional utility vector')
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite improvement utilities')
    threshold = (
        utilities.median()
        if mode == 'median' and len(utilities)
        else utilities.new_zeros(())
    )
    return (utilities > threshold).to(dtype=torch.float32)


def standardize_regression_utilities(utilities):
    if utilities.ndim != 1:
        raise ValueError('Expected a one-dimensional utility vector')
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite improvement utilities')
    standard_deviation = utilities.std(unbiased=False)
    standardized = (utilities - utilities.mean()) / (standard_deviation + 1e-8)
    return standardized, standard_deviation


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


@torch.no_grad()
def compute_full_batch_loo_utilities(
        batch_embeddings, batch_probabilities, batch_labels,
        reference_embeddings, reference_probabilities, reference_labels,
        learning_rate=0.01):
    """Measure each batch point against the previously labeled reference set."""
    if (batch_embeddings.ndim != 2 or batch_probabilities.ndim != 2
            or batch_labels.ndim != 1 or reference_embeddings.ndim != 2
            or reference_probabilities.ndim != 2 or reference_labels.ndim != 1):
        raise ValueError('Expected embedding/probability matrices and label vectors')
    batch_size, classes = batch_probabilities.shape
    reference_size = len(reference_labels)
    if batch_size != len(batch_embeddings) or batch_size != len(batch_labels):
        raise ValueError('Batch dimensions of embeddings, probabilities, and labels differ')
    if (reference_size != len(reference_embeddings)
            or reference_size != len(reference_probabilities)):
        raise ValueError('Reference dimensions of embeddings, probabilities, and labels differ')
    if batch_size < 1 or reference_size < 1:
        raise ValueError('Batch and previously labeled reference set must be non-empty')
    if classes < 2:
        raise ValueError('At least two classes are required')
    if reference_probabilities.shape[1] != classes:
        raise ValueError('Batch and reference probability class counts differ')
    if batch_embeddings.shape[1] != reference_embeddings.shape[1]:
        raise ValueError('Batch and reference embedding dimensions differ')
    if (not batch_embeddings.is_floating_point()
            or not batch_probabilities.is_floating_point()
            or not reference_embeddings.is_floating_point()
            or not reference_probabilities.is_floating_point()):
        raise ValueError('Embeddings and probabilities must be floating point')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Virtual learning rate must be finite and positive')
    if ((batch_labels < 0).any() or (batch_labels >= classes).any()
            or (reference_labels < 0).any()
            or (reference_labels >= classes).any()):
        raise ValueError('Label outside probability class range')
    if (not torch.isfinite(batch_embeddings).all()
            or not torch.isfinite(batch_probabilities).all()
            or not torch.isfinite(reference_embeddings).all()
            or not torch.isfinite(reference_probabilities).all()):
        raise FloatingPointError('Non-finite inputs for full-batch LOO utilities')
    if (batch_probabilities < 0).any() or (reference_probabilities < 0).any():
        raise ValueError('Probabilities must be nonnegative')

    device = batch_probabilities.device
    dtype = batch_probabilities.dtype
    batch_labels = batch_labels.to(device=device, dtype=torch.long)
    reference_labels = reference_labels.to(device=device, dtype=torch.long)
    batch_embeddings = batch_embeddings.to(device=device, dtype=dtype)
    reference_embeddings = reference_embeddings.to(device=device, dtype=dtype)
    reference_probabilities = reference_probabilities.to(device=device, dtype=dtype)

    augmented_batch = torch.cat((
        batch_embeddings,
        torch.ones(batch_size, 1, device=device, dtype=dtype),
    ), dim=1)
    augmented_reference = torch.cat((
        reference_embeddings,
        torch.ones(reference_size, 1, device=device, dtype=dtype),
    ), dim=1)
    residual = batch_probabilities - F.one_hot(
        batch_labels, num_classes=classes
    ).to(dtype)
    reference_batch_similarity = augmented_reference @ augmented_batch.T
    summed_gradient_updates = reference_batch_similarity @ residual

    reference_logits = reference_probabilities.clamp_min(
        torch.finfo(dtype).tiny
    ).log()
    full_batch_logits = reference_logits - learning_rate * (
        summed_gradient_updates / batch_size
    )
    full_batch_loss = F.cross_entropy(full_batch_logits, reference_labels)
    leave_one_out_losses = torch.empty(batch_size, device=device, dtype=dtype)

    if batch_size == 1:
        leave_one_out_losses[0] = F.cross_entropy(
            reference_logits, reference_labels
        )
    else:
        chunk_size = 16
        for start in range(0, batch_size, chunk_size):
            stop = min(start + chunk_size, batch_size)
            omitted_updates = (
                reference_batch_similarity[:, start:stop].T.unsqueeze(2)
                * residual[start:stop].unsqueeze(1)
            )
            leave_one_out_updates = (
                summed_gradient_updates.unsqueeze(0) - omitted_updates
            ) / (batch_size - 1)
            leave_one_out_logits = (
                reference_logits.unsqueeze(0)
                - learning_rate * leave_one_out_updates
            )
            leave_one_out_losses[start:stop] = F.cross_entropy(
                leave_one_out_logits.reshape(-1, classes),
                reference_labels.repeat(stop - start),
                reduction='none',
            ).reshape(stop - start, reference_size).mean(dim=1)

    utilities = leave_one_out_losses - full_batch_loss
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite full-batch LOO utilities')
    return utilities


@torch.no_grad()
def compute_sequential_prefix_utilities(
        batch_embeddings, batch_probabilities, batch_labels,
        reference_embeddings, reference_probabilities, reference_labels,
        learning_rate=0.01, head_has_bias=False, steps=1):
    """Marginal archive CE reduction along the queried order, with fixed 1/B scale."""
    batch_size, classes = batch_probabilities.shape
    if (batch_size < 1 or classes < 2 or len(batch_embeddings) != batch_size
            or len(batch_labels) != batch_size or len(reference_labels) < 1
            or len(reference_embeddings) != len(reference_labels)
            or len(reference_probabilities) != len(reference_labels)
            or reference_probabilities.shape[1] != classes
            or batch_embeddings.shape[1] != reference_embeddings.shape[1]):
        raise ValueError('Invalid sequential-prefix batch/reference dimensions')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Virtual learning rate must be finite and positive')
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('Virtual steps must be a positive integer')
    tensors = (batch_embeddings, batch_probabilities, reference_embeddings,
               reference_probabilities)
    if not all(torch.isfinite(value).all() for value in tensors):
        raise FloatingPointError('Non-finite sequential-prefix inputs')
    if ((batch_probabilities < 0).any() or (reference_probabilities < 0).any()
            or (batch_labels < 0).any() or (batch_labels >= classes).any()
            or (reference_labels < 0).any() or (reference_labels >= classes).any()):
        raise ValueError('Invalid sequential-prefix probabilities or labels')
    device = batch_probabilities.device
    dtype = torch.float64
    embeddings = batch_embeddings.to(device=device, dtype=dtype)
    references = reference_embeddings.to(device=device, dtype=dtype)
    probabilities = batch_probabilities.to(device=device, dtype=dtype)
    reference_probabilities = reference_probabilities.to(device=device, dtype=dtype)
    labels = batch_labels.to(device=device, dtype=torch.long)
    reference_labels = reference_labels.to(device=device, dtype=torch.long)
    residual = probabilities - F.one_hot(labels, num_classes=classes).to(dtype)
    logits = reference_probabilities.clamp_min(torch.finfo(dtype).tiny).log()
    previous_loss = F.cross_entropy(logits, reference_labels)
    utilities = torch.empty(batch_size, dtype=dtype, device=device)
    if steps > 1:
        base_batch_logits = probabilities.clamp_min(torch.finfo(dtype).tiny).log()
        base_reference_logits = logits
        one_hot = F.one_hot(labels, num_classes=classes).to(dtype)
        for prefix in range(1, batch_size + 1):
            delta_weights = torch.zeros(classes, embeddings.shape[1], dtype=dtype, device=device)
            delta_bias = torch.zeros(classes, dtype=dtype, device=device)
            for _ in range(steps):
                virtual_logits = base_batch_logits[:prefix] + embeddings[:prefix] @ delta_weights.T
                if head_has_bias:
                    virtual_logits = virtual_logits + delta_bias
                current_residual = virtual_logits.softmax(dim=1) - one_hot[:prefix]
                delta_weights -= (learning_rate / batch_size) * (current_residual.T @ embeddings[:prefix])
                if head_has_bias:
                    delta_bias -= (learning_rate / batch_size) * current_residual.sum(dim=0)
            reference_logits = base_reference_logits + references @ delta_weights.T
            if head_has_bias:
                reference_logits = reference_logits + delta_bias
            loss = F.cross_entropy(reference_logits, reference_labels)
            utilities[prefix - 1] = previous_loss - loss
            previous_loss = loss
        if not torch.isfinite(utilities).all():
            raise FloatingPointError('Non-finite sequential-prefix utilities')
        return utilities
    for index in range(batch_size):
        similarity = references @ embeddings[index]
        if head_has_bias:
            similarity = similarity + 1
        logits = logits - (learning_rate / batch_size) * similarity[:, None] * residual[index]
        loss = F.cross_entropy(logits, reference_labels)
        utilities[index] = previous_loss - loss
        previous_loss = loss
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite sequential-prefix utilities')
    return utilities


class ImprovementReplayBuffer:
    VERSION = 'ocil-replay-v1'

    def __init__(self, capacity, version=None):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity = int(capacity)
        self.version = version or self.VERSION
        self.entries = deque(maxlen=self.capacity)

    def __len__(self):
        return len(self.entries)

    def add(self, features, targets, utilities, round_index, scores=None):
        if features.ndim != 2 or targets.ndim != 1 or utilities.ndim != 1:
            raise ValueError('Replay entries must contain a feature matrix and target vectors')
        if len(features) != len(targets) or len(features) != len(utilities):
            raise ValueError('Replay feature and target batch sizes differ')
        if not torch.isfinite(features).all() or not torch.isfinite(targets).all() or not torch.isfinite(utilities).all():
            raise FloatingPointError('Replay entries must be finite')
        if scores is not None and len(scores) != len(features):
            raise ValueError('Replay scores do not match features')
        for position, (feature, target, utility) in enumerate(zip(features, targets, utilities)):
            entry = {
                'features': feature.detach().cpu().float().clone(),
                'target': target.detach().cpu().float().clone(),
                'utility': utility.detach().cpu().float().clone(),
                'round': int(round_index),
            }
            if scores is not None:
                entry['position'] = position
                entry['score'] = float(scores[position])
            self.entries.append(entry)

    def tensors(self):
        if not self.entries:
            raise ValueError('Cannot read an empty improvement replay buffer')
        return (
            torch.stack([entry['features'] for entry in self.entries]),
            torch.stack([entry['target'] for entry in self.entries]),
        )

    def state_dict(self):
        return {
            'version': self.version,
            'capacity': self.capacity,
            'entries': [
                {key: value.clone() if torch.is_tensor(value) else value
                 for key, value in entry.items()}
                for entry in self.entries
            ],
        }

    def load_state_dict(self, state):
        if state.get('version') != self.version or state.get('capacity') != self.capacity:
            raise ValueError('Incompatible improvement replay buffer state')
        entries = state.get('entries')
        if not isinstance(entries, list) or len(entries) > self.capacity:
            raise ValueError('Invalid improvement replay buffer entries')
        restored = deque(maxlen=self.capacity)
        for entry in entries:
            expected = {'features', 'target', 'utility', 'round'}
            if self.version != self.VERSION:
                expected |= {'position', 'score'}
            if set(entry) != expected:
                raise ValueError('Invalid improvement replay entry')
            item = {
                'features': torch.as_tensor(entry['features']).detach().cpu().float().clone(),
                'target': torch.as_tensor(entry['target']).detach().cpu().float().clone(),
                'utility': torch.as_tensor(entry['utility']).detach().cpu().float().clone(),
                'round': int(entry['round']),
            }
            if self.version != self.VERSION:
                item['position'] = int(entry['position'])
                item['score'] = float(entry['score'])
            restored.append(item)
        self.entries = restored
