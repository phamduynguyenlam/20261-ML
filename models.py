"""Models and pool-consistent dropout for posterior predictive acquisition."""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConsistentDropout(nn.Dropout):
    """Ordinary training dropout; one shared feature mask per MC sample."""

    def __init__(self, p=0.5):
        super().__init__(p)
        self._mc_enabled = False
        self._mc_mask = None

    def forward(self, x):
        if not self._mc_enabled:
            return super().forward(x)
        if self.p == 0:
            return x
        if self._mc_mask is None:
            self._mc_mask = torch.empty((1, *x.shape[1:]), device=x.device, dtype=x.dtype)
            self._mc_mask.bernoulli_(1 - self.p).div_(1 - self.p)
        if self._mc_mask.shape[1:] != x.shape[1:]:
            raise ValueError('Feature shape changed inside one MC posterior sample')
        return x * self._mc_mask


@contextmanager
def mc_dropout(model):
    """Yield a function that starts the next sample; always discard mask caches.

    Evaluation transforms and a stable input feature shape are required. Ordinary
    Dropout layers are rejected rather than silently producing inconsistent masks.
    """
    modules = list(model.modules())
    dropout_types = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                     nn.AlphaDropout, nn.FeatureAlphaDropout)
    drops = [m for m in modules if isinstance(m, dropout_types) and m.p > 0]
    if not drops or any(not isinstance(m, ConsistentDropout) for m in drops):
        raise ValueError('MC acquisition requires nonzero ConsistentDropout layers')
    if any(m._mc_enabled for m in drops):
        raise RuntimeError('Nested MC dropout contexts are not supported')
    states = [m.training for m in modules]

    def next_sample():
        for layer in drops:
            layer._mc_mask = None

    try:
        model.eval()  # In particular, BatchNorm never updates during acquisition.
        for layer in drops:
            layer._mc_enabled = True
        next_sample()
        yield next_sample
    finally:
        for layer in drops:
            layer._mc_enabled = False
            layer._mc_mask = None
        for module, training in zip(modules, states):
            module.training = training


class LinearModel(nn.Module):
    def __init__(self, dim, num_classes=10, dropout=0.0):
        super().__init__()
        self.dim = int(np.prod(dim))
        self.lm = nn.Linear(self.dim, num_classes)
        self.dropout = ConsistentDropout(dropout)

    def forward(self, x):
        embedding = x.reshape(-1, self.dim)
        return self.lm(self.dropout(embedding)), embedding

    def get_embedding_dim(self):
        return self.dim


class MLP(nn.Module):
    def __init__(self, dim, emb_size=128, num_classes=10, dropout=0.0, use_nonlin=True):
        super().__init__()
        self.dim = int(np.prod(dim))
        self.embSize = emb_size
        self.lm1 = nn.Linear(self.dim, emb_size)
        self.linear = nn.Linear(emb_size, num_classes, bias=False)
        self.useNonLin = use_nonlin
        self.dropout = ConsistentDropout(dropout)

    def forward(self, x):
        embedding = self.lm1(x.reshape(-1, self.dim))
        if self.useNonLin:
            embedding = F.relu(embedding)
        return self.linear(self.dropout(embedding)), embedding

    def get_embedding_dim(self):
        return self.embSize
