"""Diagnostics for redundancy among newly acquired training examples."""

import numpy as np
import torch
from torch.nn import functional as F


def batch_nearest_neighbor_distances(embeddings):
    """Euclidean nearest-neighbor distances after L2 normalization.

    The result has one value per selected example; self matches are excluded.
    A singleton batch has no within-batch neighbor and returns an empty array.
    """
    values = torch.as_tensor(embeddings, dtype=torch.float64).detach().cpu()
    if values.ndim != 2:
        raise ValueError('Batch embeddings must be a matrix')
    if not torch.isfinite(values).all():
        raise FloatingPointError('Non-finite batch embeddings')
    if len(values) < 2:
        return np.empty(0, dtype=np.float64)
    normalized = F.normalize(values, p=2, dim=1)
    distances = torch.cdist(normalized, normalized, p=2)
    distances.fill_diagonal_(torch.inf)
    result = distances.min(dim=1).values.numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite batch nearest-neighbor distance')
    return result


def batch_diversity_metrics(embeddings):
    distances = batch_nearest_neighbor_distances(embeddings)
    return dict(
        batch_nn_distance_mean=float(distances.mean()) if len(distances) else None,
        batch_nn_distance_median=float(np.median(distances)) if len(distances) else None,
        batch_nn_distance_min=float(distances.min()) if len(distances) else None,
    )
