"""Entropy prior reweighted by label-marginalized virtual entropy reduction."""
import math

import numpy as np
import torch

from .prior_advantage import kl_limited_tilt
from .strategy import Strategy


@torch.no_grad()
def expected_entropy_reduction(
        candidate_embeddings, candidate_probabilities,
        reference_embeddings, reference_probabilities,
        learning_rate=0.01, head_has_bias=False):
    """Expected pool-entropy reduction after a virtual single-point head step.

    Hypothetical labels are integrated with the current predictive distribution.
    The reference pool is unlabeled; no oracle labels enter this score.
    """
    n, classes = candidate_probabilities.shape
    if (n < 1 or classes < 2 or len(candidate_embeddings) != n
            or len(reference_embeddings) < 1
            or reference_probabilities.shape != (len(reference_embeddings), classes)
            or candidate_embeddings.shape[1] != reference_embeddings.shape[1]
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('Invalid lookahead dimensions or learning rate')
    dtype = torch.float64
    device = candidate_probabilities.device
    candidate = candidate_embeddings.to(device=device, dtype=dtype)
    probs = candidate_probabilities.to(device=device, dtype=dtype)
    reference = reference_embeddings.to(device=device, dtype=dtype)
    ref_probs = reference_probabilities.to(device=device, dtype=dtype)
    if not all(torch.isfinite(x).all() for x in
               (candidate, probs, reference, ref_probs)):
        raise ValueError('Non-finite lookahead inputs')
    ref_logits = ref_probs.clamp_min(torch.finfo(dtype).tiny).log()
    baseline = -torch.special.xlogy(ref_probs, ref_probs).sum(1).mean()
    similarity = reference @ candidate.T
    if head_has_bias:
        similarity += 1
    eye = torch.eye(classes, dtype=dtype, device=device)
    scores = torch.empty(n, dtype=dtype, device=device)
    for start in range(0, n, 16):
        end = min(start + 16, n)
        residual = probs[start:end, None, :] - eye[None, :, :]
        updated = (ref_logits[None, None, :, :]
                   - learning_rate * similarity[:, start:end].T[:, None, :, None]
                   * residual[:, :, None, :])
        updated_probs = updated.softmax(-1)
        updated_entropy = -torch.special.xlogy(
            updated_probs, updated_probs).sum(-1).mean(-1)
        expected = (probs[start:end] * updated_entropy).sum(-1)
        scores[start:end] = baseline - expected
    return scores


class LookaheadPriorStrategy(Strategy):
    VERSION = 'lookahead-entropy-prior-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.reference_size = int(args.get('lookahead_reference', 256))
        self.top_k = int(args.get('lookahead_top_k', 0))
        self.target_kl = float(args.get('adv_target_kl', 0.05))
        self.exploration = float(args.get('ocil_exploration', 0.1))
        self.virtual_lr = float(args.get('ocil_virtual_lr', 0.01))
        if (self.reference_size < 1 or self.top_k < 0
                or not math.isfinite(self.target_kl) or self.target_kl < 0
                or not 0 <= self.exploration <= 1
                or not math.isfinite(self.virtual_lr) or self.virtual_lr <= 0):
            raise ValueError('Invalid lookahead configuration')
        self.last_query_details = None

    def query(self, n):
        unlabeled = np.flatnonzero(~self.idxs_lb)
        if n < 0 or n > len(unlabeled):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.empty(0, dtype=np.int64)
        dummy = torch.zeros(len(unlabeled), dtype=torch.long)
        embeddings, probabilities = self.get_embedding(
            self.X[unlabeled], dummy, return_probs=True)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)
        k = min(len(unlabeled), self.top_k if self.top_k else max(5 * n, n + 1))
        if k < n:
            raise ValueError('Lookahead top-k smaller than query batch')
        support = torch.argsort(entropy, descending=True, stable=True)[:k]
        reference = np.random.choice(
            len(unlabeled), size=min(self.reference_size, len(unlabeled)),
            replace=False)
        head = getattr(self.clf, 'linear', None)
        if head is None or not isinstance(head, torch.nn.Linear):
            raise ValueError('Lookahead needs a linear classifier head')
        scores = expected_entropy_reduction(
            embeddings[support], probabilities[support],
            embeddings[reference], probabilities[reference],
            learning_rate=self.virtual_lr, head_has_bias=head.bias is not None)
        prior = entropy[support].detach().cpu().numpy().astype(np.float64) + 1e-6
        prior /= prior.sum()
        q, kl, tv, scale = kl_limited_tilt(
            prior, scores.cpu().numpy(), self.target_kl, self.exploration)
        chosen = np.random.choice(k, size=n, replace=False, p=q)
        self.last_query_details = {
            'candidate_pool_size': k,
            'selected_entropy_mean': float(entropy[support[chosen]].mean()),
            'predicted_utility_mean': float(scores.mean()),
            'predicted_utility_std': float(scores.std(unbiased=False)),
            'prior_kl': kl, 'prior_tv': tv, 'tilt_scale': scale,
        }
        return unlabeled[support[chosen].numpy()]

    def state_dict(self):
        return {'version': self.VERSION}

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION:
            raise ValueError('Incompatible lookahead checkpoint')
        self.last_query_details = None
