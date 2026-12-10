import numpy as np
import torch

from .strategy import Strategy


def _bald_scores(log_probs):
    log_probs = log_probs.to(dtype=torch.double)
    if log_probs.ndim != 3 or log_probs.shape[1] < 2 or log_probs.shape[2] < 2:
        raise ValueError('Expected log probabilities [N, K>=2, C>=2]')
    if torch.isnan(log_probs).any() or torch.isposinf(log_probs).any():
        raise FloatingPointError('NaN/+Inf in MC log probabilities')
    normalizers = torch.logsumexp(log_probs, dim=-1)
    if not torch.isfinite(normalizers).all():
        raise FloatingPointError('MC sample has no finite class probability')
    if not torch.allclose(normalizers, torch.zeros_like(normalizers), atol=1e-5, rtol=0):
        raise ValueError('MC log probabilities are not normalized')

    probs = log_probs.exp()
    mean_probs = probs.mean(dim=1)
    scores = (
        torch.special.xlogy(probs, probs).sum(dim=-1).mean(dim=1)
        - torch.special.xlogy(mean_probs, mean_probs).sum(dim=-1)
    )
    if not torch.isfinite(scores).all():
        raise FloatingPointError('Non-finite BALD scores')
    return scores


class BALDDropout(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args, n_drop=20):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        if n_drop < 2:
            raise ValueError('BALD requires n_drop >= 2')
        self.n_drop = n_drop

    def query(self, n):
        indices = np.flatnonzero(~self.idxs_lb)
        if not 0 <= n <= len(indices):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.empty(0, dtype=np.int64)
        log_probs = self.predict_mc_log_probs(indices, self.n_drop).to(self.device)
        scores = _bald_scores(log_probs)
        selected = torch.argsort(scores, descending=True, stable=True)[:n]
        return indices[selected.cpu().numpy().astype(np.int64, copy=False)]
