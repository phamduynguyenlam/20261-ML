"""BatchBALD acquisition over the common pool-consistent MC predictions."""
import numpy as np
import torch

from .strategy import Strategy
from batchbald.batchbald import get_batchbald_batch


class BatchBALDSampling(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.n_drop = args.get('n_drop', 20)
        self.joint_samples = args.get('joint_samples', 1000)
        if self.n_drop < 2 or self.joint_samples < self.n_drop or self.joint_samples % self.n_drop:
            raise ValueError('Require n_drop >= 2 and joint_samples >= n_drop, divisible by n_drop')

    def query(self, n):
        indices = np.flatnonzero(~self.idxs_lb)
        if not 0 <= n <= len(indices):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.empty(0, dtype=np.int64)
        log_probs = self.predict_mc_log_probs(indices, self.n_drop).to(self.device)
        batch = get_batchbald_batch(log_probs, n, self.joint_samples,
                                   dtype=torch.double, device=self.device)
        if not torch.isfinite(torch.tensor(batch.scores, dtype=torch.double)).all():
            raise FloatingPointError('Non-finite BatchBALD selection score')
        return indices[np.asarray(batch.indices, dtype=np.int64)]
