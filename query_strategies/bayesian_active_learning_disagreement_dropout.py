import numpy as np

from .strategy import Strategy
from batchbald.batchbald import get_bald_batch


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
        batch = get_bald_batch(log_probs, n)
        return indices[np.asarray(batch.indices, dtype=np.int64)]
