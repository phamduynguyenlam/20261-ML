"""Greedy MMD reduction for the cumulative labeled set."""
from distribution_fit import greedy_mmd
from .strategy import Strategy


class MMDHerding(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.mmd_features = args['mmd_features']

    def query(self, n):
        return greedy_mmd(self.mmd_features, self.idxs_lb, n)
