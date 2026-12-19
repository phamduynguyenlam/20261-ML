import unittest

import numpy as np
import torch
from torch.nn import functional as F

from improvement_classifier import compute_single_step_validation_utilities
from query_strategies.prior_advantage import kl_limited_tilt


class PriorAdvantageTests(unittest.TestCase):
    def test_single_step_matches_explicit_linear_head_update(self):
        torch.manual_seed(7)
        head = torch.nn.Linear(3, 2, bias=True).double()
        x = torch.randn(4, 3, dtype=torch.float64)
        y = torch.tensor([0, 1, 1, 0])
        xv = torch.randn(5, 3, dtype=torch.float64)
        yv = torch.tensor([1, 0, 1, 0, 1])
        probs = head(x).softmax(-1)
        val_probs = head(xv).softmax(-1)
        observed = compute_single_step_validation_utilities(
            x, probs, y, xv, val_probs, yv, learning_rate=0.2,
            head_has_bias=True)
        baseline = F.cross_entropy(head(xv), yv)
        expected = []
        for index in range(len(x)):
            residual = probs[index] - F.one_hot(y[index], 2)
            weight = head.weight - (0.2 / len(x)) * residual[:, None] * x[index]
            bias = head.bias - (0.2 / len(x)) * residual
            updated = F.linear(xv, weight, bias)
            expected.append(baseline - F.cross_entropy(updated, yv))
        torch.testing.assert_close(observed, torch.stack(expected))

    def test_kl_tilt_uses_score_and_respects_cap(self):
        prior = np.array([0.2, 0.3, 0.5])
        scores = np.array([-1.0, 0.0, 2.0])
        q, kl, tv, scale = kl_limited_tilt(prior, scores, 0.05, 0.1)
        self.assertGreater(q[-1], prior[-1])
        self.assertLessEqual(kl, 0.05 + 1e-9)
        self.assertGreater(tv, 0)
        self.assertGreater(scale, 0)
        np.testing.assert_allclose(q.sum(), 1.0)

    def test_flat_scores_leave_prior_unchanged(self):
        prior = np.array([0.2, 0.8])
        q, kl, tv, scale = kl_limited_tilt(prior, [0.5, 0.5], 0.05)
        np.testing.assert_allclose(q, prior)
        self.assertEqual((kl, tv, scale), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
