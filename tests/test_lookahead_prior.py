import unittest

import torch
from torch.nn import functional as F

from query_strategies.lookahead_prior import expected_entropy_reduction


class LookaheadPriorTests(unittest.TestCase):
    def test_label_marginalized_entropy_matches_explicit_head_updates(self):
        torch.manual_seed(19)
        head = torch.nn.Linear(3, 2, bias=True).double()
        candidates = torch.randn(4, 3, dtype=torch.float64)
        references = torch.randn(5, 3, dtype=torch.float64)
        candidate_probs = head(candidates).softmax(-1)
        reference_probs = head(references).softmax(-1)
        observed = expected_entropy_reduction(
            candidates, candidate_probs, references, reference_probs,
            learning_rate=0.07, head_has_bias=True)
        baseline = -torch.special.xlogy(
            reference_probs, reference_probs).sum(1).mean()
        expected = []
        for index in range(len(candidates)):
            future_entropy = 0.0
            for label in range(2):
                residual = candidate_probs[index] - F.one_hot(
                    torch.tensor(label), 2)
                weight = head.weight - 0.07 * residual[:, None] * candidates[index]
                bias = head.bias - 0.07 * residual
                updated = F.linear(references, weight, bias).softmax(-1)
                entropy = -torch.special.xlogy(updated, updated).sum(1).mean()
                future_entropy += candidate_probs[index, label] * entropy
            expected.append(baseline - future_entropy)
        torch.testing.assert_close(observed, torch.stack(expected))


if __name__ == '__main__':
    unittest.main()
