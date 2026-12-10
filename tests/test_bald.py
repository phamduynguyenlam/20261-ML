import unittest

import torch

from query_strategies.bayesian_active_learning_disagreement_dropout import _bald_scores


class BaldScoreTests(unittest.TestCase):
    def test_scores_match_predictive_minus_expected_entropy(self):
        torch.manual_seed(9)
        log_probs = torch.randn(7, 4, 3, dtype=torch.double).log_softmax(dim=-1)
        probabilities = log_probs.exp()
        predictive_mean = probabilities.mean(dim=1)
        expected = (
            torch.special.xlogy(probabilities, probabilities).sum(dim=-1).mean(dim=1)
            - torch.special.xlogy(predictive_mean, predictive_mean).sum(dim=-1)
        )

        torch.testing.assert_close(_bald_scores(log_probs), expected)

    def test_exact_zero_probabilities_and_invalid_inputs(self):
        probabilities = torch.zeros(3, 2, 2, dtype=torch.double)
        probabilities[..., 0] = 1
        log_probs = torch.where(
            probabilities > 0, probabilities.log(),
            torch.full_like(probabilities, -torch.inf),
        )
        torch.testing.assert_close(_bald_scores(log_probs), torch.zeros(3, dtype=torch.double))

        invalid = log_probs.clone()
        invalid[0, 0, 0] = torch.nan
        with self.assertRaises(FloatingPointError):
            _bald_scores(invalid)


if __name__ == '__main__':
    unittest.main()
