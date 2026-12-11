import unittest
from unittest.mock import patch

import numpy as np
import torch

from query_strategies.conditional_improvement import ConditionalImprovementStrategy
from query_strategies.decal_no_classifier import DecalNoClassifierStrategy


class DecalNoClassifierTests(unittest.TestCase):
    def setUp(self):
        self.probabilities = torch.tensor([
            [0.9, 0.1],
            [0.5, 0.5],
            [0.8, 0.2],
        ])
        self.entropy = -torch.special.xlogy(
            self.probabilities, self.probabilities
        ).sum(1).numpy()

    @staticmethod
    def capture_standard_probabilities(entropy, guided):
        strategy = object.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy'
        strategy.floor = 0.2
        strategy.exploration = 0.25
        strategy.guidance_power = 0.0
        captured = []

        def choose(available, p):
            captured.append(np.asarray(p).copy())
            return available[0]

        with patch('numpy.random.choice', side_effect=choose):
            strategy._select_with_prior(
                probabilities=np.zeros((len(entropy), 2)),
                embeddings=None,
                entropy=entropy,
                scores=np.full(len(entropy), 0.5),
                n=2,
                guided=guided,
            )
        return captured

    def make_strategy(self, completed_rounds, prior='entropy', top_k=100):
        strategy = DecalNoClassifierStrategy(
            np.zeros((4, 1), dtype=np.float32),
            torch.tensor([0, 0, 1, 1]),
            np.array([True, False, False, False]),
            net=None,
            handler=None,
            args={
                'device': 'cpu',
                'n_classes': 2,
                'ocil_warmup_rounds': 2,
                'ocil_exploration': 0.25,
                'ocil_prior': prior,
                'ocil_top_k': top_k,
            },
        )
        strategy.completed_rounds = completed_rounds
        return strategy

    def test_sampling_matches_decal_power_zero_before_and_after_warmup(self):
        for completed_rounds, guided in ((0, False), (1, False), (2, True)):
            strategy = self.make_strategy(completed_rounds)
            actual = [
                strategy._sampling_probabilities(self.entropy),
                strategy._sampling_probabilities(self.entropy[1:]),
            ]
            expected = self.capture_standard_probabilities(self.entropy, guided)
            for actual_probabilities, expected_probabilities in zip(actual, expected):
                np.testing.assert_allclose(
                    actual_probabilities, expected_probabilities, rtol=0, atol=1e-15
                )

    def test_query_is_without_replacement_and_has_no_auxiliary_classifier(self):
        strategy = self.make_strategy(completed_rounds=0)
        self.assertFalse(hasattr(strategy, 'improvement_classifier'))
        self.assertFalse(hasattr(strategy, 'optimizer'))
        self.assertFalse(hasattr(strategy, 'replay'))
        captured = []

        def choose(available, p):
            captured.append(np.asarray(p).copy())
            return available[0]

        with patch.object(
                strategy, 'predict_prob', return_value=self.probabilities) as predict_prob, \
                patch('numpy.random.choice', side_effect=choose):
            selected = strategy.query(2)

        np.testing.assert_array_equal(selected, [1, 2])
        self.assertEqual(len(np.unique(selected)), 2)
        self.assertEqual(strategy.completed_rounds, 1)
        np.testing.assert_array_equal(
            predict_prob.call_args.args[1], np.zeros(3, dtype=np.int64)
        )
        self.assertEqual(len(captured), 2)
        np.testing.assert_allclose(captured[0], self.entropy / self.entropy.sum())
        np.testing.assert_allclose(
            captured[1], self.entropy[1:] / self.entropy[1:].sum()
        )

    def test_entropy_topk_warmup_uses_the_full_pool(self):
        strategy = self.make_strategy(
            completed_rounds=0, prior='entropy-topk', top_k=1
        )
        with patch.object(
                strategy, 'predict_prob', return_value=self.probabilities), \
                patch('numpy.random.choice', side_effect=lambda available, p: available[0]) as choose:
            selected = strategy.query(2)

        np.testing.assert_array_equal(selected, [1, 2])
        np.testing.assert_array_equal(choose.call_args_list[0].args[0], [0, 1, 2])
        np.testing.assert_allclose(
            choose.call_args_list[0].kwargs['p'], self.entropy / self.entropy.sum()
        )
        self.assertEqual(strategy.last_query_details['candidate_pool_size'], 3)
        self.assertEqual(strategy.last_query_details['exploitation_count'], 0)
        self.assertEqual(strategy.last_query_details['exploration_count'], 2)

    def test_entropy_topk_after_warmup_uses_uniform_topk_and_entropy_exploration(self):
        strategy = self.make_strategy(
            completed_rounds=2, prior='entropy-topk', top_k=2
        )
        calls = []

        def choose(available, size=None, replace=True, p=None):
            calls.append((np.asarray(available).copy(), size, replace, p))
            if size is not None:
                return np.asarray(available)[:size]
            return int(available[0])

        with patch.object(
                strategy, 'predict_prob', return_value=self.probabilities), \
                patch('numpy.random.choice', side_effect=choose):
            selected = strategy.query(2)

        self.assertEqual(len(np.unique(selected)), 2)
        self.assertEqual(calls[0][1:], (1, False, None))
        np.testing.assert_array_equal(calls[0][0], [1, 2])
        np.testing.assert_array_equal(calls[1][0], [0, 2])
        np.testing.assert_allclose(
            calls[1][3],
            np.array([self.entropy[0], self.entropy[2]])
            / (self.entropy[0] + self.entropy[2]),
        )
        details = strategy.last_query_details
        self.assertEqual(details['candidate_pool_size'], 2)
        self.assertEqual(details['exploitation_count'], 1)
        self.assertEqual(details['exploration_count'], 1)
        self.assertIsNone(details['classifier_score_mean'])
        self.assertIsNone(details['utility_mean'])


if __name__ == '__main__':
    unittest.main()
