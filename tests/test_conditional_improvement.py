import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_virtual_loo_utilities,
    improvement_targets_from_utilities,
)
from query_strategies.conditional_improvement import ConditionalImprovementStrategy


class ConditionalImprovementTests(unittest.TestCase):
    def test_sign_and_median_targets(self):
        utilities = torch.tensor([-2.0, -1.0, 0.0, 1.0])
        self.assertTrue(torch.equal(
            improvement_targets_from_utilities(utilities, 'sign'),
            torch.tensor([0.0, 0.0, 0.0, 1.0]),
        ))
        self.assertTrue(torch.equal(
            improvement_targets_from_utilities(utilities, 'median'),
            torch.tensor([0.0, 0.0, 1.0, 1.0]),
        ))
        self.assertTrue(torch.equal(
            improvement_targets_from_utilities(torch.zeros(3), 'sign'),
            torch.zeros(3),
        ))

    def test_vectorized_virtual_loo_matches_explicit_last_layer_updates(self):
        torch.manual_seed(23)
        embeddings = torch.tensor([
            [0.2, -0.5], [1.0, 0.3], [-0.4, 0.8], [0.7, 0.1], [-0.2, -0.6],
        ])
        augmented = torch.cat((embeddings, torch.ones(len(embeddings), 1)), dim=1)
        weights = torch.randn(3, augmented.shape[1])
        probabilities = (augmented @ weights.T).softmax(dim=1)
        labels = torch.tensor([0, 2, 1, 0, 2])
        learning_rate = 0.03
        repeats = 3
        residual = probabilities - F.one_hot(labels, 3).float()
        gradients = residual.unsqueeze(2) * augmented.unsqueeze(1)

        def explicit_contributions(train_indices, eval_indices):
            scale = learning_rate / len(train_indices)
            updated_weights = weights - scale * gradients[train_indices].sum(dim=0)
            eval_labels = labels[eval_indices]
            updated_loss = F.cross_entropy(
                augmented[eval_indices] @ updated_weights.T, eval_labels
            )
            return torch.stack([
                F.cross_entropy(
                    augmented[eval_indices]
                    @ (updated_weights + scale * gradients[index]).T,
                    eval_labels,
                ) - updated_loss
                for index in train_indices
            ])

        torch.manual_seed(41)
        actual = compute_virtual_loo_utilities(
            embeddings, probabilities, labels,
            learning_rate=learning_rate, repeats=repeats,
        )
        torch.manual_seed(41)
        expected = torch.zeros(len(labels))
        for _ in range(repeats):
            permutation = torch.randperm(len(labels))
            split = (len(labels) + 1) // 2
            train_indices, eval_indices = permutation[:split], permutation[split:]
            expected[train_indices] += explicit_contributions(train_indices, eval_indices)
            expected[eval_indices] += explicit_contributions(eval_indices, train_indices)
        expected /= repeats
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_virtual_loo_singleton_and_degenerate_targets_are_safe(self):
        embeddings = torch.tensor([[1.0, 2.0]])
        probabilities = torch.tensor([[0.7, 0.3]])
        labels = torch.tensor([0])
        utilities = compute_virtual_loo_utilities(embeddings, probabilities, labels)
        self.assertTrue(torch.equal(utilities, torch.zeros(1)))
        for mode in ('sign', 'median'):
            targets = improvement_targets_from_utilities(utilities, mode)
            self.assertTrue(torch.equal(targets, torch.zeros(1)))
    def test_entropy_prior_uses_guidance_power_only_after_warmup(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy'
        strategy.floor = 0.25
        strategy.exploration = 0.2
        strategy.guidance_power = 2.0
        probabilities = np.array([[0.5, 0.5], [0.9, 0.1], [0.6, 0.4]])
        entropy = -np.sum(probabilities * np.log(probabilities), axis=1)
        scores = np.array([0.2, 0.7, 0.9])
        choices = []

        def choose(available, p=None):
            choices.append((available.copy(), p.copy()))
            return int(available[0])

        with patch('numpy.random.choice', side_effect=choose):
            selected = strategy._select_with_prior(
                probabilities, np.zeros((3, 2)), entropy, scores, 2, guided=True
            )
        expected = entropy * (strategy.floor + (1 - strategy.floor) * scores) ** 2
        expected = expected / expected.sum()
        expected = (1 - strategy.exploration) * expected + strategy.exploration / 3
        np.testing.assert_allclose(choices[0][1], expected)
        remaining = np.array([1, 2])
        expected_warmup = entropy[remaining] / entropy[remaining].sum()
        with patch('numpy.random.choice', side_effect=choose):
            strategy._select_with_prior(
                probabilities, np.zeros((3, 2)), entropy, scores, 2, guided=False
            )
        np.testing.assert_allclose(choices[-1][1], expected_warmup)
        self.assertEqual(len(set(selected)), 2)

    def test_replay_buffer_is_bounded_and_round_trips(self):
        buffer = ImprovementReplayBuffer(capacity=3)
        for round_index in range(2):
            features = torch.full((2, 4), float(round_index))
            targets = torch.tensor([0.0, 1.0])
            utilities = torch.tensor([-1.0, 1.0])
            buffer.add(features, targets, utilities, round_index)

        self.assertEqual(len(buffer), 3)
        self.assertEqual([entry['round'] for entry in buffer.entries], [0, 1, 1])
        restored = ImprovementReplayBuffer(capacity=3)
        restored.load_state_dict(buffer.state_dict())
        for expected, actual in zip(buffer.entries, restored.entries):
            self.assertEqual(actual['round'], expected['round'])
            for key in ('features', 'target', 'utility'):
                self.assertTrue(torch.equal(actual[key], expected[key]))

    def test_classifier_returns_logits_and_probabilities(self):
        classifier = ImprovementClassifier(input_dim=29, hidden=8)
        features = torch.randn(5, 29)

        logits = classifier(features)
        probabilities = classifier.predict(features)

        self.assertEqual(logits.shape, (5,))
        self.assertEqual(probabilities.shape, (5,))
        self.assertTrue(torch.all((probabilities >= 0) & (probabilities <= 1)))


if __name__ == '__main__':
    unittest.main()
