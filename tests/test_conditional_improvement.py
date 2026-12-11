import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_full_batch_loo_utilities,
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

    def test_full_batch_loo_matches_explicit_last_layer_updates_on_prior_labels(self):
        torch.manual_seed(23)
        batch_embeddings = torch.tensor([
            [0.2, -0.5], [1.0, 0.3], [-0.4, 0.8], [0.7, 0.1], [-0.2, -0.6],
        ])
        reference_embeddings = torch.tensor([
            [-0.3, 0.6], [0.4, 0.9], [0.8, -0.2], [-0.7, -0.4],
        ])
        augmented_batch = torch.cat((
            batch_embeddings, torch.ones(len(batch_embeddings), 1)
        ), dim=1)
        augmented_reference = torch.cat((
            reference_embeddings, torch.ones(len(reference_embeddings), 1)
        ), dim=1)
        weights = torch.randn(3, augmented_batch.shape[1])
        batch_probabilities = (augmented_batch @ weights.T).softmax(dim=1)
        reference_probabilities = (
            augmented_reference @ weights.T
        ).softmax(dim=1)
        batch_labels = torch.tensor([0, 2, 1, 0, 2])
        reference_labels = torch.tensor([2, 1, 0, 2])
        learning_rate = 0.03
        residual = batch_probabilities - F.one_hot(batch_labels, 3).float()
        gradients = residual.unsqueeze(2) * augmented_batch.unsqueeze(1)
        full_weights = weights - learning_rate * gradients.mean(dim=0)
        full_loss = F.cross_entropy(
            augmented_reference @ full_weights.T, reference_labels
        )
        expected = []
        for index in range(len(batch_labels)):
            keep = torch.arange(len(batch_labels)) != index
            loo_weights = weights - learning_rate * gradients[keep].mean(dim=0)
            loo_loss = F.cross_entropy(
                augmented_reference @ loo_weights.T, reference_labels
            )
            expected.append(loo_loss - full_loss)

        actual = compute_full_batch_loo_utilities(
            batch_embeddings, batch_probabilities, batch_labels,
            reference_embeddings, reference_probabilities, reference_labels,
            learning_rate=learning_rate,
        )
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_full_batch_loo_singleton_uses_no_update_as_leave_one_out(self):
        batch_embeddings = torch.tensor([[1.0, 2.0]])
        batch_probabilities = torch.tensor([[0.7, 0.3]])
        batch_labels = torch.tensor([1])
        reference_embeddings = torch.tensor([[0.5, -0.4], [-0.2, 0.6]])
        reference_probabilities = torch.tensor([[0.6, 0.4], [0.2, 0.8]])
        reference_labels = torch.tensor([0, 1])
        learning_rate = 0.01
        utilities = compute_full_batch_loo_utilities(
            batch_embeddings, batch_probabilities, batch_labels,
            reference_embeddings, reference_probabilities, reference_labels,
            learning_rate=learning_rate,
        )
        augmented_batch = torch.cat((batch_embeddings, torch.ones(1, 1)), dim=1)
        augmented_reference = torch.cat((
            reference_embeddings, torch.ones(len(reference_embeddings), 1)
        ), dim=1)
        gradient = (
            batch_probabilities - F.one_hot(batch_labels, 2).float()
        ).unsqueeze(2) * augmented_batch.unsqueeze(1)
        base_logits = reference_probabilities.log()
        full_logits = base_logits - learning_rate * (
            augmented_reference @ gradient[0].T
        )
        expected = F.cross_entropy(base_logits, reference_labels) - F.cross_entropy(
            full_logits, reference_labels
        )
        torch.testing.assert_close(utilities[0], expected)
        for mode in ('sign', 'median'):
            targets = improvement_targets_from_utilities(utilities, mode)
            self.assertEqual(targets.shape, (1,))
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

    def test_entropy_topk_filters_candidates_and_uses_classifier_probabilities(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy-topk'
        strategy.top_k = 2
        probabilities = np.full((4, 2), 0.5)
        entropy = np.array([0.1, 0.9, 0.8, 0.7])
        scores = np.array([0.99, 0.2, 0.8, 0.1])
        choices = []

        def choose(available, p=None):
            choices.append((available.copy(), p.copy()))
            return int(available[0])

        with patch('numpy.random.choice', side_effect=choose):
            selected = strategy._select_with_prior(
                probabilities, np.zeros((4, 2)), entropy, scores, 2, guided=True
            )
        self.assertEqual(selected.tolist(), [1, 2])
        self.assertTrue(set(selected).issubset({1, 2}))
        np.testing.assert_allclose(choices[0][1], [0.2, 0.8])
        self.assertEqual(len(choices[1][0]), 1)

        choices.clear()
        with patch('numpy.random.choice', side_effect=choose):
            strategy._select_with_prior(
                probabilities, np.zeros((4, 2)), entropy, scores, 1, guided=False
            )
        np.testing.assert_allclose(choices[0][1], [0.9 / 1.7, 0.8 / 1.7])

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
