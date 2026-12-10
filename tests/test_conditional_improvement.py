import unittest

import torch
import torch.nn.functional as F

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_improvement_targets,
)


class ConditionalImprovementTests(unittest.TestCase):
    def test_utilities_match_leave_one_out_pairwise_alignment(self):
        embeddings = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.2, -0.3]])
        probabilities = torch.tensor(
            [[0.7, 0.3], [0.4, 0.6], [0.8, 0.2]], dtype=torch.float64
        )
        labels = torch.tensor([1, 0, 1])

        utilities, targets = compute_improvement_targets(
            embeddings, probabilities, labels, mode='median'
        )
        residual = probabilities - F.one_hot(labels, 2).to(probabilities.dtype)
        gradients = (residual.unsqueeze(2) * embeddings.double().unsqueeze(1)).flatten(1)
        expected = torch.stack([
            torch.stack([gradients[i] @ gradients[j] for j in range(3) if j != i]).mean()
            for i in range(3)
        ])

        torch.testing.assert_close(utilities, expected)
        self.assertTrue(torch.equal(targets, (expected > expected.median()).float()))

    def test_sign_targets_and_equal_utility_batch(self):
        embeddings = torch.ones(3, 2)
        probabilities = torch.full((3, 2), 0.5)
        labels = torch.tensor([0, 1, 0])

        _, sign_targets = compute_improvement_targets(
            embeddings, probabilities, labels, mode='sign'
        )
        self.assertTrue(torch.equal(sign_targets, torch.zeros(3)))

        equal_embeddings = torch.ones(4, 2)
        equal_probabilities = torch.full((4, 2), 0.5)
        _, equal_targets = compute_improvement_targets(
            equal_embeddings, equal_probabilities, torch.zeros(4, dtype=torch.long)
        )
        self.assertTrue(torch.equal(equal_targets, torch.zeros(4)))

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
