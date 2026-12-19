import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_full_batch_loo_utilities,
    compute_sequential_prefix_utilities,
    improvement_targets_from_utilities,
    standardize_regression_utilities,
)
from query_strategies.conditional_improvement import ConditionalImprovementStrategy


class ConditionalImprovementTests(unittest.TestCase):
    def test_cached_context_matches_direct_context_for_every_prefix(self):
        torch.manual_seed(13)
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        features = torch.randn(12, 6)
        residual = torch.randn(12, 3)
        embeddings = torch.randn(12, 5)
        residual_unit = F.normalize(residual, dim=1)
        embedding_unit = F.normalize(embeddings, dim=1)
        maximum = torch.full((12,), -torch.inf)
        total = torch.zeros(12)
        selected = []
        for chosen in (2, 5, 1, 9):
            expected = strategy._sequential_context(features, residual, embeddings, selected, 4)
            actual = torch.zeros(12, 4)
            actual[:, 0] = len(selected) / 4
            if selected:
                actual[:, 1] = 1
                actual[:, 2] = (2 - 2 * maximum).clamp_min(0).sqrt()
                actual[:, 3] = total / len(selected)
            available = [i for i in range(12) if i not in selected]
            torch.testing.assert_close(actual[available], expected[available, -4:], atol=1e-6, rtol=1e-6)
            cosine = ((residual_unit @ residual_unit[chosen]) *
                      (embedding_unit @ embedding_unit[chosen])).clamp(-1, 1)
            maximum = torch.maximum(maximum, cosine)
            total += cosine
            selected.append(chosen)

    def test_sequential_prefix_matches_direct_head_updates_and_telescopes(self):
        torch.manual_seed(7)
        embeddings = torch.randn(3, 4, dtype=torch.float64)
        references = torch.randn(5, 4, dtype=torch.float64)
        labels = torch.tensor([0, 2, 1])
        reference_labels = torch.tensor([0, 1, 2, 0, 1])
        for has_bias in (False, True):
            head = torch.nn.Linear(4, 3, bias=has_bias, dtype=torch.float64)
            probabilities = head(embeddings).softmax(1)
            reference_probabilities = head(references).softmax(1)
            actual = compute_sequential_prefix_utilities(
                embeddings, probabilities, labels, references,
                reference_probabilities, reference_labels,
                learning_rate=0.03, head_has_bias=has_bias,
            )
            gradients = (probabilities - F.one_hot(labels, 3))[:, :, None] * embeddings[:, None, :]
            bias_gradients = probabilities - F.one_hot(labels, 3)
            losses = []
            for prefix in range(4):
                weights = head.weight.detach() - 0.03 * gradients[:prefix].sum(0) / 3
                logits = references @ weights.T
                if has_bias:
                    logits += head.bias.detach() - 0.03 * bias_gradients[:prefix].sum(0) / 3
                losses.append(F.cross_entropy(logits, reference_labels))
            expected = torch.stack(losses[:-1]) - torch.stack(losses[1:])
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            self.assertAlmostEqual(float(actual.sum()), float(losses[0] - losses[-1]), places=12)
            self.assertAlmostEqual(float(actual[0]), float(losses[0] - losses[1]), places=12)

    def test_multiple_virtual_steps_recompute_prefix_gradients(self):
        torch.manual_seed(21)
        embeddings = torch.randn(3, 4, dtype=torch.float64)
        references = torch.randn(5, 4, dtype=torch.float64)
        labels = torch.tensor([0, 2, 1])
        reference_labels = torch.tensor([0, 1, 2, 0, 1])
        for bias in (False, True):
            head = torch.nn.Linear(4, 3, bias=bias, dtype=torch.float64)
            probs = head(embeddings).softmax(1)
            ref_probs = head(references).softmax(1)
            losses = []
            for prefix in range(4):
                weights = head.weight.detach().clone()
                head_bias = head.bias.detach().clone() if bias else None
                for _ in range(5):
                    if prefix == 0:
                        break
                    logits = embeddings[:prefix] @ weights.T
                    if bias:
                        logits += head_bias
                    residual = logits.softmax(1) - F.one_hot(labels[:prefix], 3)
                    weights -= 0.01 / 3 * residual.T @ embeddings[:prefix]
                    if bias:
                        head_bias -= 0.01 / 3 * residual.sum(0)
                logits = references @ weights.T
                if bias:
                    logits += head_bias
                losses.append(F.cross_entropy(logits, reference_labels))
            expected = torch.stack(losses[:-1]) - torch.stack(losses[1:])
            actual = compute_sequential_prefix_utilities(
                embeddings, probs, labels, references, ref_probs, reference_labels,
                learning_rate=0.01, head_has_bias=bias, steps=5)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            self.assertAlmostEqual(float(actual.sum()), float(losses[0] - losses[-1]), places=12)

    def make_regression_observer(self, utilities, predictions):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.objective = 'regression'
        strategy.prior = 'entropy-topk'
        strategy.target_mode = 'sign'
        strategy.utility_mode = 'full-batch-loo'
        strategy.virtual_learning_rate = 0.01
        strategy.completed_rounds = 0
        strategy.update_count = 0
        strategy.regression_round_count = 0
        strategy.regression_skipped_rounds = 0
        strategy.device = torch.device('cpu')
        strategy.replay = ImprovementReplayBuffer(capacity=10)
        guidance_scores = torch.tensor(predictions).sigmoid()
        strategy.pending_snapshot = {
            'indices': np.array([3, 5, 7]),
            'embeddings': torch.zeros(3, 2),
            'probabilities': torch.full((3, 2), 0.5),
            'features': torch.arange(87, dtype=torch.float32).reshape(3, 29),
            'classifier_scores': guidance_scores,
            'guidance_scores': guidance_scores,
            'predicted_utilities': torch.tensor(predictions, dtype=torch.float32),
            'selected_entropy_mean': 0.5,
            'candidate_pool_size': 100,
            'selection_roles': np.array([
                'exploitation', 'exploration', 'exploration',
            ]),
            'reference_embeddings': torch.zeros(4, 2),
            'reference_probabilities': torch.full((4, 2), 0.5),
            'reference_labels': torch.tensor([0, 1, 0, 1]),
        }
        return strategy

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

    def test_regression_utilities_are_standardized_and_replay_preserves_raw_values(self):
        utilities = torch.tensor([-1.0, 1.0, 3.0])
        standardized, standard_deviation = standardize_regression_utilities(utilities)
        expected = (utilities - utilities.mean()) / utilities.std(unbiased=False)
        torch.testing.assert_close(standardized, expected, rtol=0, atol=1e-7)
        torch.testing.assert_close(
            standard_deviation, utilities.std(unbiased=False)
        )

        features = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        replay = ImprovementReplayBuffer(capacity=4)
        replay.add(features, standardized, utilities, round_index=3)
        replay_features, replay_targets = replay.tensors()
        torch.testing.assert_close(replay_features, features)
        torch.testing.assert_close(replay_targets, standardized)
        torch.testing.assert_close(
            torch.stack([entry['utility'] for entry in replay.entries]), utilities
        )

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
            selected, _ = strategy._select_with_prior(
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

    def test_uniform_prior_uses_all_candidates_and_classifier_guidance(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'uniform'
        strategy.floor = 0.25
        strategy.exploration = 0.2
        strategy.guidance_power = 2.0
        probabilities = np.full((4, 2), 0.5)
        scores = np.array([0.2, 0.4, 0.7, 0.9])
        choices = []

        def choose(available, p=None):
            choices.append((available.copy(), p.copy()))
            return int(available[0])

        with patch('numpy.random.choice', side_effect=choose):
            selected, details = strategy._select_with_prior(
                probabilities, np.zeros((4, 2)), np.ones(4), scores, 3,
                guided=True,
            )

        guidance = strategy.floor + (1 - strategy.floor) * scores
        expected = guidance ** strategy.guidance_power
        expected /= expected.sum()
        expected = (1 - strategy.exploration) * expected + strategy.exploration / 4
        np.testing.assert_array_equal(choices[0][0], [0, 1, 2, 3])
        np.testing.assert_allclose(choices[0][1], expected)
        np.testing.assert_array_equal(choices[1][0], [1, 2, 3])
        self.assertEqual(len(np.unique(selected)), 3)
        self.assertEqual(details['candidate_pool_size'], 4)
        self.assertIsNone(details['selection_roles'])

        choices.clear()
        with patch('numpy.random.choice', side_effect=choose):
            strategy._select_with_prior(
                probabilities, np.zeros((4, 2)), np.ones(4), scores, 2,
                guided=False,
            )
        np.testing.assert_allclose(choices[0][1], np.full(4, 0.25))

    def test_entropy_topk_warmup_samples_from_the_full_unlabeled_pool(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy-topk'
        strategy.top_k = 2
        strategy.exploration = 0.1
        probabilities = np.full((4, 2), 0.5)
        entropy = np.array([0.1, 0.9, 0.8, 0.7])
        scores = np.array([0.99, 0.2, 0.8, 0.1])
        choices = []

        def choose(available, p=None):
            choices.append((available.copy(), p.copy()))
            return int(available[0])

        with patch('numpy.random.choice', side_effect=choose):
            selected, details = strategy._select_with_prior(
                probabilities, np.zeros((4, 2)), entropy, scores, 2, guided=False
            )
        self.assertEqual(selected.tolist(), [0, 1])
        np.testing.assert_array_equal(choices[0][0], [0, 1, 2, 3])
        np.testing.assert_allclose(choices[0][1], entropy / entropy.sum())
        self.assertEqual(details['candidate_pool_size'], 4)
        np.testing.assert_array_equal(details['selection_roles'], ['exploration'] * 2)

    def test_entropy_topk_reranks_then_explores_over_the_full_pool(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy-topk'
        strategy.top_k = 2
        strategy.exploration = 0.5
        probabilities = np.full((5, 2), 0.5)
        entropy = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        scores = np.array([0.2, 0.9, 0.99, 0.1, 0.4])
        choices = []

        def choose(available, p=None):
            choices.append((available.copy(), p.copy()))
            return int(available[0])

        with patch('numpy.random.choice', side_effect=choose):
            selected, details = strategy._select_with_prior(
                probabilities, np.zeros((5, 2)), entropy, scores, 4, guided=True
            )
        self.assertEqual(selected.tolist(), [1, 0, 2, 3])
        self.assertEqual(details['candidate_pool_size'], 2)
        self.assertEqual(details['selection_roles'].tolist(), [
            'exploitation', 'exploitation', 'exploration', 'exploration',
        ])
        np.testing.assert_array_equal(choices[0][0], [2, 3, 4])
        np.testing.assert_allclose(
            choices[0][1], np.array([0.7, 0.6, 0.5]) / 1.8
        )
        self.assertEqual(details['selection_roles'].tolist().count('exploitation'), 2)

    def test_entropy_topk_uses_eighteen_exploitation_and_two_exploration_for_batch_20(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.prior = 'entropy-topk'
        strategy.top_k = 100
        strategy.exploration = 0.1
        entropy = np.arange(120, 0, -1, dtype=np.float64)
        scores = np.linspace(0.0, 1.0, len(entropy))
        probabilities = np.full((len(entropy), 2), 0.5)

        with patch(
                'numpy.random.choice',
                side_effect=lambda available, p=None: int(available[0])):
            selected, details = strategy._select_with_prior(
                probabilities, np.zeros((len(entropy), 2)), entropy,
                scores, 20, guided=True,
            )

        self.assertEqual(len(selected), 20)
        self.assertEqual(len(np.unique(selected)), 20)
        self.assertEqual(details['candidate_pool_size'], 100)
        self.assertEqual(np.count_nonzero(
            details['selection_roles'] == 'exploitation'
        ), 18)
        self.assertEqual(np.count_nonzero(
            details['selection_roles'] == 'exploration'
        ), 2)

    def test_regression_outputs_use_sigmoid_guidance_and_raw_topk_ranking(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.objective = 'regression'
        outputs = torch.tensor([-2.0, -0.5, 3.0])

        for prior in ('entropy', 'badge', 'uniform'):
            strategy.prior = prior
            scores, guidance = strategy._scores_from_outputs(outputs)
            torch.testing.assert_close(scores, outputs.sigmoid())
            torch.testing.assert_close(guidance, outputs.sigmoid())

        strategy.prior = 'entropy-topk'
        strategy.top_k = 2
        strategy.exploration = 0.0
        scores, guidance = strategy._scores_from_outputs(outputs)
        torch.testing.assert_close(scores, outputs)
        torch.testing.assert_close(guidance, outputs.sigmoid())
        selected, _ = strategy._select_with_prior(
            np.full((3, 2), 0.5), np.zeros((3, 1)),
            np.array([0.9, 0.8, 0.7]), scores.numpy(), 1, guided=True,
        )
        np.testing.assert_array_equal(selected, [1])

    def test_regression_update_uses_raw_outputs_and_huber_delta_one(self):
        strategy = ConditionalImprovementStrategy.__new__(ConditionalImprovementStrategy)
        strategy.objective = 'regression'
        strategy.device = torch.device('cpu')
        strategy.replay = ImprovementReplayBuffer(capacity=4)
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        targets = torch.tensor([-1.0, 1.0])
        strategy.replay.add(features, targets, torch.tensor([-2.0, 2.0]), 0)
        strategy.improvement_classifier = ImprovementClassifier(input_dim=2, hidden=4)
        with torch.no_grad():
            strategy.improvement_classifier.net[-1].weight.zero_()
            strategy.improvement_classifier.net[-1].bias.fill_(-0.5)
        strategy.optimizer = torch.optim.Adam(
            strategy.improvement_classifier.parameters(), lr=0.001
        )
        strategy.epochs = 1
        strategy.minibatch = 2
        strategy.update_count = 0
        raw_outputs = strategy.improvement_classifier(features).detach()
        self.assertTrue(torch.all(raw_outputs < 0))
        original_huber_loss = F.huber_loss
        calls = []

        def capture_huber(input_values, target_values, delta):
            calls.append((input_values.detach().clone(), target_values.clone(), delta))
            return original_huber_loss(input_values, target_values, delta=delta)

        with patch(
                'query_strategies.conditional_improvement.F.huber_loss',
                side_effect=capture_huber,
        ), patch(
                'query_strategies.conditional_improvement.torch.randperm',
                side_effect=lambda length, device: torch.arange(length, device=device),
        ):
            loss = strategy.update_improvement_classifier()

        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0][0], raw_outputs)
        torch.testing.assert_close(calls[0][1], targets)
        self.assertEqual(calls[0][2], 1.0)
        self.assertEqual(strategy.update_count, 1)

    def test_regression_metrics_are_preupdate_and_store_batch_targets(self):
        utilities = torch.tensor([-1.0, 1.0, 3.0])
        predictions = [-2.0, 0.5, 2.0]
        strategy = self.make_regression_observer(utilities, predictions)
        features = strategy.pending_snapshot['features'].clone()
        with patch(
                'query_strategies.conditional_improvement.compute_full_batch_loo_utilities',
                return_value=utilities,
        ), patch.object(
                strategy, 'update_improvement_classifier', return_value=0.42
        ) as update:
            details = strategy.observe([3, 5, 7], [0, 1, 1], round_index=1)

        standardized, _ = standardize_regression_utilities(utilities)
        self.assertEqual(details['pre_update_spearman'], 1.0)
        self.assertEqual(details['pre_update_auroc'], 1.0)
        self.assertIsNotNone(details['pre_update_pearson'])
        self.assertAlmostEqual(
            details['pre_update_mae'],
            float(np.mean(np.abs(np.asarray(predictions) - standardized.numpy()))),
        )
        self.assertAlmostEqual(
            details['pre_update_mse'],
            float(np.mean(np.square(np.asarray(predictions) - standardized.numpy()))),
        )
        self.assertAlmostEqual(details['raw_utility_mean'], 1.0)
        self.assertEqual(details['exploitation_utility_mean'], -1.0)
        self.assertEqual(details['exploration_utility_mean'], 2.0)
        self.assertEqual(details['regression_training_loss'], 0.42)
        self.assertFalse(details['regression_update_skipped'])
        self.assertEqual(details['regression_skipped_update_fraction'], 0.0)
        update.assert_called_once()
        replay_features, replay_targets = strategy.replay.tensors()
        torch.testing.assert_close(replay_features, features)
        torch.testing.assert_close(replay_targets, standardized)
        torch.testing.assert_close(
            torch.stack([entry['utility'] for entry in strategy.replay.entries]),
            utilities,
        )

    def test_degenerate_regression_round_skips_update_and_returns_null_metrics(self):
        utilities = torch.zeros(3)
        strategy = self.make_regression_observer(utilities, [0.0, 0.0, 0.0])
        with patch(
                'query_strategies.conditional_improvement.compute_full_batch_loo_utilities',
                return_value=utilities,
        ), patch.object(strategy, 'update_improvement_classifier') as update:
            details = strategy.observe([3, 5, 7], [0, 1, 1], round_index=1)

        update.assert_not_called()
        self.assertTrue(details['regression_update_skipped'])
        self.assertEqual(details['regression_skipped_update_fraction'], 1.0)
        self.assertIsNone(details['pre_update_spearman'])
        self.assertIsNone(details['pre_update_pearson'])
        self.assertIsNone(details['pre_update_auroc'])
        self.assertEqual(len(strategy.replay), 0)

    def test_subthreshold_regression_target_variance_skips_replay_update(self):
        utilities = torch.tensor([0.0, 1e-9, 0.0])
        strategy = self.make_regression_observer(
            utilities, [-0.1, 0.2, 0.3]
        )
        with patch(
                'query_strategies.conditional_improvement.compute_full_batch_loo_utilities',
                return_value=utilities,
        ), patch.object(strategy, 'update_improvement_classifier') as update:
            details = strategy.observe([3, 5, 7], [0, 1, 1], round_index=1)

        self.assertLess(details['raw_utility_std'], 1e-8)
        self.assertTrue(details['regression_update_skipped'])
        self.assertEqual(len(strategy.replay), 0)
        update.assert_not_called()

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
