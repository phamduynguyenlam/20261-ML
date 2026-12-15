import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from acquisition_policy import AcquisitionPolicy, FeatureSnapshot
from dataset import DataHandler4
from experiment import acquisition_rng, seed_everything, validate_resume
from models import MLP
from query_strategies.neural_acquisition import NeuralAcquisitionStrategy


torch.set_num_threads(1)


class AcquisitionPolicyTests(unittest.TestCase):
    def snapshot(self):
        seed_everything(14)
        features = torch.randn(13, 11, requires_grad=True)
        embeddings = torch.nn.functional.normalize(torch.randn(13, 4), dim=1)
        return FeatureSnapshot(np.arange(13) + 5, features, embeddings, torch.zeros(7))

    def test_sampling_recompute_negative_reward_ema_and_ppo_epochs(self):
        snapshot = self.snapshot()
        policy = AcquisitionPolicy(11, hidden=8, target_kl=1e6)
        before_features = snapshot.features.detach().clone()
        trajectory = policy.sample(snapshot, 5)
        self.assertEqual(len(set(trajectory.indices)), 5)
        self.assertEqual(len(trajectory.positions), 5)
        log_probs = policy.recompute_log_probs(snapshot, trajectory)
        torch.testing.assert_close(log_probs.detach().cpu(), trajectory.log_probs)
        self.assertFalse(trajectory.log_probs.requires_grad)
        with patch.object(policy.optimizer, 'step', wraps=policy.optimizer.step) as step:
            result = policy.update(snapshot, trajectory, -0.5)
        self.assertEqual(step.call_count, 5)
        self.assertEqual(policy.update_count, 1)
        self.assertEqual(policy.optimizer_step_count, 5)
        self.assertEqual(result['ppo_epochs_completed'], 5)
        self.assertEqual(len(result['ppo_epoch_metrics']), 5)
        self.assertEqual(result['reward'], -0.5)
        self.assertEqual(result['baseline_before'], 0)
        self.assertEqual(result['advantage'], -0.5)
        self.assertAlmostEqual(result['baseline_after'], -0.05)
        self.assertTrue(np.isfinite(result['ppo_loss']))
        self.assertTrue(np.isfinite(result['conditional_kl']))
        self.assertGreaterEqual(result['conditional_kl'], 0)
        self.assertFalse(result['ppo_early_stopped'])
        self.assertIsNone(snapshot.features.grad)
        self.assertTrue(torch.equal(before_features, snapshot.features.detach()))
        with self.assertRaisesRegex(ValueError, 'Stale trajectory'):
            policy.update(snapshot, trajectory, 0.1)
        second = policy.sample(snapshot, 5)
        result = policy.update(snapshot, second, 0.2)
        self.assertAlmostEqual(result['advantage'], 0.25)
        self.assertAlmostEqual(result['baseline_after'], -0.025)

    def test_ppo_objective_uses_step_ratios_and_clips_both_advantage_signs(self):
        old = torch.zeros(2)
        new = torch.tensor([np.log(1.5), np.log(0.5)], requires_grad=True)
        positive, ratios = AcquisitionPolicy.ppo_objective(new, old, 2.0, 0.1)
        negative, _ = AcquisitionPolicy.ppo_objective(new, old, -2.0, 0.1)
        torch.testing.assert_close(ratios, torch.tensor([1.5, 0.5], dtype=ratios.dtype))
        self.assertAlmostEqual(float(positive), -1.6, places=6)
        self.assertAlmostEqual(float(negative), 2.4, places=6)
        positive.backward()
        self.assertAlmostEqual(float(new.grad[0]), 0, places=6)
        self.assertGreater(abs(float(new.grad[1])), 0)

    def test_ppo_stops_on_full_conditional_kl_and_keeps_old_logs(self):
        snapshot = self.snapshot()
        policy = AcquisitionPolicy(11, hidden=8, learning_rate=0.1,
                                   target_kl=1e-12, ppo_epochs=5)
        trajectory = policy.sample(snapshot, 5)
        before = trajectory.log_probs.clone()
        result = policy.update(snapshot, trajectory, 0.5)
        self.assertEqual(result['ppo_epochs_completed'], 1)
        self.assertTrue(result['ppo_early_stopped'])
        self.assertGreater(result['conditional_kl'], 1e-12)
        torch.testing.assert_close(trajectory.log_probs, before)
        self.assertAlmostEqual(policy.baseline, 0.05)

    def test_sampling_is_categorical_not_argmax(self):
        snapshot = self.snapshot()
        policy = AcquisitionPolicy(11, hidden=8)
        for parameter in policy.parameters():
            torch.nn.init.zeros_(parameter)
        results = set()
        for seed in range(8):
            seed_everything(seed)
            trajectory = policy.sample(snapshot, 3)
            results.add(trajectory.positions)
            expected = torch.tensor([-np.log(13), -np.log(12), -np.log(11)], dtype=torch.float32)
            torch.testing.assert_close(trajectory.log_probs, expected)
        self.assertGreater(len(results), 1)

    def test_recompute_uses_same_selected_context_and_batch_fraction(self):
        snapshot = self.snapshot()
        policy = AcquisitionPolicy(11, hidden=8)
        inputs = []
        handle = policy.score_head[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))
        trajectory = policy.sample(snapshot, 4)
        sampled = inputs[:]
        inputs.clear()
        policy.recompute_log_probs(snapshot, trajectory)
        handle.remove()
        for expected, actual in zip(sampled, inputs):
            torch.testing.assert_close(expected, actual)
        self.assertTrue(torch.equal(sampled[0][:, -2:], torch.zeros(13, 2)))
        self.assertTrue(torch.equal(sampled[1][:, -1], torch.full((13,), 0.25)))
        self.assertGreater(float(sampled[1][:, -2].max()), 0)

    def test_state_restore_and_rng_isolation(self):
        snapshot = self.snapshot()
        policy = AcquisitionPolicy(11, hidden=8)
        seed_everything(15)
        expected = torch.rand(8)
        seed_everything(15)
        with acquisition_rng(15, 2):
            trajectory = policy.sample(snapshot, 4)
        with acquisition_rng(15, 100):
            policy.update(snapshot, trajectory, 0.3)
        self.assertTrue(torch.equal(expected, torch.rand(8)))
        state = copy.deepcopy(policy.state_dict())
        restored = AcquisitionPolicy(11, hidden=8)
        restored.load_state_dict(state)
        with acquisition_rng(15, 3):
            first = policy.sample(snapshot, 4)
        with acquisition_rng(15, 3):
            second = restored.sample(snapshot, 4)
        self.assertEqual(first.positions, second.positions)
        self.assertEqual(restored.baseline, policy.baseline)
        self.assertEqual(restored.optimizer_step_count, policy.optimizer_step_count)

    def test_legacy_checkpoint_rejected_clearly(self):
        with self.assertRaisesRegex(ValueError, 'Legacy bandit checkpoint'):
            validate_resume({'config': {'alg': 'bandit'}}, {'alg': 'acquisition'}, 'unused')

    def test_old_cli_and_flags_removed(self):
        import run
        for argv in (['--alg', 'bandit'], ['--bandit-warmup', '5']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.main(argv)


class NeuralFeatureTests(unittest.TestCase):
    def strategy(self, dim=4, classes=3, embedding=8):
        seed_everything(13)
        X = np.random.default_rng(2).normal(size=(20, dim)).astype(np.float32)
        Y = torch.arange(20) % classes
        labeled = np.zeros(20, dtype=bool)
        labeled[:5] = True
        net = MLP(dim, emb_size=embedding, num_classes=classes, dropout=0.5)
        args = dict(device='cpu', n_classes=classes, n_drop=3, transformTest=None,
                    loader_te_args=dict(batch_size=4, num_workers=0))
        strategy = NeuralAcquisitionStrategy(X, Y, labeled, net, DataHandler4, args)
        strategy.clf = copy.deepcopy(net)
        return strategy

    def test_dimensions_normalization_privacy_and_single_feature_pass(self):
        strategy = self.strategy(embedding=128, classes=10)
        with acquisition_rng(3, 1), patch.object(strategy, 'get_embedding', wraps=strategy.get_embedding) as emb, patch.object(strategy, 'predict_mc_log_probs', wraps=strategy.predict_mc_log_probs) as mc:
            first = strategy.build_detached_features(1000, 5, 2, 2.0)
        self.assertEqual(emb.call_count, 1)
        self.assertEqual(mc.call_count, 1)
        self.assertEqual(first.features.shape, (15, 142))
        self.assertFalse(first.features.requires_grad)
        self.assertFalse(first.embeddings.requires_grad)
        self.assertTrue((first.state[:3] == torch.tensor([0.007, 0.005, 0.002])).all())
        self.assertAlmostEqual(float(first.state[-2]), 2 / 3, places=6)
        self.assertEqual(float(first.state[-1]), 1)
        self.assertTrue((first.features[:, -1] <= 1.00001).all())
        expected_distance = torch.cdist(first.embeddings, torch.nn.functional.normalize(
            strategy.get_embedding(strategy.X[:5], torch.zeros(5, dtype=torch.long)), dim=1)).min(1).values / 2
        torch.testing.assert_close(first.features[:, -1], expected_distance)
        strategy.Y[5:] = 99
        with acquisition_rng(3, 1):
            changed = strategy.build_detached_features(1000, 5, 2, 2.0)
        torch.testing.assert_close(first.features, changed.features)
        torch.testing.assert_close(first.state, changed.state)
        policy = AcquisitionPolicy(142)
        trajectory = policy.sample(first, 4)
        for parameter in strategy.clf.parameters():
            parameter.grad = None
        policy.update(first, trajectory, -0.2)
        self.assertTrue(all(p.grad is None for p in strategy.clf.parameters()))

    def test_nonstandard_feature_dimension(self):
        strategy = self.strategy(embedding=7, classes=3)
        snapshot = strategy.build_detached_features(30, 5, 0, None)
        self.assertEqual(snapshot.features.shape[1], 14)
        self.assertEqual(strategy.point_feature_dim, 14)
        self.assertEqual(snapshot.state[-1], 0)


if __name__ == '__main__':
    unittest.main()
