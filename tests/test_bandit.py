import copy
import unittest

import numpy as np
import torch

from bandit import RewardBandit
from dataset import DataHandler4
from models import MLP
from pool_state import PoolState
from query_strategies.contextual_bandit import ContextualBanditStrategy


class PoolStateTests(unittest.TestCase):
    def test_partition_mapping_and_budget_independence(self):
        original = np.arange(100, 1100, dtype=np.int64)
        first = PoolState(1000, 7, 100, original_indices=original)
        second = PoolState(1000, 7, 100, original_indices=original)

        self.assertEqual(len(first.train_positions), 800)
        self.assertEqual(len(first.validation_positions), 200)
        np.testing.assert_array_equal(first.train_positions, second.train_positions)
        np.testing.assert_array_equal(first.validation_order, second.validation_order)
        self.assertEqual(first.labels_train, 100)
        self.assertEqual(first.labels_val, 0)
        self.assertFalse(set(first.train_original_indices) & set(first.validation_order))

        opened_validation = first.reveal_next_validation(3)
        np.testing.assert_array_equal(
            first.positions_for_original(opened_validation),
            first.validation_positions[:3],
        )
        opened_train = first.reveal_training(np.flatnonzero(~first.train_mask)[:4])
        self.assertEqual(len(opened_train), 4)
        self.assertEqual((first.labels_train, first.labels_val, first.labels_total),
                         (104, 3, 107))

        restored = PoolState(1000, 7, 100, original_indices=original)
        restored.load_state_dict(first.state_dict())
        np.testing.assert_array_equal(restored.train_mask, first.train_mask)
        self.assertEqual(restored.validation_cursor, 3)

    def test_invalid_or_duplicate_reveals_are_rejected(self):
        pool = PoolState(20, 2, 4)
        with self.assertRaisesRegex(ValueError, 'already labeled'):
            pool.reveal_training(pool.initial_train_indices[:1])
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            pool.reveal_training(np.array([1, 1]))
        with self.assertRaisesRegex(ValueError, 'validation reveal'):
            pool.reveal_next_validation(pool.validation_remaining + 1)


class RewardBanditTests(unittest.TestCase):
    def test_negative_reward_replay_update_and_model_isolation(self):
        torch.manual_seed(4)
        classifier = MLP((4,), emb_size=5, num_classes=3)
        classifier_before = {key: value.clone()
                             for key, value in classifier.state_dict().items()}
        bandit = RewardBandit(3, 'cpu', hidden=4, learning_rate=0.001,
                              epsilon=0.0, updates=2)
        bandit.observe(np.array([0.1, 0.2, 0.3], dtype=np.float32), -0.5)
        self.assertEqual(len(bandit.replay), 1)
        self.assertEqual(bandit.replay[0][1], -0.5)

        elapsed, loss = bandit.update_if_ready(6, 5, seed=11)
        self.assertGreaterEqual(elapsed, 0)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(bandit.update_count, 2)
        for key, value in classifier.state_dict().items():
            self.assertTrue(torch.equal(value, classifier_before[key]))

        restored = RewardBandit(3, 'cpu', hidden=4, learning_rate=0.001,
                                epsilon=0.0, updates=2)
        restored.load_state_dict(bandit.state_dict())
        np.testing.assert_array_equal(
            restored.predict(np.array([[0.1, 0.2, 0.3]], dtype=np.float32)),
            bandit.predict(np.array([[0.1, 0.2, 0.3]], dtype=np.float32)),
        )
        self.assertEqual(len(restored.replay), 1)

    def test_warmup_is_round_robin(self):
        bandit = RewardBandit(2, 'cpu', hidden=3, epsilon=1.0, updates=1)
        features = np.zeros((4, 2), dtype=np.float32)
        selected = [
            bandit.select(features, rd, seed=5, warmup_rounds=5)['action']
            for rd in range(1, 6)
        ]
        self.assertEqual(selected, [0, 1, 2, 3, 0])


class ContextualBanditPrivacyTests(unittest.TestCase):
    def test_unopened_labels_do_not_change_proposals_or_features(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(20, 4)).astype(np.float32)
        Y = torch.arange(20) % 3
        mask = np.zeros(20, dtype=bool)
        mask[:5] = True
        args = {
            'device': 'cpu',
            'n_classes': 3,
            'transformTest': None,
            'loader_tr_args': {'batch_size': 5, 'num_workers': 0},
            'loader_te_args': {'batch_size': 5, 'num_workers': 0},
            'lr': 0.01,
            'n_epoch': 1,
            'n_drop': 2,
            'max_epochs': 1,
        }
        torch.manual_seed(15)
        net = MLP((4,), emb_size=6, num_classes=3, dropout=0.25)
        first = ContextualBanditStrategy(
            X, Y, mask.copy(), net, DataHandler4, args
        )
        first.clf = copy.deepcopy(net)

        changed = Y.clone()
        changed[~torch.as_tensor(mask)] = (changed[~torch.as_tensor(mask)] + 1) % 3
        second = ContextualBanditStrategy(
            X, changed, mask.copy(), net, DataHandler4, args
        )
        second.clf = copy.deepcopy(net)

        first_candidates, first_features, _ = first.propose(
            2, seed=19, round_number=1, total_budget=12,
            labels_train=5, labels_val=0, latest_val_ce=None,
        )
        second_candidates, second_features, _ = second.propose(
            2, seed=19, round_number=1, total_budget=12,
            labels_train=5, labels_val=0, latest_val_ce=None,
        )
        for arm in first.ARM_NAMES:
            np.testing.assert_array_equal(first_candidates[arm], second_candidates[arm])
        np.testing.assert_array_equal(first_features, second_features)


if __name__ == '__main__':
    unittest.main()
