import unittest
import numpy as np
from pool_state import PoolState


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


