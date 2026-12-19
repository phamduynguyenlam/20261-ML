import unittest
import numpy as np
import torch
from distribution_fit import pool_features, mmd_squared, greedy_mmd


class DistributionFitTests(unittest.TestCase):
    def test_greedy_matches_direct_mmd_and_never_requeries(self):
        features = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        labeled = np.array([True, False, False, False])
        chosen = greedy_mmd(features, labeled, 2)
        self.assertEqual(len(set(chosen)), 2)
        for index in chosen:
            candidates = [i for i in range(4) if not labeled[i]]
            expected = min(candidates, key=lambda i: mmd_squared(features, labeled | (np.arange(4) == i)))
            self.assertEqual(index, expected)
            labeled[index] = True

    def test_fixed_features_ignore_labels_and_global_rng(self):
        images = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
        torch.manual_seed(11)
        expected = torch.rand(1)
        torch.manual_seed(11)
        first = pool_features(images, 3, dimension=16)
        second = pool_features(images, 3, dimension=16)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(torch.rand(1), expected)


if __name__ == '__main__':
    unittest.main()
