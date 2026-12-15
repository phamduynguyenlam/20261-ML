import unittest

import numpy as np
import torch

from batch_diversity import batch_diversity_metrics, batch_nearest_neighbor_distances


class BatchDiversityTests(unittest.TestCase):
    def test_nearest_neighbor_excludes_self_and_detects_duplicate_embeddings(self):
        embeddings = torch.tensor([[1., 0.], [2., 0.], [0., 1.]])
        distances = batch_nearest_neighbor_distances(embeddings)
        np.testing.assert_allclose(distances, [0, 0, np.sqrt(2)])
        metrics = batch_diversity_metrics(embeddings)
        self.assertAlmostEqual(metrics['batch_nn_distance_mean'], np.sqrt(2) / 3)
        self.assertEqual(metrics['batch_nn_distance_median'], 0)
        self.assertEqual(metrics['batch_nn_distance_min'], 0)

    def test_singleton_has_no_nearest_neighbor(self):
        self.assertEqual(batch_diversity_metrics([[1., 2.]])['batch_nn_distance_mean'], None)


if __name__ == '__main__':
    unittest.main()
