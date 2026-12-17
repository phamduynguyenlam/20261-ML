import numpy as np
import unittest

from scripts.pairwise_swap_pilot import (original_labeled_indices,
                                         swap_gain_and_interaction)


class PairwiseSwapPilotTests(unittest.TestCase):
    def test_swap_gain_and_interaction_match_proposal_example(self):
        gain, interaction = swap_gain_and_interaction(0.42, 0.43, 0.44, 0.38)
        self.assertTrue(np.isclose(gain, 0.04))
        self.assertTrue(np.isclose(interaction, 0.07))

    def test_additive_loss_has_zero_interaction(self):
        # L(i,j) = C + f(i) + f(j).
        c, fa, fb, fx, fy = 0.2, 0.1, 0.12, 0.08, 0.07
        gain, interaction = swap_gain_and_interaction(
            c + fa + fb, c + fx + fb, c + fa + fy, c + fx + fy)
        self.assertTrue(np.isclose(gain, fa + fb - fx - fy))
        self.assertTrue(np.isclose(interaction, 0))

    def test_checkpoint_truncation_maps_mask_to_original_images(self):
        state = {'config': {'seed': 3, 'trunc': 5},
                 'labeled': np.array([False, True, False, False, True])}
        expected_order = np.random.RandomState(3).permutation(20)[:5]
        np.testing.assert_array_equal(original_labeled_indices(state, 20),
                                      expected_order[[1, 4]])


if __name__ == '__main__':
    unittest.main()
