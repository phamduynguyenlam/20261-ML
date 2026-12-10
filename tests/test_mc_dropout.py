"""MC dropout and acquisition RNG behavior."""
import contextlib
import io
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dataset import DataHandler4
from experiment import acquisition_rng, seed_everything
from models import ConsistentDropout, MLP, mc_dropout
from query_strategies.strategy import Strategy


torch.set_num_threads(1)


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


class MCDropoutTests(unittest.TestCase):
    def strategy(self, batch_size=3):
        seed_everything(19)
        X = np.random.default_rng(3).normal(size=(13, 4)).astype(np.float32)
        model = MLP(4, emb_size=32, num_classes=3, dropout=0.5)
        args = dict(device='cpu', n_classes=3, transformTest=None,
                    loader_te_args=dict(batch_size=batch_size, num_workers=0))
        strategy = Strategy(X, torch.arange(13) % 3, np.zeros(13, dtype=bool), model, DataHandler4, args)
        strategy.clf = model
        return strategy

    def test_minibatch_invariance_samples_and_label_independence(self):
        strategy = self.strategy()
        indices = np.arange(13)
        seed_everything(22)
        first = strategy.predict_mc_log_probs(indices, 5)
        strategy.args['loader_te_args']['batch_size'] = 7
        strategy.Y[:] = 99
        seed_everything(22)
        second = strategy.predict_mc_log_probs(indices, 5)
        self.assertEqual(first.shape, (13, 5, 3))
        self.assertEqual(first.dtype, torch.double)
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.equal(first[:, 0], first[:, 1]))
        torch.testing.assert_close(first.exp().sum(-1), torch.ones(13, 5, dtype=torch.double))
        seed_everything(22)
        reverse = strategy.predict_mc_log_probs(indices[::-1].copy(), 5)
        torch.testing.assert_close(second, reverse.flip(0), atol=1e-6, rtol=1e-6)
        seed_everything(22)
        legacy = strategy.predict_prob_dropout_split(strategy.X, None, 5)
        torch.testing.assert_close(legacy, second.exp().permute(1, 0, 2))

    def test_dropout_modes_and_exception_cleanup(self):
        dropout = ConsistentDropout(0.5)
        x = torch.ones(12, 64)
        dropout.train()
        trained = dropout(x)
        self.assertFalse(torch.equal(trained[0], trained[1]))
        dropout.eval()
        torch.testing.assert_close(dropout(x), x)
        with mc_dropout(dropout) as next_sample:
            first = dropout(x[:3])
            second = dropout(x[3:])
            torch.testing.assert_close(first[0], second[-1])
            next_sample()
            self.assertFalse(torch.equal(first, dropout(x[:3])))
        self.assertIsNone(dropout._mc_mask)
        self.assertFalse(dropout._mc_enabled)
        torch.testing.assert_close(dropout(x), x)

        model = nn.Sequential(nn.BatchNorm1d(64), dropout)
        model.train()
        dropout.eval()
        states = [m.training for m in model.modules()]
        buffers = {key: value.clone() for key, value in model.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with mc_dropout(model):
                model(x)
                raise RuntimeError('injected')
        self.assertEqual(states, [m.training for m in model.modules()])
        self.assertIsNone(dropout._mc_mask)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, buffers[key]))

    def test_acquisition_rng_does_not_advance_training(self):
        strategy = self.strategy()
        seed_everything(35)
        expected_torch, expected_numpy = torch.rand(4), np.random.rand(4)
        expected_python = random.random()
        expected_cuda = torch.rand(4, device='cuda') if torch.cuda.is_available() else None
        for samples in (3, 7):
            seed_everything(35)
            with acquisition_rng(35, 1):
                strategy.predict_mc_log_probs(np.arange(13), samples)
                np.random.rand(15)
                random.random()
                if expected_cuda is not None:
                    torch.rand(15, device='cuda')
            self.assertTrue(torch.equal(torch.rand(4), expected_torch))
            np.testing.assert_array_equal(np.random.rand(4), expected_numpy)
            self.assertEqual(random.random(), expected_python)
            if expected_cuda is not None:
                self.assertTrue(torch.equal(torch.rand(4, device='cuda'), expected_cuda))


if __name__ == '__main__':
    unittest.main()
