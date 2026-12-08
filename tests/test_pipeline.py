import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import transforms

import run
from dataset import DataHandler1, DataHandler3
from experiment import validate_query
from query_strategies.core_set import CoreSet
from query_strategies.badge_sampling import distance, init_centers
from query_strategies.strategy import Strategy
from vgg import VGG
from models import ConsistentDropout


torch.set_num_threads(1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(21)
        self.data = (rng.integers(0, 256, (24, 28, 28), dtype=np.uint8),
                     torch.arange(24) % 10,
                     rng.integers(0, 256, (12, 28, 28), dtype=np.uint8),
                     torch.arange(12) % 10)

    def tearDown(self):
        self.temporary.cleanup()

    def execute(self, name, alg='rand', extra=(), data=None):
        directory = self.root / name
        argv = ['--alg', alg, '--data', 'MNIST', '--device', 'cpu',
                '--nStart', '6', '--nQuery', '4', '--nEnd', '15',
                '--max-epochs', '1', '--seed', '7', '--nEmb', '8',
                '--output', str(directory), '--path', str(self.root / 'data'), *extra]
        with patch.object(run, 'get_dataset', return_value=data or self.data), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run.main(argv)
        return torch.load(directory / 'checkpoint.pt', weights_only=False), directory

    def test_six_methods_budget_epochs_and_shared_initial_pool(self):
        initial = []
        for alg in ('rand', 'entropy', 'coreset', 'badge', 'bald', 'batchbald'):
            saved, directory = self.execute(alg, alg, ['--dropout', '0.5', '--n-drop', '4', '--joint-samples', '20'])
            initial.append(saved['selections'][0])
            self.assertEqual([row['labeled'] for row in saved['history']], [6, 10, 14, 15])
            self.assertTrue(all(row['epochs'] == 1 for row in saved['history']))
            chosen = sum(saved['selections'], [])
            self.assertEqual(len(chosen), len(set(chosen)))
            self.assertEqual(len(pd.read_csv(directory / 'metrics.csv')), 4)
            self.assertEqual(json.loads((directory / 'selections.json').read_text()), saved['selections'])
        self.assertTrue(all(indices == initial[0] for indices in initial))

    def test_one_round_and_exact_resume(self):
        full, _ = self.execute('full', 'badge')
        first, directory = self.execute('resumed', 'badge', ['--rounds', '1'])
        self.assertEqual([row['labeled'] for row in first['history']], [6, 10])
        resumed, _ = self.execute('resumed', 'badge', ['--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual([r['accuracy'] for r in full['history']], [r['accuracy'] for r in resumed['history']])
        for key in full['model']:
            self.assertTrue(torch.equal(full['model'][key], resumed['model'][key]), key)
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.execute('resumed', 'badge', ['--seed', '8', '--resume', str(directory / 'checkpoint.pt')])

    def test_duplicate_embeddings_and_badge_distance(self):
        strategy = CoreSet.__new__(CoreSet)
        self.assertEqual(strategy.furthest_first(np.zeros((3, 2)), np.zeros((1, 2)), 3), [0, 1, 2])
        self.assertEqual(strategy.furthest_first(np.zeros((3, 2)), np.empty((0, 2)), 3), [0, 1, 2])
        factors = (np.zeros((3, 2)), np.zeros(3))
        chosen, indices, centers, distances = set(), [], None, None
        for _ in range(3):
            chosen, indices, centers, distances = init_centers(factors, factors, chosen, indices, centers, distances)
        self.assertEqual(len(set(indices)), 3)
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=(5, 3)), rng.normal(size=(5, 4))
        factors_a = a, (a*a).sum(1)
        factors_b = b, (b*b).sum(1)
        actual = distance(factors_a, factors_b, ((a[0], factors_a[1][0]), (b[0], factors_b[1][0])))
        explicit = np.einsum('ij,ik->ijk', a, b).reshape(5, -1)
        np.testing.assert_allclose(actual, np.linalg.norm(explicit - explicit[0], axis=1), atol=1e-7)

    def test_invalid_acquisitions(self):
        labeled = np.array([True, False, False])
        for batch in ([1, 1], [0, 1], [1, 3], [-1, 1], [1.0, 2.0], [1]):
            with self.assertRaises(ValueError):
                validate_query(batch, 2, labeled)

    def test_budget_edges_and_epoch_limit(self):
        saved, _ = self.execute('initial-only', extra=['--nEnd', '6', '--max-epochs', '2'])
        self.assertEqual(len(saved['history']), 1)
        self.assertEqual(saved['history'][0]['epochs'], 2)
        saved, _ = self.execute('entire-pool', 'entropy', ['--nEnd', '100'])
        self.assertEqual(saved['history'][-1]['labeled'], 24)
        self.assertEqual(len(set(sum(saved['selections'], []))), 24)

    def test_plot_csv_results(self):
        self.execute('rand', 'rand', ['--rounds', '1'])
        self.execute('entropy', 'entropy', ['--rounds', '1'])
        from scripts.plot_results import main
        target = self.root / 'curves.png'
        with patch('sys.argv', ['plot_results.py', str(self.root), '--output', str(target)]), contextlib.redirect_stdout(io.StringIO()):
            main()
        self.assertGreater(target.stat().st_size, 1000)

    def test_fashion_tensor_and_numpy(self):
        X, Y, _, _ = self.data
        for array in (X, torch.from_numpy(X)):
            x, y, index = DataHandler1(array, Y, transforms.ToTensor())[0]
            self.assertEqual(x.shape, (1, 28, 28))
        self.execute('fashion', extra=['--data', 'FashionMNIST', '--rounds', '1'])

    def test_vgg_embedding_and_resnet_training(self):
        rng = np.random.default_rng(8)
        X = rng.integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
        Y = torch.arange(8) % 10
        args = dict(device='cpu', n_classes=10, transformTest=transforms.ToTensor(),
                    loader_te_args=dict(batch_size=2, num_workers=0))
        strategy = Strategy(X, Y, np.zeros(8, dtype=bool), VGG('VGG11'), DataHandler3, args)
        strategy.clf = strategy.net
        emb, probs = strategy.get_embedding(X[:2], Y[:2], return_probs=True)
        self.assertEqual(emb.shape, (2, 512))
        self.assertEqual(probs.shape, (2, 10))
        self.execute('resnet', 'coreset', ['--data', 'CIFAR10', '--model', 'resnet', '--nEnd', '8'], (X, Y, X[:2], Y[:2]))

    def test_bald_probabilities_and_batchnorm(self):
        saved, _ = self.execute('bald', 'bald', ['--dropout', '0.5', '--n-drop', '3', '--joint-samples', '12', '--rounds', '1'])
        self.assertEqual(saved['history'][-1]['labeled'], 10)

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(4)
                self.dropout = ConsistentDropout(0.5)
                self.linear = nn.Linear(4, 10)

            def forward(self, x):
                emb = self.dropout(self.bn(x))
                return self.linear(emb), emb

        from dataset import DataHandler4
        X, Y = np.ones((8, 4), dtype=np.float32), torch.arange(8)
        args = dict(device='cpu', n_classes=10, transformTest=None,
                    loader_te_args=dict(batch_size=4, num_workers=0))
        strategy = Strategy(X, Y, np.ones(8, dtype=bool), Tiny(), DataHandler4, args)
        strategy.clf = strategy.net
        before = strategy.clf.bn.running_mean.clone()
        probs = strategy.predict_prob_dropout_split(X, Y, 3)
        torch.testing.assert_close(probs.sum(-1), torch.ones(3, 8, dtype=probs.dtype))
        self.assertFalse(torch.equal(probs[0], probs[1]))
        self.assertTrue(torch.equal(before, strategy.clf.bn.running_mean))
        self.assertTrue(strategy.clf.training)


if __name__ == '__main__':
    unittest.main()
