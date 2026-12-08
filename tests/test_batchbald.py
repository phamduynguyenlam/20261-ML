"""Mathematical and integration checks for pool-consistent BatchBALD."""
import contextlib
import io
import itertools
import random
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import run
from dataset import DataHandler4
from experiment import acquisition_rng, seed_everything
from models import ConsistentDropout, MLP, mc_dropout
from query_strategies.batch_bald import BatchBALDSampling
from query_strategies.strategy import Strategy
from batchbald.batchbald import get_bald_batch, get_batchbald_batch
from batchbald.joint_entropy import (
    DynamicJointEntropy, ExactJointEntropy, SampledJointEntropy,
)


torch.set_num_threads(1)


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def enumerated_information(probs, selected):
    """Independent enumeration of all C**len(selected) joint label outcomes."""
    categories = probs.shape[-1]
    joint = []
    for outcome in itertools.product(range(categories), repeat=len(selected)):
        per_posterior = torch.ones(probs.shape[1], dtype=torch.double)
        for index, label in zip(selected, outcome):
            per_posterior *= probs[index, :, label]
        joint.append(per_posterior.mean())
    joint = torch.stack(joint)
    joint_entropy = -torch.special.xlogy(joint, joint).sum()
    conditional = -torch.special.xlogy(probs[selected], probs[selected]).sum((0, 2)).mean()
    return (joint_entropy - conditional).item()


class EntropyTests(unittest.TestCase):
    def test_batch_one_equals_bald(self):
        torch.manual_seed(9)
        for log_probs in (torch.randn(7, 4, 3, dtype=torch.double).log_softmax(-1),
                          torch.zeros(7, 4, 3, dtype=torch.double).log_softmax(-1),
                          torch.randn(7, 1, 3, dtype=torch.double).log_softmax(-1).expand(-1, 4, -1)):
            with quiet():
                bald = get_bald_batch(log_probs, 1)
                batchbald = get_batchbald_batch(log_probs, 1, 1000)
            self.assertEqual(bald.indices, batchbald.indices)
            self.assertAlmostEqual(bald.scores[0], batchbald.scores[0], places=12)

    def test_exact_greedy_matches_direct_enumeration(self):
        torch.manual_seed(18)
        probs = torch.randn(6, 3, 2, dtype=torch.double).softmax(-1)
        expected, scores = [], []
        for _ in range(3):
            candidates = {index: enumerated_information(probs, expected + [index])
                          for index in range(len(probs)) if index not in expected}
            best = max(candidates, key=candidates.get)
            expected.append(best)
            scores.append(candidates[best])
        with quiet():
            actual = get_batchbald_batch(probs.log(), 3, 96)
        self.assertEqual(expected, actual.indices)
        torch.testing.assert_close(torch.tensor(actual.scores), torch.tensor(scores))

    def test_exact_to_sampled_threshold(self):
        torch.manual_seed(3)
        joint = DynamicJointEntropy(8, 4, 2, 2)
        log_probs = torch.randn(4, 2, 2, dtype=torch.double).log_softmax(-1)
        for i in range(3):
            joint.add_variables(log_probs[i:i + 1])
            self.assertIsInstance(joint.inner, ExactJointEntropy)
        joint.add_variables(log_probs[3:4])
        self.assertIsInstance(joint.inner, SampledJointEntropy)
        self.assertTrue(torch.isfinite(joint.compute()))

    def test_stress_batch_twenty_and_zero_probabilities(self):
        torch.manual_seed(17)
        extreme = (torch.randn(25, 20, 10, dtype=torch.double) * 25).log_softmax(-1)
        zeros = torch.full_like(extreme, -torch.inf)
        zeros[:, :, 0] = 0
        for log_probs in (extreme, zeros):
            with quiet(), patch.object(SampledJointEntropy, 'sample', wraps=SampledJointEntropy.sample) as sample:
                batch = get_batchbald_batch(log_probs, 20, 1000)
            self.assertGreater(sample.call_count, 0)
            self.assertEqual(len(set(batch.indices)), 20)
            self.assertTrue(torch.isfinite(torch.tensor(batch.scores)).all())

    def test_bad_inputs_raise_without_random_fallback(self):
        good = torch.zeros(4, 4, 3, dtype=torch.double).log_softmax(-1)
        for value in (float('nan'), float('inf')):
            bad = good.clone()
            bad[0, 0, 0] = value
            with self.assertRaises(FloatingPointError), quiet():
                get_batchbald_batch(bad, 2, 20)
        for samples in (2, 21):
            with self.assertRaises(ValueError), quiet():
                get_batchbald_batch(good, 2, samples)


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
        strategy.Y[:] = 99  # Acquisition must never consult true pool labels.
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
        dropout.eval()  # Test mixed initial training flags, including exceptions.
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

    def test_strategy_local_to_global_mapping(self):
        base = self.strategy()
        labeled = np.zeros(13, dtype=bool)
        labeled[[0, 2, 5]] = True
        args = dict(base.args, n_drop=4, joint_samples=20)
        strategy = BatchBALDSampling(base.X, base.Y, labeled, base.net, DataHandler4, args)
        strategy.clf = base.clf
        with quiet():
            batch = strategy.query(7)
        self.assertEqual(len(set(batch)), 7)
        self.assertTrue(np.issubdtype(batch.dtype, np.integer))
        self.assertFalse(labeled[batch].any())


class BatchBALDResumeTests(unittest.TestCase):
    def test_runner_forwards_shared_configuration(self):
        from scripts import run_experiments
        argv = ['run_experiments.py', '--algorithms', 'rand', 'entropy', 'coreset', 'badge', 'bald', 'batchbald',
                '--seeds', '7', '--model', 'mlp', '--lr', '0.002', '--dropout', '0.4',
                '--n-drop', '4', '--joint-samples', '20', '--nEmb', '16', '--trunc', '30',
                '--nStart', '4', '--nQuery', '3', '--nEnd', '10', '--max-epochs', '2']
        expected = dict(model='mlp', lr='0.002', dropout='0.4', n_drop='4',
                        joint_samples='20', nEmb='16', trunc='30', nStart='4',
                        nQuery='3', nEnd='10', max_epochs='2', seed='7')
        with patch('sys.argv', argv), patch.object(run_experiments.subprocess, 'run') as launch:
            run_experiments.main()
        self.assertEqual(launch.call_count, 6)
        for call in launch.call_args_list:
            command = call.args[0]
            for name, value in expected.items():
                flag = '--' + name.replace('_', '-')
                self.assertEqual(command[command.index(flag) + 1], value)

    def test_resume_matches_uninterrupted(self):
        rng = np.random.default_rng(2)
        data = (rng.integers(0, 256, (16, 28, 28), dtype=np.uint8), torch.arange(16) % 10,
                rng.integers(0, 256, (8, 28, 28), dtype=np.uint8), torch.arange(8) % 10)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(name, extra=()):
                output = root / name
                argv = ['--data', 'MNIST', '--model', 'mlp', '--alg', 'batchbald',
                        '--nStart', '4', '--nQuery', '3', '--nEnd', '10', '--nEmb', '8',
                        '--max-epochs', '1', '--dropout', '0.5', '--lr', '0.001',
                        '--n-drop', '4', '--joint-samples', '20', '--device', 'cpu',
                        '--seed', '5', '--output', str(output), '--path', str(root / 'data'), *extra]
                with patch.object(run, 'get_dataset', return_value=data), quiet():
                    run.main(argv)
                return torch.load(output / 'checkpoint.pt', weights_only=False)

            full = execute('full')
            execute('resumed', ['--rounds', '1'])
            checkpoint = root / 'resumed' / 'checkpoint.pt'
            resumed = execute('resumed', ['--resume', str(checkpoint)])
            self.assertEqual(full['selections'], resumed['selections'])
            self.assertEqual([row['accuracy'] for row in full['history']],
                             [row['accuracy'] for row in resumed['history']])
            self.assertEqual(len(set(sum(full['selections'], []))), 10)
            for key in full['model']:
                self.assertTrue(torch.equal(full['model'][key], resumed['model'][key]), key)
            for extra in (['--joint-samples', '24'], ['--n-drop', '2'], ['--dropout', '0.4']):
                with self.assertRaisesRegex(ValueError, 'configuration differs'):
                    execute('resumed', ['--resume', str(checkpoint), *extra])


if __name__ == '__main__':
    unittest.main()
