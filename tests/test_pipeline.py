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
    def test_herding_and_baselines_share_fixed_mmd_metric(self):
        opts = ['--nEnd', '10', '--rounds', '1', '--mmd-eval',
                '--mmd-dim', '16', '--mmd-bandwidth', '2']
        initial = None
        for alg in ('herding', 'rand', 'entropy'):
            saved, _ = self.execute(f'mmd-{alg}', alg, opts)
            self.assertEqual(saved['history'][-1]['labels_total'], 10)
            self.assertGreaterEqual(saved['history'][-1]['mmd_squared'], 0)
            if initial is None:
                initial = saved['history'][0]['mmd_squared']
            self.assertAlmostEqual(saved['history'][0]['mmd_squared'], initial)

    def test_per_query_oracle_context_privacy_and_resume(self):
        from query_strategies.conditional_improvement import ConditionalImprovementStrategy
        common = ['--nEnd', '14', '--ocil-utility', 'sequential-prefix',
                  '--ocil-reference', 'archive', '--ocil-observe-per-query',
                  '--ocil-epochs', '1', '--ocil-warmup-rounds', '0']
        original_query = ConditionalImprovementStrategy.query
        checked = []
        def inspect(strategy, n, oracle=None):
            import copy
            parameters = [p.detach().clone() for p in strategy.clf.parameters()]
            learner = [p.detach().clone() for p in strategy.improvement_classifier.parameters()]
            # Repeat the same trajectory RNG; change only the first revealed label.
            rng = torch.get_rng_state()
            numpy_rng = np.random.get_state()
            captured = []
            handle = strategy.improvement_classifier.register_forward_pre_hook(
                lambda _, args: captured.append(args[0].detach().cpu().clone()))
            calls = []
            def alternate(index):
                calls.append(index)
                return 0
            original_query(strategy, n, oracle=alternate)
            first_contexts = captured[:]
            captured.clear()
            torch.set_rng_state(rng)
            np.random.set_state(numpy_rng)
            alternate_calls = []
            def alternate_two(index):
                alternate_calls.append(index)
                return 1 if len(alternate_calls) == 1 else 0
            original_query(strategy, n, oracle=alternate_two)
            self.assertEqual(calls[0], alternate_calls[0])
            torch.testing.assert_close(first_contexts[0], captured[0])
            self.assertFalse(torch.allclose(first_contexts[1][:, -2:], captured[1][:, -2:]))
            handle.remove()
            torch.set_rng_state(rng)
            np.random.set_state(numpy_rng)
            asked = []
            def recording_oracle(index):
                self.assertNotIn(index, asked)
                asked.append(index)
                return oracle(index)
            # All unread labels are poisoned: selection must rely on the callback.
            old_y = strategy.Y
            strategy.Y = copy.deepcopy(old_y)
            strategy.Y[~strategy.idxs_lb] = -999
            selected = original_query(strategy, n, oracle=recording_oracle)
            strategy.Y = old_y
            self.assertEqual(asked, selected.tolist())
            self.assertEqual(len(asked), n)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(parameters, strategy.clf.parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(learner, strategy.improvement_classifier.parameters())))
            checked.append(True)
            return selected
        with patch.object(ConditionalImprovementStrategy, 'query', inspect):
            full, _ = self.execute('oracle-full', 'decal', common)
        first, directory = self.execute('oracle-resume', 'decal', [*common, '--rounds', '1'])
        resumed, _ = self.execute('oracle-resume', 'decal',
                                  [*common, '--resume', str(directory / 'checkpoint.pt')])
        self.assertTrue(checked)
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['history'][-1]['labels_total'], 14)
        for key, value in full['model'].items():
            self.assertTrue(torch.equal(value, resumed['model'][key]))
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]))
        self.assertEqual(first['improvement_state']['version'], 'decal-sequential-per-query-oracle-v1')

    def test_five_virtual_steps_resume_and_config_guard(self):
        options = ['--nEnd', '14', '--ocil-utility', 'sequential-prefix',
                   '--ocil-batch-context', 'gradient-summary',
                   '--ocil-virtual-steps', '5', '--ocil-epochs', '1']
        full, _ = self.execute('virtual-five-full', 'decal', options)
        _, directory = self.execute('virtual-five-resume', 'decal',
                                    [*options, '--rounds', '1'])
        resumed, _ = self.execute('virtual-five-resume', 'decal',
                                  [*options, '--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['config']['ocil_virtual_steps'], 5)
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]))
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.execute('virtual-five-resume', 'decal',
                         ['--nEnd', '14', '--ocil-utility', 'sequential-prefix',
                          '--ocil-batch-context', 'gradient-summary',
                          '--ocil-epochs', '1', '--resume', str(directory / 'checkpoint.pt')])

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

    def test_batch_diversity_is_logged_for_decal_and_baselines(self):
        options = ['--nEnd', '10', '--rounds', '1', '--dropout', '0.5']
        for alg in ('rand', 'entropy', 'decal'):
            saved, directory = self.execute(f'diversity-{alg}', alg, options)
            row = pd.read_csv(directory / 'metrics.csv').iloc[1]
            for field in ('batch_nn_distance_mean', 'batch_nn_distance_median',
                          'batch_nn_distance_min'):
                self.assertTrue(np.isfinite(row[field]))
                self.assertGreaterEqual(row[field], 0)
            if alg == 'decal':
                self.assertEqual(
                    saved['acquisition_history'][0]['batch_nn_distance_mean'],
                    row['batch_nn_distance_mean'],
                )

    def test_five_methods_budget_epochs_and_shared_initial_pool(self):
        initial = []
        for alg in ('rand', 'entropy', 'coreset', 'badge', 'bald'):
            saved, directory = self.execute(alg, alg, ['--dropout', '0.5', '--n-drop', '4'])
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
        total_target = self.root / 'curves_total.png'
        with patch('sys.argv', ['plot_results.py', str(self.root), '--budget-axis',
                                'labels_total', '--output', str(total_target)]), contextlib.redirect_stdout(io.StringIO()):
            main()
        self.assertGreater(total_target.stat().st_size, 1000)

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
        saved, _ = self.execute('bald', 'bald', ['--dropout', '0.5', '--n-drop', '3', '--rounds', '1'])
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

    def test_validation_budget_and_pool_separation(self):
        saved, directory = self.execute(
            'validation', 'rand',
            ['--nEnd', '14', '--val-per-round', '1'],
        )
        self.assertEqual([row['labels_train'] for row in saved['history']], [6, 9, 12])
        self.assertEqual([row['labels_val'] for row in saved['history']], [0, 1, 2])
        self.assertEqual([row['labels_total'] for row in saved['history']], [6, 10, 14])
        self.assertEqual(int(saved['labeled'].sum()), 12)
        pool = saved['pool_state']
        self.assertEqual(len(pool['train_positions']), 19)
        self.assertEqual(len(pool['validation_positions']), 5)
        train_original = set(pool['original_indices'][pool['train_positions']])
        validation_original = set(pool['original_indices'][pool['validation_positions']])
        self.assertFalse(train_original & validation_original)
        self.assertTrue(set(sum(saved['selections'], [])).issubset(train_original))
        self.assertTrue(set(pool['validation_positions']).isdisjoint(pool['train_positions']))
        rows = pd.read_csv(directory / 'metrics.csv')
        self.assertIn('labels_total', rows.columns)
        self.assertTrue(pd.isna(rows.iloc[0]['val_ce_before']))

    def test_existing_acquisition_methods_support_validation_batches(self):
        extra = [
            '--nEnd', '10', '--val-per-round', '1', '--dropout', '0.5',
            '--n-drop', '2', '--rounds', '1',
        ]
        for alg in ('rand', 'entropy', 'coreset', 'badge', 'bald'):
            saved, _ = self.execute(f'validation-{alg}', alg, extra)
            self.assertEqual(saved['history'][-1]['labels_train'], 9, alg)
            self.assertEqual(saved['history'][-1]['labels_val'], 1, alg)
            self.assertEqual(saved['history'][-1]['labels_total'], 10, alg)

    def test_acquisition_two_round_resume_matches_continuous_run(self):
        common = [
            '--nEnd', '14', '--val-per-round', '1', '--dropout', '0.5',
            '--n-drop', '2',
        ]
        full, _ = self.execute(
            'acquisition-full', 'acquisition', [*common, '--rounds', '2']
        )
        first, directory = self.execute(
            'acquisition-resumed', 'acquisition', [*common, '--rounds', '1']
        )
        self.assertEqual(first['history'][-1]['round'], 1)
        resumed, resumed_directory = self.execute(
            'acquisition-resumed', 'acquisition',
            [*common, '--rounds', '2', '--resume',
             str(directory / 'checkpoint.pt')],
        )
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['pool_state']['validation_cursor'],
                         resumed['pool_state']['validation_cursor'])
        self.assertEqual(full['acquisition']['update_count'], 2)
        self.assertEqual(resumed['acquisition']['update_count'], 2)
        details = full['acquisition_history']
        self.assertEqual(len(details), 2)
        for expected, actual in zip(full['history'], resumed['history']):
            self.assertEqual(expected['reward'], actual['reward'])
            self.assertEqual(expected['accuracy'], actual['accuracy'])
        for key, value in full['model'].items():
            self.assertTrue(torch.equal(value, resumed['model'][key]), key)
        for module in ('point_encoder', 'score_head'):
            for key, value in full['acquisition'][module].items():
                self.assertTrue(torch.equal(value, resumed['acquisition'][module][key]), key)
        self.assertTrue((resumed_directory / 'acquisition_history.json').exists())

    def test_acquisition_final_partial_batch_and_resume(self):
        common = ['--nEnd', '11', '--val-per-round', '1', '--dropout', '0.5',
                  '--n-drop', '2']
        full, _ = self.execute('partial-full', 'acquisition', common)
        _, directory = self.execute('partial-resume', 'acquisition', [*common, '--rounds', '1'])
        resumed, _ = self.execute('partial-resume', 'acquisition',
                                 [*common, '--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual([r['labels_total'] for r in full['history']], [6, 10, 11])
        self.assertEqual([r['labels_val'] for r in full['history']], [0, 1, 1])
        self.assertEqual(full['history'][-1]['labels_train'], 10)
        self.assertIsNotNone(full['history'][-1]['reward'])
        self.assertEqual(full['selections'], resumed['selections'])
        for key in full['model']:
            self.assertTrue(torch.equal(full['model'][key], resumed['model'][key]))
        for module in ('point_encoder', 'score_head'):
            for key, value in full['acquisition'][module].items():
                self.assertTrue(torch.equal(value, resumed['acquisition'][module][key]))

    def test_entire_acquisition_proposal_preserves_classifier_rng(self):
        from acquisition_policy import AcquisitionPolicy
        import random
        common = ['--nEnd', '14', '--val-per-round', '1', '--dropout', '0.5', '--n-drop', '2']
        reference, _ = self.execute('proposal-reference', 'acquisition', common)
        original_sample = AcquisitionPolicy.sample
        original_update = AcquisitionPolicy.update

        def noise():
            torch.rand(137)
            np.random.rand(137)
            random.random()
            if torch.cuda.is_available():
                torch.rand(137, device='cuda')
        def noisy_sample(policy, *args, **kwargs):
            result = original_sample(policy, *args, **kwargs)
            noise()
            return result

        def noisy_update(policy, *args, **kwargs):
            result = original_update(policy, *args, **kwargs)
            noise()
            return result

        with patch.object(AcquisitionPolicy, 'sample', noisy_sample), patch.object(AcquisitionPolicy, 'update', noisy_update):
            noisy, _ = self.execute('proposal-noisy', 'acquisition', common)
        self.assertEqual(reference['selections'], noisy['selections'])
        self.assertEqual(reference['history'][-1]['reward'], noisy['history'][-1]['reward'])
        for key in reference['model']:
            self.assertTrue(torch.equal(reference['model'][key], noisy['model'][key]), key)

    def test_test_labels_do_not_change_acquisition_actions(self):
        test_x, test_y = self.data[2], self.data[3]
        changed_data = (self.data[0], self.data[1], test_x,
                        test_y.roll(1))
        common = [
            '--nEnd', '10', '--val-per-round', '1', '--dropout', '0.5',
            '--n-drop', '2', '--rounds', '1',
        ]
        first, _ = self.execute('test-labels-a', 'acquisition', common, self.data)
        second, _ = self.execute('test-labels-b', 'acquisition', common, changed_data)
        self.assertEqual(first['selections'], second['selections'])
        def without_times(history):
            return [{k: v for k, v in row.items() if not k.endswith('_seconds')} for row in history]
        self.assertEqual(without_times(first['acquisition_history']), without_times(second['acquisition_history']))

    def test_acquisition_tiny_last_budget_and_exhausted_training_pool(self):
        common = ['--val-per-round', '1', '--dropout', '0.5', '--n-drop', '2']
        tiny, _ = self.execute('tiny-acquisition', 'acquisition', [*common, '--nEnd', '7'])
        self.assertEqual(tiny['history'][-1]['labels_total'], 7)
        self.assertIsNone(tiny['history'][-1]['reward'])
        self.assertEqual(tiny['acquisition']['update_count'], 0)
        exhausted, _ = self.execute('exhausted-acquisition', 'acquisition',
                                    [*common, '--nStart', '19', '--nEnd', '24'])
        self.assertEqual(exhausted['history'][-1]['labels_total'], 24)
        self.assertEqual(exhausted['history'][-1]['labels_train'], 19)
        self.assertEqual(exhausted['history'][-1]['labels_val'], 5)

    def test_decal_rounds_resume_and_online_state(self):
        common = [
            '--nEnd', '14', '--ocil-warmup-rounds', '1',
            '--ocil-epochs', '2', '--ocil-minibatch', '4',
            '--ocil-use-labeled-distance', '0',
        ]
        full, _ = self.execute('decal-full', 'decal', [*common, '--rounds', '2'])
        first, directory = self.execute(
            'decal-resumed', 'decal', [*common, '--rounds', '1']
        )
        self.assertEqual(full['config']['alg'], 'decal')
        self.assertEqual(full['config']['ocil_prior'], 'entropy')
        self.assertEqual(full['config']['ocil_top_k'], 100)
        self.assertEqual(full['config']['ocil_utility'], 'full-batch-loo')
        self.assertEqual(full['config']['ocil_target'], 'sign')
        self.assertEqual(full['config']['ocil_objective'], 'classification')
        self.assertEqual(first['improvement_state']['completed_rounds'], 1)
        resumed, resumed_directory = self.execute(
            'decal-resumed', 'decal',
            [*common, '--resume', str(directory / 'checkpoint.pt')],
        )

        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['improvement_state']['completed_rounds'], 2)
        self.assertEqual(full['improvement_state']['update_count'],
                         resumed['improvement_state']['update_count'])
        self.assertEqual(
            [entry['reference_size'] for entry in full['acquisition_history']],
            [6, 10],
        )
        def without_times(history):
            return [{key: value for key, value in item.items()
                     if not key.endswith('_seconds')} for item in history]
        self.assertEqual(without_times(full['acquisition_history']),
                         without_times(resumed['acquisition_history']))
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]), key)
        for expected, actual in zip(full['history'], resumed['history']):
            self.assertEqual(expected['accuracy'], actual['accuracy'])
        self.assertTrue((resumed_directory / 'acquisition_history.json').exists())
        self.assertIn('improvement_update_seconds', full['history'][-1])
        for key in ('ocil_utility_mean', 'ocil_utility_std',
                    'ocil_positive_utility_fraction', 'ocil_pre_update_auroc',
                    'ocil_classifier_score_mean', 'ocil_classifier_score_std',
                    'ocil_contribution_seconds'):
            self.assertIn(key, pd.read_csv(resumed_directory / 'metrics.csv').columns)

    def test_sequential_decal_privacy_frozen_selection_and_resume(self):
        from query_strategies.conditional_improvement import ConditionalImprovementStrategy
        common = ['--nEnd', '14', '--ocil-utility', 'sequential-prefix',
                  '--ocil-batch-context', 'gradient-summary',
                  '--ocil-prior', 'entropy', '--ocil-warmup-rounds', '0',
                  '--ocil-epochs', '1', '--ocil-minibatch', '4']
        observed_calls = []
        original_query = ConditionalImprovementStrategy.query

        def checked_query(strategy, n):
            classifier_before = [p.detach().clone() for p in strategy.clf.parameters()]
            learner_before = [p.detach().clone() for p in strategy.improvement_classifier.parameters()]
            with patch.object(strategy, 'get_embedding', wraps=strategy.get_embedding) as embedding:
                selected = original_query(strategy, n)
            self.assertEqual(embedding.call_count, 1)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                classifier_before, strategy.clf.parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                learner_before, strategy.improvement_classifier.parameters())))
            observed_calls.append(1)
            return selected

        with patch.object(ConditionalImprovementStrategy, 'query', checked_query):
            full, _ = self.execute('sequential-full', 'decal', [*common, '--rounds', '2'])
        first, directory = self.execute('sequential-resume', 'decal',
                                        [*common, '--rounds', '1'])
        resumed, _ = self.execute('sequential-resume', 'decal',
                                  [*common, '--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual(len(observed_calls), 2)
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['config']['ocil_utility'], 'sequential-prefix')
        self.assertEqual(first['improvement_state']['version'],
                         ConditionalImprovementStrategy.SEQUENTIAL_VERSION)
        self.assertEqual(first['improvement_state']['replay']['version'],
                         'ocil-replay-sequential-prefix-v1')
        self.assertEqual(len(full['acquisition_history'][0]['position_pre_update_auroc']), 4)
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]))

        original_order = np.random.RandomState(7).permutation(len(self.data[1]))
        initial = np.arange(len(self.data[1]))
        np.random.default_rng(7).shuffle(initial)
        changed_labels = self.data[1].clone()
        changed_labels[np.setdiff1d(np.arange(len(initial)), original_order[initial[:6]])] = 9
        changed_data = (self.data[0], changed_labels, self.data[2], self.data[3])
        original, _ = self.execute('sequential-label-a', 'decal',
                                   [*common, '--nEnd', '10', '--rounds', '1'])
        changed, _ = self.execute('sequential-label-b', 'decal',
                                  [*common, '--nEnd', '10', '--rounds', '1'], changed_data)
        self.assertEqual(original['selections'], changed['selections'])
        old_features = original['improvement_state']['replay']['entries']
        new_features = changed['improvement_state']['replay']['entries']
        for left, right in zip(old_features, new_features):
            torch.testing.assert_close(left['features'], right['features'])

    def test_sequential_decal_supports_existing_priors(self):
        for prior in ('entropy', 'uniform', 'badge', 'entropy-topk'):
            extra = ['--nEnd', '10', '--rounds', '1',
                     '--ocil-utility', 'sequential-prefix',
                     '--ocil-batch-context', 'gradient-summary',
                     '--ocil-prior', prior, '--ocil-warmup-rounds', '0',
                     '--ocil-epochs', '1', '--ocil-top-k', '8']
            saved, _ = self.execute(f'sequential-{prior}', 'decal', extra)
            self.assertEqual(len(saved['selections'][1]), 4)
            self.assertEqual(len(set(saved['selections'][1])), 4)
            self.assertEqual(saved['acquisition_history'][0]['utility_mode'],
                             'sequential-prefix')

    def test_future_reference_waits_and_resume_matches(self):
        common = ['--nEnd', '22', '--nQuery', '4', '--ocil-utility', 'sequential-prefix',
                  '--ocil-batch-context', 'gradient-summary', '--ocil-reference', 'future',
                  '--ocil-future-rounds', '2', '--ocil-epochs', '1',
                  '--ocil-warmup-rounds', '0']
        full, _ = self.execute('future-full', 'decal', common)
        first, directory = self.execute('future-resume', 'decal', [*common, '--rounds', '2'])
        self.assertEqual(len(first['improvement_state']['pending_targets']), 2)
        self.assertEqual(len(first['improvement_state']['replay']['entries']), 0)
        resumed, _ = self.execute('future-resume', 'decal',
                                  [*common, '--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(len(full['improvement_state']['pending_targets']), 2)
        self.assertEqual(len(full['improvement_state']['replay']['entries']), 8)
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]))
        completed = [c for row in full['acquisition_history'] for c in row['completed_targets']]
        self.assertEqual([(c['origin_round'], c['target_round'], c['future_reference_size'])
                          for c in completed], [(1, 3, 8), (2, 4, 8)])
        for item in completed:
            self.assertTrue(set(item['reference_indices']).isdisjoint(
                full['selections'][item['origin_round']]))
        from improvement_classifier import compute_sequential_prefix_utilities
        record = first['improvement_state']['pending_targets'][0]
        target = completed[0]
        indices = np.asarray(target['reference_indices'])
        positions = np.searchsorted(record['pool_indices'], indices)
        order = np.random.RandomState(7).permutation(len(self.data[1]))
        labels = self.data[1][order[indices]]
        expected = compute_sequential_prefix_utilities(
            record['embeddings'], record['probabilities'], record['labels'],
            record['pool_embeddings'][positions], record['pool_probabilities'][positions],
            labels, learning_rate=0.01, head_has_bias=record['head_has_bias'])
        torch.testing.assert_close(expected, torch.tensor(target['utilities'], dtype=torch.float64))
        resumed_completed = [c for row in resumed['acquisition_history'] for c in row['completed_targets']]
        for a, b in zip(completed, resumed_completed):
            for key in ('origin_round', 'target_round', 'reference_indices', 'targets', 'utilities'):
                self.assertEqual(a[key], b[key])

    def test_historical_cross_targets_and_resume(self):
        common = ['--nEnd', '22', '--nQuery', '4', '--ocil-utility', 'sequential-prefix',
                  '--ocil-batch-context', 'gradient-summary', '--ocil-reference',
                  'historical-cross', '--ocil-history-states', '3',
                  '--ocil-epochs', '1', '--ocil-warmup-rounds', '0']
        full, _ = self.execute('historical-full', 'decal', common)
        first, directory = self.execute('historical-resume', 'decal',
                                        [*common, '--rounds', '2'])
        resumed, _ = self.execute('historical-resume', 'decal',
                                  [*common, '--resume', str(directory / 'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(first['improvement_state']['replay']['version'],
                         'ocil-replay-historical-cross-v1')
        for key, value in full['improvement_state']['classifier'].items():
            self.assertTrue(torch.equal(value, resumed['improvement_state']['classifier'][key]))
        a = [x for row in full['acquisition_history'] for x in row['completed_targets']]
        b = [x for row in resumed['acquisition_history'] for x in row['completed_targets']]
        self.assertEqual([(x['state_round'], x['query_round'], x['reference_size']) for x in a],
                         [(1, 3, 4), (2, 4, 4), (1, 4, 8)])
        for expected, actual in zip(a, b):
            for key in ('state_round', 'query_round', 'targets', 'utilities', 'reference_indices'):
                self.assertEqual(expected[key], actual[key])
            self.assertTrue(set(expected['reference_indices']).isdisjoint(
                expected['queried_indices']))
        self.assertTrue(all('labels' not in snapshot for snapshot in
                            full['improvement_state']['historical_snapshots']))
        self.assertEqual(full['improvement_state']['update_count'], 2)

    def test_decal_regression_supports_all_priors_and_resume_compatibility(self):
        common = [
            '--nEnd', '14', '--ocil-objective', 'regression',
            '--ocil-warmup-rounds', '0', '--ocil-epochs', '1',
            '--ocil-minibatch', '4', '--ocil-use-labeled-distance', '0',
            '--ocil-exploration', '0.25',
        ]
        full_entropy = None
        for prior in ('entropy', 'badge', 'entropy-topk', 'uniform'):
            extra = [*common, '--ocil-prior', prior]
            if prior == 'entropy-topk':
                extra += ['--ocil-top-k', '8']
            result, _ = self.execute(f'decal-regression-{prior}', 'decal', extra)
            if prior == 'entropy':
                full_entropy = result
            self.assertEqual(result['config']['ocil_objective'], 'regression')
            self.assertEqual(len(result['acquisition_history']), 2)
            guided_details = result['acquisition_history'][1]
            self.assertIsNotNone(guided_details['predicted_utility_mean'])
            self.assertIsNotNone(guided_details['guidance_score_mean'])
            self.assertIn('pre_update_spearman', guided_details)
            self.assertIn('pre_update_pearson', guided_details)
            self.assertIn('pre_update_mae', guided_details)
            self.assertIn('pre_update_mse', guided_details)
            if prior == 'entropy-topk':
                self.assertEqual(guided_details['candidate_pool_size'], 8)
                self.assertEqual(guided_details['exploitation_count'], 3)
                self.assertEqual(guided_details['exploration_count'], 1)

        partial, directory = self.execute(
            'decal-regression-resume', 'decal',
            [*common, '--rounds', '1', '--ocil-prior', 'entropy'],
        )
        self.assertEqual(partial['config']['ocil_objective'], 'regression')
        resumed, _ = self.execute(
            'decal-regression-resume', 'decal',
            [*common, '--ocil-prior', 'entropy',
             '--resume', str(directory / 'checkpoint.pt')],
        )
        self.assertEqual(len(resumed['history']), 3)
        self.assertEqual(resumed['improvement_state']['completed_rounds'], 2)
        self.assertEqual(resumed['selections'], full_entropy['selections'])
        self.assertEqual(
            [row['accuracy'] for row in resumed['history']],
            [row['accuracy'] for row in full_entropy['history']],
        )
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.execute(
                'decal-regression-resume', 'decal',
                ['--nEnd', '14', '--ocil-objective', 'classification',
                 '--ocil-prior', 'entropy',
                 '--resume', str(directory / 'checkpoint.pt')],
            )

    def test_decal_uniform_classifier_scores_the_full_unlabeled_pool(self):
        result, _ = self.execute(
            'decal-uniform-classifier', 'decal',
            ['--nEnd', '14', '--rounds', '2', '--ocil-prior', 'uniform',
             '--ocil-warmup-rounds', '0', '--ocil-epochs', '1',
             '--ocil-minibatch', '4', '--ocil-use-labeled-distance', '0'],
        )
        self.assertEqual(result['config']['ocil_objective'], 'classification')
        self.assertEqual(result['config']['ocil_prior'], 'uniform')
        guided_details = result['acquisition_history'][1]
        self.assertEqual(guided_details['candidate_pool_size'], 14)
        self.assertIsNone(guided_details['exploitation_count'])
        self.assertIsNotNone(guided_details['classifier_score_mean'])
        self.assertIsNotNone(guided_details['classifier_loss'])

    def test_decal_rejects_legacy_alignment_checkpoint(self):
        _, directory = self.execute(
            'decal-legacy', 'decal', ['--nEnd', '14', '--rounds', '1'],
        )
        checkpoint_path = directory / 'checkpoint.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        checkpoint['config']['alg'] = 'ocil'
        checkpoint['config'].pop('ocil_utility')
        checkpoint['config']['ocil_target'] = 'median'
        torch.save(checkpoint, checkpoint_path)

        with self.assertRaisesRegex(ValueError, 'ocil_utility'):
            self.execute(
                'decal-legacy', 'decal',
                ['--nEnd', '14', '--rounds', '2', '--resume', str(checkpoint_path)],
            )

    def test_decal_rejects_split_loo_checkpoint(self):
        _, directory = self.execute(
            'decal-split-loo', 'decal', ['--nEnd', '14', '--rounds', '1'],
        )
        checkpoint_path = directory / 'checkpoint.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        checkpoint['config']['ocil_utility'] = 'loo'
        torch.save(checkpoint, checkpoint_path)

        with self.assertRaisesRegex(ValueError, 'ocil_utility'):
            self.execute(
                'decal-split-loo', 'decal',
                ['--nEnd', '14', '--rounds', '2', '--resume', str(checkpoint_path)],
            )

    def test_decal_rejects_pre_reranking_entropy_topk_checkpoint(self):
        _, directory = self.execute(
            'decal-old-topk', 'decal',
            ['--nEnd', '14', '--rounds', '1', '--ocil-prior', 'entropy-topk',
             '--ocil-top-k', '4'],
        )
        checkpoint_path = directory / 'checkpoint.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        checkpoint['config'].pop('ocil_acquisition_version')
        torch.save(checkpoint, checkpoint_path)

        with self.assertRaisesRegex(ValueError, 'ocil_acquisition_version'):
            self.execute(
                'decal-old-topk', 'decal',
                ['--nEnd', '14', '--rounds', '2', '--ocil-prior', 'entropy-topk',
                 '--ocil-top-k', '4', '--resume', str(checkpoint_path)],
            )

    def test_decal_no_classifier_checkpoint_resume(self):
        common = [
            '--nEnd', '14', '--ocil-warmup-rounds', '1',
            '--ocil-exploration', '0.2', '--ocil-guidance-power', '0',
            '--ocil-prior', 'entropy-topk', '--ocil-top-k', '10',
        ]
        full, _ = self.execute(
            'decal-no-classifier-full', 'decal-no-classifier',
            [*common, '--rounds', '2'],
        )
        first, directory = self.execute(
            'decal-no-classifier-resume', 'decal-no-classifier',
            [*common, '--rounds', '1'],
        )
        self.assertEqual(first['strategy_state']['completed_rounds'], 1)
        self.assertIsNone(full['improvement_state'])
        self.assertEqual(full['strategy_state']['completed_rounds'], 2)
        self.assertEqual(full['acquisition_history'][0]['candidate_pool_size'], 18)
        self.assertEqual(full['acquisition_history'][0]['exploitation_count'], 0)
        self.assertEqual(full['acquisition_history'][0]['exploration_count'], 4)
        self.assertEqual(full['acquisition_history'][1]['candidate_pool_size'], 10)
        self.assertEqual(full['acquisition_history'][1]['exploitation_count'], 3)
        self.assertEqual(full['acquisition_history'][1]['exploration_count'], 1)
        no_classifier_metrics = pd.read_csv(directory / 'metrics.csv')
        self.assertIn('ocil_utility_mean', no_classifier_metrics.columns)
        self.assertTrue(no_classifier_metrics['ocil_utility_mean'].isna().all())

        resumed, resumed_directory = self.execute(
            'decal-no-classifier-resume', 'decal-no-classifier',
            [*common, '--resume', str(directory / 'checkpoint.pt')],
        )
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(
            full['strategy_state'], resumed['strategy_state']
        )
        self.assertTrue((resumed_directory / 'acquisition_history.json').exists())
        self.assertEqual(
            full['acquisition_history'], resumed['acquisition_history']
        )

    def test_decal_does_not_read_unqueried_pool_labels(self):
        X, Y, X_test, Y_test = self.data
        options = [
            '--nEnd', '14', '--rounds', '2', '--trunc', '-1',
            '--ocil-use-labeled-distance', '0',
            '--ocil-warmup-rounds', '1', '--ocil-epochs', '1',
        ]
        original, _ = self.execute('decal-labels-original', 'decal', options)
        revealed_before_second_query = (
            original['selections'][0] + original['selections'][1]
        )
        unlabeled = np.ones(len(Y), dtype=bool)
        unlabeled[revealed_before_second_query] = False
        changed_labels = Y.clone()
        changed_labels[torch.as_tensor(unlabeled)] = (
            changed_labels[torch.as_tensor(unlabeled)] + 3
        ) % 10
        changed_data = (X, changed_labels, X_test, Y_test)
        changed, _ = self.execute(
            'decal-labels-changed', 'decal', options, changed_data
        )
        self.assertEqual(original['selections'], changed['selections'])

    def test_decal_requires_no_validation_budget(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.execute('decal-validation', 'decal', ['--val-per-round', '1'])

    def test_decal_warmup_matches_unmodified_badge_selection(self):
        baseline, _ = self.execute(
            'badge-warmup', 'badge', ['--nEnd', '10', '--rounds', '1']
        )
        warmup, _ = self.execute(
            'decal-warmup', 'decal',
            ['--nEnd', '10', '--rounds', '1',
             '--ocil-prior', 'badge', '--ocil-warmup-rounds', '3'],
        )
        self.assertEqual(baseline['selections'][1], warmup['selections'][1])

    def test_decal_entropy_topk_prior_runs_and_is_checkpointed(self):
        result, _ = self.execute(
            'decal-entropy-topk', 'decal',
            ['--nEnd', '14', '--rounds', '1', '--ocil-prior', 'entropy-topk',
             '--ocil-top-k', '4'],
        )
        self.assertEqual(result['config']['ocil_prior'], 'entropy-topk')
        self.assertEqual(result['config']['ocil_top_k'], 4)
        details = result['acquisition_history'][0]
        self.assertEqual(details['candidate_pool_size'], 18)
        self.assertEqual(details['exploitation_count'], 0)
        self.assertEqual(details['exploration_count'], 4)
        self.assertEqual(details['exploration_utility_mean'], details['utility_mean'])
        self.assertIsNone(details['exploitation_utility_mean'])

    def test_runner_forwards_cifar_augmentation(self):
        from scripts import run_experiments

        with patch('sys.argv', [
            'run_experiments.py', '--data', 'CIFAR10', '--algorithms', 'decal',
            '--seeds', '0', '--nStart', '2', '--nQuery', '2', '--nEnd', '4',
        ]), patch.object(run_experiments.subprocess, 'run') as subprocess_run:
            run_experiments.main()
        command = subprocess_run.call_args.args[0]
        self.assertEqual(command[command.index('--alg') + 1], 'decal')
        self.assertEqual(command[command.index('--aug') + 1], '1')
        self.assertEqual(command[command.index('--val-per-round') + 1], '0')

    def test_runner_forwards_new_ocil_options(self):
        from scripts import run_experiments

        with patch('sys.argv', [
            'run_experiments.py', '--algorithms', 'decal', '--seeds', '0',
            '--ocil-prior', 'entropy-topk', '--ocil-top-k', '100',
            '--ocil-guidance-power', '2', '--ocil-virtual-lr', '0.03',
            '--ocil-target', 'median', '--ocil-objective', 'regression',
        ]), patch.object(run_experiments.subprocess, 'run') as subprocess_run:
            run_experiments.main()
        command = subprocess_run.call_args.args[0]
        for flag, value in (
                ('--ocil-prior', 'entropy-topk'),
                ('--ocil-top-k', '100'),
                ('--ocil-guidance-power', '2.0'),
                ('--ocil-virtual-lr', '0.03'),
                ('--ocil-target', 'median'),
                ('--ocil-objective', 'regression')):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(command[command.index('--ocil-utility') + 1], 'full-batch-loo')
        self.assertEqual(command[command.index('--ocil-batch-context') + 1], 'none')
        self.assertNotIn('--ocil-loo-repeats', command)
        self.assertEqual(command[command.index('--trunc') + 1], '10000')

    def test_runner_forwards_uniform_prior(self):
        from scripts import run_experiments

        with patch('sys.argv', [
            'run_experiments.py', '--algorithms', 'decal', '--seeds', '0',
            '--ocil-prior', 'uniform',
        ]), patch.object(run_experiments.subprocess, 'run') as subprocess_run:
            run_experiments.main()
        command = subprocess_run.call_args.args[0]
        self.assertEqual(command[command.index('--ocil-prior') + 1], 'uniform')
        self.assertEqual(command[command.index('--ocil-objective') + 1], 'classification')

    def test_runner_forwards_decal_no_classifier(self):
        from scripts import run_experiments

        with patch('sys.argv', [
            'run_experiments.py', '--algorithms', 'decal-no-classifier',
            '--seeds', '0', '--ocil-warmup-rounds', '2',
            '--ocil-exploration', '0.25', '--ocil-prior', 'entropy-topk',
            '--ocil-top-k', '100',
        ]), patch.object(run_experiments.subprocess, 'run') as subprocess_run:
            run_experiments.main()
        command = subprocess_run.call_args.args[0]
        self.assertEqual(command[command.index('--alg') + 1], 'decal-no-classifier')
        self.assertEqual(command[command.index('--ocil-warmup-rounds') + 1], '2')
        self.assertEqual(command[command.index('--ocil-exploration') + 1], '0.25')
        self.assertEqual(command[command.index('--ocil-prior') + 1], 'entropy-topk')
        self.assertEqual(command[command.index('--ocil-top-k') + 1], '100')
        self.assertEqual(command[command.index('--val-per-round') + 1], '0')

    def test_default_truncation_limits_dataset_to_10000(self):
        data = (
            np.zeros((10001, 28, 28), dtype=np.uint8),
            torch.arange(10001) % 10,
            np.zeros((2, 28, 28), dtype=np.uint8),
            torch.tensor([0, 1]),
        )
        output = self.root / 'default-trunc'
        stdout = io.StringIO()
        argv = [
            '--alg', 'rand', '--data', 'MNIST', '--device', 'cpu',
            '--nStart', '6', '--nQuery', '1', '--nEnd', '6',
            '--max-epochs', '1', '--seed', '7', '--nEmb', '8',
            '--output', str(output), '--path', str(self.root / 'data'),
        ]
        with patch.object(run, 'get_dataset', return_value=data), contextlib.redirect_stdout(stdout):
            run.main(argv)
        self.assertIn('number of unlabeled train pool: 9994', stdout.getvalue())


if __name__ == '__main__':
    unittest.main()
