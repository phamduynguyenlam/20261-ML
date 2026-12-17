import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.axes import Axes
import pandas as pd

import plot
from scripts.plot_results import display_label


class DecalPlotTests(unittest.TestCase):
    def test_different_final_budgets_can_plot_shared_requested_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for algorithm, end in (('decal', 4), ('rand', 3)):
                directory = root / algorithm
                directory.mkdir()
                (directory / 'config.json').write_text(json.dumps({
                    'alg': algorithm, 'data': 'MNIST', 'seed': 0,
                    'model': 'mlp', 'nStart': 2, 'nQuery': 1, 'nEnd': end,
                }), encoding='utf-8')
                (directory / 'metrics.csv').write_text(
                    'round,labels_total,accuracy\n' + ''.join(
                        f'{i},{i + 2},0.8\n' for i in range(end - 1)), encoding='utf-8')
            frame, _ = plot.load_decal_comparison(root / 'decal', [root / 'rand'], budget=3)
            self.assertEqual(set(frame['labels_total']), {2, 3})
            output = root / 'comparison.pdf'
            plot.main(['--decal', str(root / 'decal'), '--baselines', str(root / 'rand'),
                       '--budget', '3', '--output', str(output), '--no-show'])
            self.assertTrue(output.exists())
            with self.assertRaisesRegex(ValueError, 'common maximum'):
                plot.load_decal_comparison(root / 'decal', [root / 'rand'], budget=4)

    def test_plot_labels_distinguish_decal_objectives_and_ablation(self):
        self.assertEqual(display_label('decal', 'classification'), 'DECAL')
        self.assertEqual(display_label('decal', 'regression'), 'DECAL (regression)')
        self.assertEqual(
            display_label('decal-no-classifier', 'classification'),
            'DECAL w/o Classifier',
        )

    def test_explicit_decal_comparison_ignores_decal_runs_in_baseline_roots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            decal_root = root / 'selected_decal'
            baseline_root = root / 'baselines'

            def write_run(parent, name, algorithm, seed, scores):
                result_dir = parent / name
                result_dir.mkdir(parents=True)
                config = {
                    'alg': algorithm, 'data': 'MNIST', 'seed': seed,
                    'model': 'mlp', 'nStart': 2, 'nQuery': 1, 'nEnd': 3,
                    'trunc': -1, 'nEmb': 8, 'lr': 0.001, 'aug': 0,
                    'max_epochs': 1, 'dropout': 0.5, 'val_per_round': 0,
                    'rounds': 0, 'n_drop': 20, 'workers': 0,
                    'rng_protocol': 'isolated-acquisition-v1',
                }
                (result_dir / 'config.json').write_text(
                    json.dumps(config), encoding='utf-8'
                )
                (result_dir / 'metrics.csv').write_text(
                    'round,labels_total,accuracy\n'
                    f'0,2,{scores[0]}\n1,3,{scores[1]}\n',
                    encoding='utf-8',
                )

            for seed in range(3):
                write_run(
                    decal_root, f'decal_seed{seed}', 'decal', seed,
                    [0.7 + seed * 0.01, 0.8 + seed * 0.01],
                )
                write_run(
                    baseline_root, f'rand_seed{seed}', 'rand', seed,
                    [0.5 + seed * 0.01, 0.6 + seed * 0.01],
                )
                write_run(
                    baseline_root, f'entropy_seed{seed}', 'entropy', seed,
                    [0.6 + seed * 0.01, 0.7 + seed * 0.01],
                )
                write_run(
                    baseline_root, f'decal_duplicate_seed{seed}', 'decal', seed,
                    [0.1, 0.1],
                )

            labels = []
            original_plot = Axes.plot

            def capture_plot(axes, x_values, y_values, *args, **kwargs):
                labels.append(kwargs.get('label'))
                return original_plot(axes, x_values, y_values, *args, **kwargs)

            output = root / 'comparison.pdf'
            with patch.object(Axes, 'plot', capture_plot):
                plot.main([
                    '--decal', str(decal_root),
                    '--baselines', str(baseline_root),
                    '--output', str(output), '--no-show',
                ])

            self.assertEqual(labels, ['DECAL', 'Entropy', 'Random'])
            self.assertTrue(output.is_file())

    def test_plots_algorithm_means_std_round_limit_and_pdf(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [
                ('badge', 0, [0.95, 0.96]),
                ('badge', 1, [0.97, 0.98]),
                ('bald', 0, [0.4, 0.7]),
                ('bald', 1, [0.6, 0.8]),
                ('rand', 0, [0.5, 0.7]),
                ('rand', 1, [0.7, 0.9]),
                ('decal', 0, [0.7, 0.8]),
                ('ocil', 1, [0.9, 0.9]),
                ('decal-no-classifier', 0, [0.6, 0.7]),
                ('decal-no-classifier', 1, [0.8, 0.8]),
            ]
            for algorithm, seed, scores in runs:
                result_dir = root / f'{algorithm}_seed{seed}'
                result_dir.mkdir()
                config = {
                    'alg': algorithm, 'data': 'MNIST', 'seed': seed,
                    'model': 'mlp', 'nStart': 2, 'nQuery': 1, 'nEnd': 3,
                    'trunc': -1, 'nEmb': 8, 'lr': 0.001, 'aug': 0,
                    'max_epochs': 1, 'dropout': 0.5,
                    'val_per_round': None if algorithm in ('rand', 'badge') else 0,
                    'rounds': 0, 'n_drop': 20,
                    'workers': 0, 'rng_protocol': 'isolated-acquisition-v1',
                }
                (result_dir / 'config.json').write_text(
                    json.dumps(config), encoding='utf-8'
                )
                (result_dir / 'metrics.csv').write_text(
                    'round,labels_total,accuracy\n'
                    f'0,2,{scores[0]}\n1,3,{scores[1]}\n',
                    encoding='utf-8',
                )

            output = root / 'accuracy.pdf'
            plotted_lines = []
            plotted_colors = []
            plotted_labels = []
            bands = []
            plotted_titles = []
            plotted_xticks = []
            original_plot = Axes.plot
            original_fill_between = Axes.fill_between
            original_set = Axes.set

            def capture_lines(axes, x_values, y_values, *args, **kwargs):
                plotted_lines.append((list(x_values), list(y_values)))
                plotted_colors.append(kwargs.get('color'))
                plotted_labels.append(kwargs.get('label'))
                return original_plot(axes, x_values, *args, **kwargs)

            def capture_bands(axes, x_values, lower, upper, *args, **kwargs):
                bands.append((list(lower), list(upper), kwargs.get('color')))
                return original_fill_between(
                    axes, x_values, lower, upper, *args, **kwargs
                )

            def capture_set(axes, *args, **kwargs):
                if 'title' in kwargs:
                    plotted_titles.append(kwargs['title'])
                return original_set(axes, *args, **kwargs)

            def capture_show(*args, **kwargs):
                plotted_xticks.extend(plot.plt.gcf().axes[0].get_xticks())

            with patch.object(Axes, 'plot', capture_lines), \
                    patch.object(Axes, 'fill_between', capture_bands), \
                    patch.object(Axes, 'set', capture_set), \
                    patch('matplotlib.pyplot.show', side_effect=capture_show) as show:
                plot.main([str(root), '--output', str(output), '--round', '1'])

            show.assert_called_once_with(block=True)
            self.assertEqual(plotted_lines, [
                ([0, 1], [80.0, 85.0]),
                ([0, 1], [70.0, 75.0]),
                ([0, 1], [50.0, 75.0]),
                ([0, 1], [60.0, 80.0]),
            ])
            self.assertEqual(plotted_labels, [
                'DECAL', 'DECAL w/o Classifier', 'BALD', 'Random',
            ])
            self.assertEqual(
                plotted_titles, ['MNIST test accuracy through budget 3']
            )
            self.assertTrue(plotted_xticks)
            self.assertTrue(all(float(tick).is_integer() for tick in plotted_xticks))
            self.assertEqual(plotted_colors[0], plot.ALGORITHM_COLORS['decal'])
            self.assertEqual(
                plotted_colors[1], plot.ALGORITHM_COLORS['decal-no-classifier']
            )
            self.assertEqual(bands[0][2], plot.ALGORITHM_COLORS['decal'])
            self.assertEqual(
                bands[1][2], plot.ALGORITHM_COLORS['decal-no-classifier']
            )
            self.assertEqual(bands[2][2], plot.ALGORITHM_COLORS['bald'])
            self.assertEqual(len(bands), 4)
            self.assertAlmostEqual(bands[3][0][0], 60 - 10 * 2 ** 0.5)
            self.assertAlmostEqual(bands[3][1][0], 60 + 10 * 2 ** 0.5)
            self.assertEqual(plot.accuracy_axis_limits(
                pd.DataFrame({'mean': [60.0], 'std': [1.0]})
            ), (55, 100))
            self.assertTrue(output.is_file())
            self.assertTrue(output.read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
