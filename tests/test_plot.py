import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plot


class OcilPlotTests(unittest.TestCase):
    def test_saves_pdf_and_opens_window_by_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = []
            for seed, scores in ((0, [0.7, 0.8]), (1, [0.6, 0.9])):
                result_dir = root / f'seed{seed}'
                result_dir.mkdir()
                config = {
                    'alg': 'ocil', 'data': 'MNIST', 'seed': seed,
                    'model': 'mlp', 'nStart': 2, 'nQuery': 1, 'nEnd': 3,
                    'trunc': -1, 'nEmb': 8, 'lr': 0.001, 'aug': 0,
                    'max_epochs': 1, 'dropout': 0.5, 'val_per_round': 0,
                    'ocil_hidden': 32, 'ocil_lr': 0.001, 'ocil_epochs': 1,
                    'ocil_replay_size': 8, 'ocil_minibatch': 2,
                    'ocil_warmup_rounds': 1, 'ocil_target': 'median',
                    'ocil_floor': 0.2, 'ocil_exploration': 0.1,
                    'ocil_selection': 'badge',
                    'ocil_use_labeled_distance': 0,
                }
                (result_dir / 'config.json').write_text(
                    json.dumps(config), encoding='utf-8'
                )
                (result_dir / 'metrics.csv').write_text(
                    'round,labels_total,accuracy\n'
                    f'0,2,{scores[0]}\n1,3,{scores[1]}\n',
                    encoding='utf-8',
                )
                runs.append(str(result_dir))

            output = root / 'accuracy.pdf'
            with patch('matplotlib.pyplot.show') as show:
                plot.main([*runs, '--output', str(output)])

            show.assert_called_once_with(block=True)
            self.assertTrue(output.is_file())
            self.assertTrue(output.read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
