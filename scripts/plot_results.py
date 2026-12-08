"""Plot mean +/- sample standard deviation across seeds from run.py CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='directory containing run subdirectories')
    parser.add_argument('--output', type=Path, default=Path('results/learning_curves.png'))
    parser.add_argument('--budget-axis', choices=['labels_train', 'labels_total'],
                        default='labels_train')
    args = parser.parse_args()
    files = sorted(args.results.rglob('metrics.csv'))
    if not files:
        parser.error('No metrics.csv found')
    # Refuse to mix different datasets/models/training settings in one curve.
    import json
    settings = []
    frames = []
    for file in files:
        config = json.loads(file.with_name('config.json').read_text())
        settings.append({key: config.get(key) for key in
                         ('data', 'did', 'model', 'nStart', 'nQuery', 'trunc',
                          'nEmb', 'lr', 'aug', 'max_epochs', 'dropout',
                          'n_drop', 'joint_samples', 'rng_protocol',
                          'val_per_round', 'bandit_hidden', 'bandit_lr',
                          'bandit_epsilon', 'bandit_warmup', 'bandit_updates')})
        frames.append(pd.read_csv(file))
    if any(setting != settings[0] for setting in settings[1:]):
        parser.error('Use a results directory with matching dataset/model/training settings')
    frame = pd.concat(frames, ignore_index=True)
    budget_column = args.budget_axis
    if budget_column not in frame.columns:
        budget_column = 'labeled'
    elif 'labeled' in frame.columns:
        frame[budget_column] = frame[budget_column].fillna(frame['labeled'])
    if frame.duplicated(['alg', 'seed', budget_column]).any():
        parser.error('Duplicate algorithm/seed/budget rows; remove duplicate runs')
    fig, ax = plt.subplots()
    for alg, rows in frame.groupby('alg'):
        summary = rows.groupby(budget_column).accuracy.agg(['mean', 'std']).fillna(0)
        ax.plot(summary.index, summary['mean'], marker='o', label=alg)
        ax.fill_between(summary.index, summary['mean'] - summary['std'],
                        summary['mean'] + summary['std'], alpha=0.15)
    labels = {'labels_train': 'Training labels', 'labels_total': 'Total opened labels',
              'labeled': 'Labeled samples'}
    ax.set(xlabel=labels[budget_column], ylabel='Test accuracy', ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
