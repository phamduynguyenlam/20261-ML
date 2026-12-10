"""Plot OCIL test accuracy by acquisition round and save it as a PDF."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_RESULTS = [
    Path('results/mnist_ocil_seed0'),
    Path('results/mnist_ocil_seed1'),
    Path('results/mnist_ocil_seed2'),
]
CONFIG_KEYS = (
    'data', 'did', 'model', 'nStart', 'nQuery', 'nEnd', 'trunc', 'nEmb',
    'lr', 'aug', 'max_epochs', 'dropout', 'val_per_round', 'ocil_hidden',
    'ocil_lr', 'ocil_epochs', 'ocil_replay_size', 'ocil_minibatch',
    'ocil_warmup_rounds', 'ocil_target', 'ocil_floor', 'ocil_exploration',
    'ocil_selection', 'ocil_use_labeled_distance',
)


def load_runs(result_dirs):
    frames = []
    settings = None
    seen_seeds = set()
    expected_rounds = None
    expected_budgets = None

    for result_dir in result_dirs:
        metrics_path = result_dir / 'metrics.csv'
        config_path = result_dir / 'config.json'
        if not metrics_path.is_file() or not config_path.is_file():
            raise ValueError(f'{result_dir} must contain metrics.csv and config.json')
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('alg') != 'ocil':
            raise ValueError(f'{result_dir} is not an OCIL run')
        current_settings = {key: config.get(key) for key in CONFIG_KEYS}
        if settings is None:
            settings = current_settings
        elif current_settings != settings:
            raise ValueError('OCIL runs have different experiment configurations')

        seed = int(config['seed'])
        if seed in seen_seeds:
            raise ValueError(f'Duplicate OCIL seed: {seed}')
        seen_seeds.add(seed)

        metrics = pd.read_csv(metrics_path)
        required = {'round', 'labels_total', 'accuracy'}
        if not required.issubset(metrics.columns):
            raise ValueError(f'{metrics_path} is missing required metric columns')
        if metrics['round'].duplicated().any():
            raise ValueError(f'{metrics_path} contains duplicate rounds')
        rounds = metrics['round'].astype(int).tolist()
        budgets = metrics['labels_total'].astype(int).tolist()
        if expected_rounds is None:
            expected_rounds, expected_budgets = rounds, budgets
        elif rounds != expected_rounds or budgets != expected_budgets:
            raise ValueError('OCIL runs do not cover the same rounds and label budgets')
        accuracy = pd.to_numeric(metrics['accuracy'], errors='raise')
        if not accuracy.between(0, 1).all():
            raise ValueError(f'{metrics_path} contains accuracy outside [0, 1]')
        frames.append(pd.DataFrame({
            'round': rounds,
            'labels_total': budgets,
            'accuracy_percent': accuracy.to_numpy() * 100,
            'seed': seed,
        }))

    if not frames:
        raise ValueError('Provide at least one OCIL results directory')
    return pd.concat(frames, ignore_index=True), settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'results', nargs='*', type=Path,
        help='OCIL run directories (default: the three MNIST seeds)',
    )
    parser.add_argument(
        '--output', type=Path,
        default=Path('results/mnist_ocil_accuracy_by_round.pdf'),
        help='PDF output path',
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='save the PDF without opening a plot window',
    )
    args = parser.parse_args(argv)
    result_dirs = args.results or DEFAULT_RESULTS
    try:
        frame, settings = load_runs(result_dirs)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    summary = frame.groupby('round')['accuracy_percent'].agg(['mean', 'std']).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for seed, rows in frame.groupby('seed'):
        ax.plot(rows['round'], rows['accuracy_percent'], color='gray',
                linewidth=0.9, alpha=0.45, marker='.', markersize=4,
                label=f'Seed {seed}')
    ax.plot(summary.index, summary['mean'], color='#1769aa', linewidth=2.2,
            marker='o', markersize=3.5,
            label=f"Mean ± std ({frame['seed'].nunique()} seeds)")
    ax.fill_between(
        summary.index,
        summary['mean'] - summary['std'],
        summary['mean'] + summary['std'],
        color='#1769aa',
        alpha=0.18,
    )
    ax.set(
        title=f"{settings['data']} OCIL test accuracy by acquisition round",
        xlabel='Acquisition round (round 0 is the initial labeled set)',
        ylabel='Test accuracy (%)',
        ylim=(0, 100),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format='pdf', bbox_inches='tight')
    print(f'Saved PDF: {args.output.resolve()}')
    try:
        if not args.no_show:
            plt.show(block=True)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    main()
