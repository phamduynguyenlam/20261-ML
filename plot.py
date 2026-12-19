"""Plot mean test accuracy and standard deviation for MNIST runs."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


DEFAULT_RESULTS = [
    Path('results/overnight'),
    Path('results/mnist_ocil_entropy_loo'),
]
CONFIG_KEYS = (
    'data', 'did', 'model', 'nStart', 'nQuery', 'trunc',
    'nEmb', 'lr', 'aug', 'max_epochs', 'dropout', 'n_drop',
    'workers', 'rng_protocol',
)
ALGORITHM_LABELS = {
    'rand': 'Random',
    'entropy': 'Entropy',
    'bald': 'BALD',
    'badge': 'BADGE',
    'coreset': 'CoreSet',
    'herding': 'MMD herding',
    'decal': 'DECAL',
    'decal-no-classifier': 'DECAL w/o Classifier',
}
ALGORITHM_COLORS = {
    'rand': '#7f7f7f',
    'entropy': '#ff7f0e',
    'bald': '#2ca02c',
    'badge': '#9467bd',
    'coreset': '#d62728',
    'herding': '#8c564b',
    'decal': '#1f77b4',
    'decal-no-classifier': '#17becf',
}
ALGORITHM_ORDER = (
    'decal', 'decal-no-classifier', 'herding', 'bald', 'coreset', 'entropy', 'rand',
)
EXCLUDED_ALGORITHMS = {'badge'}
DECAL_ALGORITHMS = {'decal', 'decal-no-classifier'}


def load_runs(result_roots, excluded_algorithms=(), budget=None, round_limit=None):
    config_paths = []
    for root in result_roots:
        if root.is_file() and root.name == 'config.json':
            config_paths.append(root)
        elif (root / 'config.json').is_file():
            config_paths.append(root / 'config.json')
        elif root.is_dir():
            config_paths.extend(root.rglob('config.json'))
    config_paths = sorted(set(path.resolve() for path in config_paths))
    if not config_paths:
        raise ValueError('No config.json files found in the results directories')

    frames = []
    settings = None
    seen_runs = set()

    for config_path in config_paths:
        result_dir = config_path.parent
        metrics_path = result_dir / 'metrics.csv'
        if not metrics_path.is_file():
            raise ValueError(f'{result_dir} is missing metrics.csv')
        config = json.loads(config_path.read_text(encoding='utf-8'))
        algorithm = config.get('alg')
        if algorithm == 'ocil':
            algorithm = 'decal'
        if algorithm in excluded_algorithms:
            continue
        objective = config.get('ocil_objective', 'classification')
        if objective not in ('classification', 'regression'):
            raise ValueError(f'{result_dir} has unsupported DECAL objective {objective!r}')
        if algorithm not in ALGORITHM_LABELS:
            raise ValueError(f'{result_dir} has unsupported algorithm {algorithm!r}')
        current_settings = {key: config.get(key) for key in CONFIG_KEYS}
        current_settings['val_per_round'] = config.get('val_per_round') or 0
        if settings is None:
            settings = current_settings
        elif current_settings != settings:
            raise ValueError('Runs have different dataset or training configurations')

        seed = int(config['seed'])
        run_key = (algorithm, objective, seed)
        if run_key in seen_runs:
            raise ValueError(f'Duplicate run for {algorithm}, seed {seed}')
        seen_runs.add(run_key)

        metrics = pd.read_csv(metrics_path)
        required = {'round', 'accuracy'}
        if not required.issubset(metrics.columns):
            raise ValueError(f'{metrics_path} is missing required metric columns')
        if metrics['round'].duplicated().any():
            raise ValueError(f'{metrics_path} contains duplicate rounds')
        rounds = metrics['round'].astype(int).tolist()
        budget_column = 'labels_total' if 'labels_total' in metrics else 'labeled'
        if budget_column not in metrics:
            raise ValueError(f'{metrics_path} is missing a labeled-budget column')
        budgets = metrics[budget_column].astype(int).tolist()
        accuracy = pd.to_numeric(metrics['accuracy'], errors='raise')
        if not accuracy.between(0, 1).all():
            raise ValueError(f'{metrics_path} contains accuracy outside [0, 1]')
        frames.append(pd.DataFrame({
            'algorithm': algorithm,
            'objective': objective,
            'seed': seed,
            'round': rounds,
            'labels_total': budgets,
            'accuracy_percent': accuracy.to_numpy() * 100,
        }))

    if not frames:
        raise ValueError('No matching result runs found in the results directories')
    common_budget = min(int(item['labels_total'].max()) for item in frames)
    if budget is not None:
        if budget > common_budget:
            raise ValueError(f'Budget {budget} is not covered by every run (common maximum: {common_budget})')
        if any(budget not in set(item['labels_total']) for item in frames):
            raise ValueError(f'Budget {budget} is not a recorded label count in every run')
        common_budget = budget
    frames = [item.loc[item['labels_total'] <= common_budget] for item in frames]
    if round_limit is not None:
        frames = [item.loc[item['round'] <= round_limit] for item in frames]
    if any(item.empty for item in frames):
        raise ValueError('No shared results at the requested budget/round')
    schedules = [list(zip(item['round'], item['labels_total'])) for item in frames]
    if any(schedule != schedules[0] for schedule in schedules[1:]):
        raise ValueError('Runs do not cover the same rounds and label budgets through the requested point')
    frame = pd.concat(frames, ignore_index=True)
    seed_sets = frame.groupby(['algorithm', 'objective'])['seed'].agg(
        lambda values: set(values)
    )
    if any(seeds != seed_sets.iloc[0] for seeds in seed_sets.iloc[1:]):
        raise ValueError('Algorithms do not have the same set of seeds')
    return frame, settings


def load_decal_comparison(decal_root, baseline_roots, budget=None, round_limit=None):
    decal_roots = [decal_root] if isinstance(decal_root, Path) else decal_root
    decal_frame, settings = load_runs(
        decal_roots,
        excluded_algorithms=set(ALGORITHM_LABELS) - DECAL_ALGORITHMS,
        budget=budget, round_limit=round_limit,
    )
    if not set(decal_frame['algorithm']).issubset(DECAL_ALGORITHMS):
        raise ValueError('The DECAL results directory must contain DECAL runs')
    baseline_frame, baseline_settings = load_runs(
        baseline_roots, excluded_algorithms=DECAL_ALGORITHMS,
        budget=budget, round_limit=round_limit,
    )
    if settings != baseline_settings:
        raise ValueError('DECAL and baseline runs have different configurations')

    def schedule(frame):
        return (
            frame[['round', 'labels_total']]
            .drop_duplicates()
            .sort_values(['round', 'labels_total'])
            .to_records(index=False)
            .tolist()
        )

    shared_max = min(int(decal_frame['labels_total'].max()),
                     int(baseline_frame['labels_total'].max()))
    decal_frame = decal_frame.loc[decal_frame['labels_total'] <= shared_max]
    baseline_frame = baseline_frame.loc[baseline_frame['labels_total'] <= shared_max]
    if schedule(decal_frame) != schedule(baseline_frame):
        raise ValueError('DECAL and baseline runs have different budgets through the requested point')

    frame = pd.concat([decal_frame, baseline_frame], ignore_index=True)
    seed_sets = frame.groupby(['algorithm', 'objective'])['seed'].agg(
        lambda values: set(values)
    )
    if any(seeds != seed_sets.iloc[0] for seeds in seed_sets.iloc[1:]):
        raise ValueError('DECAL and baselines do not have the same set of seeds')
    return frame, settings


def accuracy_axis_limits(summary):
    lower = float((summary['mean'] - summary['std']).min())
    lower_limit = max(0, math.floor(lower / 5) * 5)
    if lower_limit >= 100:
        lower_limit = 95
    return lower_limit, 100


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'results', nargs='*', type=Path,
        help='result directories or run directories (default: comparable MNIST runs)',
    )
    parser.add_argument(
        '--decal', nargs='+', type=Path,
        help='one or more DECAL result roots to compare with baselines',
    )
    parser.add_argument(
        '--baselines', nargs='+', type=Path,
        help='one or more baseline result roots (DECAL runs are ignored)',
    )
    parser.add_argument(
        '--output', type=Path,
        default=Path('results/mnist_decal_accuracy_by_round.pdf'),
        help='PDF output path',
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='save the PDF without opening a plot window',
    )
    parser.add_argument(
        '--round', type=int, default=None, metavar='N',
        help='plot from round 0 through round N only',
    )
    parser.add_argument('--budget', type=int, default=None, metavar='N',
                        help='plot through N total labels; all runs must reach N')
    args = parser.parse_args(argv)
    if args.round is not None and args.round < 0:
        parser.error('--round must be nonnegative')
    if args.budget is not None and args.budget < 1:
        parser.error('--budget must be positive')
    explicit_comparison = args.decal is not None or args.baselines is not None
    if explicit_comparison and (args.decal is None or args.baselines is None):
        parser.error('--decal and --baselines must be provided together')
    if explicit_comparison and args.results:
        parser.error('Use either positional result roots or --decal/--baselines')
    try:
        if explicit_comparison:
            frame, settings = load_decal_comparison(args.decal, args.baselines,
                                                     args.budget, args.round)
        else:
            frame, settings = load_runs(args.results or DEFAULT_RESULTS,
                                        budget=args.budget, round_limit=args.round)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    frame = frame.loc[~frame['algorithm'].isin(EXCLUDED_ALGORITHMS)]
    if explicit_comparison and not (set(frame['algorithm']) - DECAL_ALGORITHMS):
        parser.error('No plottable non-DECAL baselines were found')
    if frame.empty:
        parser.error('No plottable algorithms remain after excluding BADGE')

    summary = frame.groupby(
        ['algorithm', 'objective', 'round']
    )['accuracy_percent'].agg(['mean', 'std']).fillna(0)
    last_round = int(frame['round'].max())
    last_budget = int(
        frame.loc[frame['round'] == last_round, 'labels_total'].iloc[0]
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    available_groups = set(zip(frame['algorithm'], frame['objective']))
    for algorithm in ALGORITHM_ORDER:
        for objective in ('classification', 'regression'):
            if (algorithm, objective) not in available_groups:
                continue
            rows = summary.loc[(algorithm, objective)]
            label = ALGORITHM_LABELS[algorithm]
            if algorithm == 'decal' and objective == 'regression':
                label = 'DECAL (regression)'
            ax.plot(
                rows.index, rows['mean'], marker='o', markersize=3.5,
                linewidth=2, color=ALGORITHM_COLORS[algorithm],
                linestyle='--' if objective == 'regression' else '-',
                label=label,
            )
            ax.fill_between(
                rows.index,
                rows['mean'] - rows['std'],
                rows['mean'] + rows['std'],
                color=ALGORITHM_COLORS[algorithm],
                alpha=0.15,
            )
    y_min, y_max = accuracy_axis_limits(summary)
    ax.set(
        title=(f"{settings['data']} test accuracy by acquisition round"
               if args.round is None and args.budget is None else
               f"{settings['data']} test accuracy through budget {last_budget}"),
        xlabel='Acquisition round (round 0 is the initial labeled set)',
        ylabel='Test accuracy (%) — mean ± std across seeds',
        ylim=(y_min, y_max),
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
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
